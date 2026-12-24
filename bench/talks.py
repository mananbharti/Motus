"""The "talks" task: someone talks through numbered pages, and only the voice says about what.

    python -m bench.talks --split dev   # data/talks/videos, subtitles and dev.json

"Which number is on the screen while the speaker talks about the old library?" can be answered
from the one page that is up at that time, and nothing on the page says which it is: only the
speech does. That is what the sound is worth to a frame picker, and none of the other tasks here
tests it. The pages stay up for 4 to 14 seconds in recordings of 4 to 16 minutes.

Synthetic, like ``bench.screens``, and to be reported as that. The voices are espeak-ng's, which
has to be installed; the subtitles are what Whisper hears in the finished video, mistakes
included. Everything else is drawn from a seed in the video's name.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import multiprocessing
import os
import random
import shutil
import subprocess
import wave
from collections.abc import Hashable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import av
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw

from bench.screens import (
    BLUE,
    CODECS,
    GREEN,
    INK,
    PALE,
    RED,
    WHITE,
    H,
    Notice,
    Scene,
    Spec,
    W,
    _panel,
    _point,
    _text,
    encode,
    entry,
    questions,
)
from motus.transcript import Cue

log = logging.getLogger("bench.talks")

MINUTES = (4, 8, 16)
ASKED_S = (4.0, 6.0, 9.0, 14.0)  # how long the pages asked about are up, one each per video
OTHERS_S = (4.0, 14.0)
REPEATS = {"dev": 1, "test": 2}  # videos per codec and length
FPS = (10, 15)
RATE = 22_050  # of espeak-ng's voices
VOICES = ("en-us", "en-gb", "en-us+f2", "en-gb+f4", "en-us+m7", "en-gb-scotland")

KINDS = (
    *("old", "new", "north", "south", "small", "large", "red", "blue", "green", "summer"),
    *("winter", "night", "city", "village", "river", "harbour", "mountain", "garden"),
)
PLACES = (
    *("library", "museum", "bridge", "station", "school", "market", "bakery", "theatre"),
    *("hospital", "stadium", "factory", "hotel", "airport", "tunnel", "tower", "farm"),
    *("church", "castle", "laboratory", "warehouse", "workshop", "gallery", "cinema", "court"),
    *("clinic", "ferry", "square", "fountain", "lighthouse", "orchard", "quarry", "vineyard"),
)
OPENERS = (
    "Next, the {}.",
    "Now we come to the {}.",
    "Let us look at the {}.",
    "This is the figure for the {}.",
    "And here we have the {}.",
    "Moving on to the {}.",
    "Then there is the {}.",
)
REMARKS = (
    "That is a little more than last year.",
    "We expected as much.",
    "There were some delays in the spring.",
    "I will come back to that later.",
    "Most of it was spent early on.",
    "The team did good work here.",
    "Please make a note of it.",
    "It may change again before the summer.",
    "This one surprised me.",
    "Nobody had asked for that before.",
)


@dataclass(frozen=True)
class Said:
    at: float
    text: str


class Talk(Scene):
    """One page after another, all of one design, each with its number."""

    asked = ()
    usual = ()

    def _schedule(self, lengths: Sequence[float]) -> list[Notice]:
        up: list[float] = []
        while sum(up) + sum(lengths) < self.seconds - OTHERS_S[1]:
            up.append(self.rng.uniform(*OTHERS_S))
        topics = [f"{a} {b}" for a, b in itertools.product(KINDS, PLACES)]
        self.topics = self.rng.sample(topics, len(up) + len(lengths) + 1)
        # which pages are asked about: never the first, nor two in a row
        while True:
            chosen = sorted(self.rng.sample(range(1, len(up) + len(lengths)), len(lengths)))
            if all(b - a > 1 for a, b in itertools.pairwise(chosen)):
                break
        for i, d in zip(chosen, self.rng.sample(list(lengths), len(lengths)), strict=True):
            up.insert(i, d)
        out, t = [], 0.0
        for i, d in enumerate([*up, self.seconds - sum(up)]):
            ask = "Which number is on the screen while the speaker talks about the {}?"
            asked = ask.format(self.topics[i]) if i in chosen else None
            out.append(Notice(t, t + d, "", next(self.numbers), asked))
            t += d
        return out

    def prepare(self) -> None:
        self.colours = [self.rng.choice((RED, GREEN, BLUE, INK)) for _ in self.notices]
        self.bars = [[self.rng.uniform(0.2, 1) for _ in range(6)] for _ in self.notices]

    def state(self, t: float) -> Hashable:
        return self.notice(min(t, self.seconds - 1e-6)), self.cursor(t)

    def draw(self, state: Any) -> Image.Image:
        page, cursor = state
        im = Image.new("RGB", (W, H), WHITE)
        d = ImageDraw.Draw(im)
        colour = self.colours[page]
        _panel(d, (0, 0, W, 70), colour)
        _text(d, 40, 14, "Annual review", 36, WHITE)
        _text(d, 120, 250, str(self.notices[page].number), 170, INK)
        for i, height in enumerate(self.bars[page]):
            x = 760 + 70 * i
            d.rectangle((x, 560 - 380 * height, x + 46, 560), fill=colour)
        d.line((740, 562, 1200, 562), fill=PALE, width=3)
        _text(d, 1140, 660, f"page {page + 1}", 26, PALE)
        _point(d, cursor)
        return im


def script(talk: Talk, spoken: Any) -> list[Said]:
    """What is said when. ``spoken(text)`` is how long a sentence takes. Every page is named
    around the time it comes up, a little early or late, and remarks fill the longer ones."""
    rng, out, free = talk.rng, [], 0.2
    for i, page in enumerate(talk.notices):
        opener = rng.choice(OPENERS).format(talk.topics[i])
        at = max(free, page.t0 + rng.uniform(-0.6, 1.0))
        out.append(Said(at, opener))
        free = at + spoken(opener) + 0.15
        while True:
            remark, start = rng.choice(REMARKS), free + rng.uniform(0.3, 1.5)
            if start + spoken(remark) > page.t1 - 0.8:
                break
            out.append(Said(start, remark))
            free = start + spoken(remark) + 0.15
    return [s for s in out if s.at + spoken(s.text) < talk.seconds]


class Voice:
    """espeak-ng, one sentence at a time."""

    def __init__(self, name: str, folder: Path) -> None:
        self.name, self.file = name, folder / "sentence.wav"
        self.known: dict[str, npt.NDArray[np.float32]] = {}

    def say(self, text: str) -> npt.NDArray[np.float32]:
        if text not in self.known:
            cmd = ["espeak-ng", "-v", self.name, "-s", "165", "-w", str(self.file), text]
            subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, capture_output=True)
            with wave.open(str(self.file)) as w:
                if w.getframerate() != RATE or w.getnchannels() != 1:
                    raise RuntimeError(f"{self.name}: not {RATE} Hz mono")
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            self.known[text] = np.asarray(pcm / 32768, dtype=np.float32)
        return self.known[text]

    def lasts(self, text: str) -> float:
        return self.say(text).size / RATE


def soundtrack(said: list[Said], voice: Voice, seconds: float, seed: int) -> Any:
    """The sentences at their times, over the faint hiss of a room."""
    track = np.random.default_rng(seed).normal(0, 0.002, round(seconds * RATE)).astype(np.float32)
    for s in said:
        pcm, i = voice.say(s.text), round(s.at * RATE)
        track[i : i + pcm.size] += 0.6 * pcm[: track.size - i]
    return np.clip(track, -1, 1)


def add_sound(silent: Path, track: Any, path: Path) -> None:
    """The video's packets as they are, with ``track`` as AAC, or Opus in a WebM."""
    codec, rate = ("libopus", 48_000) if path.suffix == ".webm" else ("aac", 44_100)
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    try:
        with av.open(str(silent)) as src, av.open(str(tmp), "w") as out:
            video = src.streams.video[0]
            copy = out.add_stream_from_template(video)
            audio = out.add_stream(codec, rate=rate)
            assert isinstance(audio, av.AudioStream)
            audio.bit_rate, audio.layout = 64_000, "mono"
            resampler = av.AudioResampler("s16" if codec == "libopus" else "fltp", "mono", rate)
            packets = (p for p in src.demux(video) if p.dts is not None)
            held = next(packets, None)
            for i in range(0, track.size, RATE):  # a second at a time, video first
                while held is not None and float(cast(int, held.dts) * held.time_base) <= i / RATE:
                    held.stream = copy
                    out.mux(held)
                    held = next(packets, None)
                chunk = av.AudioFrame.from_ndarray(track[None, i : i + RATE], "flt", "mono")
                chunk.sample_rate, chunk.pts = RATE, i
                for frame in resampler.resample(chunk):
                    out.mux(audio.encode(frame))
            for frame in resampler.resample(None):
                out.mux(audio.encode(frame))
            out.mux(audio.encode(None))
            while held is not None:
                held.stream = copy
                out.mux(held)
                held = next(packets, None)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def srt(cues: Sequence[Cue]) -> str:
    def stamp(t: float) -> str:
        whole, ms = divmod(round(1000 * t), 1000)
        return f"{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d},{ms:03d}"

    parts = (f"{i}\n{stamp(c.t0)} --> {stamp(c.t1)}\n{c.text}\n" for i, c in enumerate(cues, 1))
    return "\n".join(parts)


def specs(split: str) -> list[Spec]:
    out = []
    for r, (c, codec), (m, minutes) in itertools.product(
        range(REPEATS[split]), enumerate(CODECS), enumerate(MINUTES)
    ):
        name = f"{split}-{r}-talk-{minutes:02d}-{codec}"
        out.append(Spec(name, "talk", minutes, codec, FPS[(c + m + r) % 2], ASKED_S))
    return out


def scene(spec: Spec) -> Talk:
    return Talk(random.Random(spec.name), spec.minutes * 60, spec.lengths)


def make(spec: Spec, folder: Path) -> dict[str, Any]:
    """One talk with its sound; its entry in the annotations, and everything that is said."""
    talk = scene(spec)
    asked = questions(spec, talk, talk.rng)
    with TemporaryDirectory(prefix="motus-talk-", dir=folder) as tmp:
        voice = Voice(talk.rng.choice(VOICES), Path(tmp))
        said = script(talk, voice.lasts)
        track = soundtrack(said, voice, talk.seconds, talk.rng.randrange(2**32))
        silent = Path(tmp) / spec.file
        encode(spec, talk, silent)
        add_sound(silent, track, folder / "videos" / spec.file)
    return entry(spec, asked) | {"voice": voice.name, "said": [[s.at, s.text] for s in said]}


def _add(spec: Spec, folder: Path) -> Spec:
    part = json.dumps(make(spec, folder), indent=1)
    (folder / "parts" / f"{spec.name}.json").write_text(part + "\n")
    return spec


def build(split: str, root: Path, models: Path, jobs: int) -> Path:
    """Make every talk of the split that is missing, then its subtitles and annotations."""
    from motus.asr import transcribe

    if shutil.which("espeak-ng") is None:
        raise SystemExit("espeak-ng is needed for the voices")
    whisper = models / "whisper-base"
    if not (whisper / "model.bin").is_file():
        raise SystemExit(f"no {whisper} yet: python -m bench.data fetch --only whisper-base")
    folder = root / "talks"
    for d in ("videos", "parts", "subtitles"):
        (folder / d).mkdir(parents=True, exist_ok=True)

    def done(s: Spec) -> bool:
        files = folder / "videos" / s.file, folder / "parts" / f"{s.name}.json"
        return all(f.is_file() for f in files)

    todo = [s for s in specs(split) if not done(s)]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(jobs, mp_context=context) as pool:
        for future in as_completed([pool.submit(_add, s, folder) for s in todo]):
            log.info("made %s", future.result().name)
    for s in specs(split):
        out = folder / "subtitles" / f"{s.name}.srt"
        if out.is_file():
            continue
        path = str(folder / "videos" / s.file)
        heard = transcribe(path, str(whisper), language="en", threads=4)
        assert heard is not None
        out.write_text(srt(heard.cues))
        log.info("heard %s: %d cues", s.name, len(heard.cues))
    listed = folder / f"{split}.json"
    entries = [json.loads((folder / "parts" / f"{s.name}.json").read_text()) for s in specs(split)]
    listed.write_text(json.dumps(entries, indent=1) + "\n")
    return listed


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.talks")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print(build(a.split, a.data, a.models, a.jobs))


if __name__ == "__main__":
    main()
