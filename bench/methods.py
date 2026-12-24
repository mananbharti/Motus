"""Frame selection methods under comparison.

Each method turns a question and a frame budget into ``(time, long side)`` pairs. The runner then
sends every method's frames through the same decoder, resize, JPEG encoder and prompt, so only
*which* frames and *how large* differ. Work done once per video (an index, a full-decode scan)
is cached on disk together with the time it took, so its cost is measured once and reported
with every question about that video.

Baselines, all at DEFAULT_SIDE on the longer side unless named otherwise:
  uniform     N frames at the centres of N equal slices of the video
  uniform-160, -224, -320, -896  the same at another size; when tokens are matched, as many
              frames as the tokens of N frames at DEFAULT_SIDE buy: frames traded for resolution
  fps1        1 frame per second (mid-second), thinned evenly to N
  keyframe    the codec's keyframes (I/IDR), thinned evenly to N or topped up in the widest gaps
  scene       FFmpeg's scene score, select='gt(scene,0.3)', the cut frames plus the first frame
  mpdecimate  FFmpeg's mpdecimate rule (drop near-duplicates of the last kept frame),
              reimplemented: the PyAV build has no mpdecimate filter
Published tools for agents, rebuilt from their source (``bench.external`` says what and why):
  videoctx           its contact sheet: the middle of each detected shot, shots thinned evenly
  claude-real-video  scene changes plus 1 frame/s, near-duplicates dropped, thinned evenly
Every method sends the full budget: one whose own rule yields fewer frames is topped up in the
widest gaps, and the row's notes say by how many.
MOTUS: ``motus`` (motion vectors where the codec has them), ``motus-fast`` (packets only), and
ablations that switch off audio, the transcript, the query or the resolution tiers.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, cast

import av
import av.filter
import numpy as np

from bench import external, native
from bench.tasks import Question
from motus import asr as speech
from motus import errors
from motus.allocator import AllocatorConfig
from motus.frames import fit
from motus.index import VideoIndex, index_video, video_id
from motus.media import DECODE, open_media
from motus.packets import read_tier0
from motus.probe import probe
from motus.scout import Scout
from motus.server import BUDGET
from motus.shares import Shares, count_for
from motus.tokens import GridCost, fit_tokens

DEFAULT_SIDE = 448  # MOTUS's middle tier
SCAN_VERSION = 2  # bump to invalidate cached per-video scans


@dataclass(frozen=True)
class Request:
    budget: int  # frames
    subtitles: bool  # the condition puts subtitles in the prompt, so selectors may read them
    token_cap: int | None = None  # matched-token runs: most tokens a method's frames may cost
    model: GridCost | None = None  # what a frame costs the VLM, its caption included


@dataclass(frozen=True)
class Plan:
    frames: tuple[tuple[float, int], ...]  # (time s, long side px), in time order
    prep_s: float  # one-off work on this video (measured when first done; cached after)
    select_s: float  # this question's own selection work
    notes: tuple[str, ...] = ()


def spread(candidates: list[float], n: int, duration: float) -> list[float]:
    """``n`` times from sorted ``candidates``: thinned evenly by index when there are more, else
    all of them plus midpoints of the widest gaps (the video's ends count as gap edges)."""
    cand = sorted(set(candidates))
    if len(cand) >= n:
        idx = np.floor(np.linspace(0, len(cand) - 1, n) + 0.5).astype(int)
        return [cand[i] for i in idx]
    out = list(cand)
    while len(out) < n:
        edges = [0.0, *out, max(duration, out[-1] if out else 0.0)]
        gaps = [(b - a, a, b) for a, b in itertools.pairwise(edges)]
        width, a, b = max(gaps)
        if width <= 0:
            break
        out = sorted([*out, (a + b) / 2])
    return out


def _duration(path: Path) -> float:
    info = probe(path)
    seconds = float(info.video.duration_s or info.duration_s)
    if seconds > external.LONGEST_S:
        raise errors.unreadable(str(path), "it claims to last for more than a day")
    return seconds


AGAIN = "-again"


class Method:
    name = "method"
    cache: Path | None = None  # where its one-off work per video is kept, if it has any

    def prepare(self, q: Question) -> None:
        """Do and cache the one-off work on ``q``'s video."""

    def plan(self, q: Question, req: Request) -> Plan:
        raise NotImplementedError


class Uniform(Method):
    def __init__(self, side: int = DEFAULT_SIDE) -> None:
        self.name = "uniform" if side == DEFAULT_SIDE else f"uniform-{side}"
        self.side = side

    def plan(self, q: Question, req: Request) -> Plan:
        start = time.perf_counter()
        video = probe(q.path).video
        d = _duration(q.path)
        n = req.budget
        if self.side != DEFAULT_SIDE and req.token_cap is not None and req.model is not None:
            each = req.model.tokens(*fit(video.width, video.height, self.side))
            n = max(1, req.token_cap // each)
        times = [(k + 0.5) * d / n for k in range(n)]
        return Plan(tuple((t, self.side) for t in times), 0.0, time.perf_counter() - start)


FIRST = 4  # the budget that asking again starts from


def halvings(budget: int) -> list[int]:
    """The budgets up to this one that asking again goes through: 4, 8, 16 for 16."""
    out = [budget]
    while out[0] > FIRST:
        out.insert(0, out[0] // 2)
    return out


def widest_gaps(times: list[float], n: int, duration: float) -> list[float]:
    """``times`` and ``n`` more, each in the middle of the widest gap there is. The stretches
    before the first and after the last frame count double, as in even sampling."""
    out = sorted(times)
    for _ in range(n):
        inner = [(b - a, (a + b) / 2) for a, b in itertools.pairwise(out)]
        first, last = out[0], duration - out[-1]
        ends = [(2 * first, first / 3), (2 * last, duration - last / 3)]
        _, t = max([*inner, *ends], key=lambda gap: round(gap[0], 6))  # of equal ones, the first
        out = sorted([*out, t])
    return out


class UniformAgain(Uniform):
    """Even sampling for a model that asks again: the frames it has, and others between them."""

    def __init__(self, side: int) -> None:
        super().__init__(side)
        self.name += AGAIN

    def plan(self, q: Question, req: Request) -> Plan:
        start = time.perf_counter()
        first, *more = halvings(req.budget)

        def at(budget: int) -> Request:
            cap = None if req.token_cap is None else req.token_cap * budget // req.budget
            return replace(req, budget=budget, token_cap=cap)

        times = [t for t, _ in super().plan(q, at(first)).frames]
        for budget in more:
            n = len(super().plan(q, at(budget)).frames)
            times = widest_gaps(times, n - len(times), _duration(q.path))
        frames = tuple((t, self.side) for t in times)
        return Plan(frames, 0.0, time.perf_counter() - start)


class Sized(Method):
    """Another method's choice, shown in frames of another size: with matched tokens, as many as
    the tokens buy."""

    def __init__(self, inner: Method, side: int) -> None:
        self.inner, self.side = inner, side
        self.name = f"{inner.name}-{side}"
        self.cache = inner.cache

    def prepare(self, q: Question) -> None:
        self.inner.prepare(q)

    def plan(self, q: Question, req: Request) -> Plan:
        n = req.budget
        if req.token_cap is not None and req.model is not None:
            video = probe(q.path).video
            each = req.model.tokens(*fit(video.width, video.height, self.side))
            n = max(1, req.token_cap // each)
        plan = self.inner.plan(q, replace(req, budget=n))
        return replace(plan, frames=tuple((t, self.side) for t, _ in plan.frames))


class Oracle(Uniform):
    """Uniform sampling with one frame moved to the middle of the event the question is about: a
    ceiling, not a method. Only the ``screens`` task knows where its events are."""

    def __init__(self, side: int = DEFAULT_SIDE) -> None:
        super().__init__(side)
        self.name = self.name.replace("uniform", "oracle")

    def plan(self, q: Question, req: Request) -> Plan:
        plan = super().plan(q, req)
        middle = (float(q.meta["t0"]) + float(q.meta["t1"])) / 2
        _, *rest = sorted(plan.frames, key=lambda f: abs(f[0] - middle))
        return replace(plan, frames=tuple(sorted([(middle, self.side), *rest])))


class Blind(Method):
    """No frames at all: what the model makes of the question alone. A floor, not a method."""

    name = "blind"

    def plan(self, q: Question, req: Request) -> Plan:
        return Plan((), 0.0, 0.0)


class Fps(Method):
    name = "fps1"

    def plan(self, q: Question, req: Request) -> Plan:
        start = time.perf_counter()
        d = _duration(q.path)
        grid = [k + 0.5 for k in range(max(1, math.floor(d)))]
        times = spread(grid, req.budget, d) if len(grid) >= req.budget else grid
        return Plan(tuple((t, DEFAULT_SIDE) for t in times), 0.0, time.perf_counter() - start)


class Scanned(Method):
    """A baseline whose per-video work is a scan, cached on disk with its measured time.

    Times are cached exactly: the frame shown at a cut's time is the first of the new shot, and
    at any earlier time, however close, the last of the old one.
    """

    def __init__(self, cache: Path) -> None:
        self.cache: Path = cache / self.name

    def scan(self, path: Path) -> list[float]:
        raise NotImplementedError

    def prepare(self, q: Question) -> None:
        self.scanned(q)

    def scanned(self, q: Question) -> tuple[list[float], float, float]:
        """Candidate times, scan seconds and duration for ``q``'s video."""
        f = self.cache / f"{video_id(q.path)}.json"
        if f.is_file():
            d = json.loads(f.read_text())
            if d.get("version") == SCAN_VERSION:
                return list(d["times"]), float(d["seconds"]), float(d["duration"])
        start = time.perf_counter()
        times = self.scan(q.path)
        seconds = time.perf_counter() - start
        duration = _duration(q.path)
        self.cache.mkdir(parents=True, exist_ok=True)
        body = {
            "version": SCAN_VERSION,
            "video": q.video,
            "times": times,
            "seconds": seconds,
            "duration": duration,
        }
        part = f.with_suffix(f".{os.getpid()}.part")  # a killed run leaves no half-written scan
        part.write_text(json.dumps(body) + "\n")
        part.replace(f)
        return times, seconds, duration

    def thin(self, times: list[float], n: int) -> list[float]:
        """``n`` of the more than ``n`` candidate ``times``."""
        return spread(times, n, times[-1])

    def plan(self, q: Question, req: Request) -> Plan:
        times, seconds, duration = self.scanned(q)
        start = time.perf_counter()
        notes = [f"{len(times)} candidates"]
        if len(times) > req.budget:
            picked = self.thin(times, req.budget)
        else:
            picked = spread(times, req.budget, duration)
            if added := len(picked) - len(set(times)):
                notes.append(f"{added} added in the widest gaps")
        frames = tuple((t, DEFAULT_SIDE) for t in picked)
        return Plan(frames, seconds, time.perf_counter() - start, tuple(notes))


class Keyframes(Scanned):
    name = "keyframe"

    def scan(self, path: Path) -> list[float]:
        v = read_tier0(path, audio=False).video
        return [float(t) for t in v.t[v.key]]


def _origin(container: Any) -> float:
    return container.start_time / 1e6 if container.start_time is not None else 0.0


class Scene(Scanned):
    """FFmpeg's scene score through its own ``select`` filter, as ``-vf "select='gt(scene,0.3)'"``
    is used on the command line; the first frame is always a candidate."""

    name = "scene"
    threshold = 0.3

    def scan(self, path: Path) -> list[float]:
        out: list[float] = []
        with open_media(path) as c:
            vs = c.streams.video[0]
            vs.codec_context.thread_type = "AUTO"
            vs.codec_context.options = dict(DECODE)
            origin = _origin(c)
            graph = av.filter.Graph()
            src = graph.add_buffer(template=vs)
            sel = graph.add("select", expr=f"gt(scene,{self.threshold})")
            sink = graph.add("buffersink")
            src.link_to(sel)
            sel.link_to(sink)
            graph.configure()
            first = True

            def drain() -> None:
                while True:
                    try:
                        f = sink.pull()
                    except (av.error.BlockingIOError, av.error.EOFError):
                        return
                    if f.pts is not None:
                        out.append(float(f.pts * f.time_base) - origin)

            for frame in c.decode(vs):
                if first and frame.pts is not None:
                    out.append(float(frame.pts * frame.time_base) - origin)
                    first = False
                src.push(frame)
                drain()
            src.push(None)
            drain()
        return sorted(set(out))


HI, LO, FRAC = 64 * 12, 64 * 5, 0.33  # mpdecimate defaults


def _plane(frame: Any, i: int) -> np.ndarray:
    p = frame.planes[i]
    a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)
    return a[: p.height, : p.width]


def differs(cur: np.ndarray, ref: np.ndarray, band: int = 16) -> bool:
    """FFmpeg vf_mpdecimate ``diff_planes``: 8x8 SADs on a 4-pixel grid (x from 8); the planes
    differ if any SAD exceeds ``hi`` or more than ``frac`` of (w/16)*(h/16) exceed ``lo``.

    Works down the picture ``band`` grid rows at a time and stops as soon as the answer is
    known, which on moving pictures is almost at once.
    """
    if cur.shape != ref.shape:  # a video may change its size on the way
        return True
    h, w = cur.shape
    h4, w4 = h // 4, w // 4
    if h4 < 2 or w4 < 4:
        return False
    allowed = int((w // 16) * (h // 16) * FRAC)
    if (loops := native.loops()) is not None:
        at = [x for a in (cur, ref) for x in (a.ctypes.data_as(native.PIXELS), a.strides[0])]
        return bool(loops.differs(*at, w, h, HI, LO, allowed))
    changed = 0
    for top in range(0, h4 - 1, band):  # SAD rows top..end-1 need grid rows top..end
        end = min(top + band, h4 - 1)
        rows = slice(top * 4, (end + 1) * 4)
        d = np.abs(cur[rows, : w4 * 4].astype(np.int16) - ref[rows, : w4 * 4].astype(np.int16))
        b = d.reshape(end + 1 - top, 4, w4, 4).sum(axis=(1, 3), dtype=np.int32)
        sad = (b[:-1, :-1] + b[1:, :-1] + b[:-1, 1:] + b[1:, 1:])[:, 2:]
        changed += int((sad > LO).sum())
        if changed > allowed or (sad > HI).any():
            return True
    return False


class Mpdecimate(Scanned):
    name = "mpdecimate"

    def scan(self, path: Path) -> list[float]:
        kept: list[float] = []
        ref: list[np.ndarray] | None = None
        with open_media(path) as c:
            vs = c.streams.video[0]
            vs.codec_context.thread_type = "AUTO"
            vs.codec_context.options = dict(DECODE)
            origin = _origin(c)
            for frame in c.decode(vs):
                if frame.pts is None:
                    continue
                if frame.format.name not in ("yuv420p", "yuvj420p"):
                    frame = frame.reformat(format="yuv420p")
                planes = [_plane(frame, i) for i in range(3)]
                if ref is not None and not any(
                    differs(p, r) for p, r in zip(planes, ref, strict=True)
                ):
                    continue  # a near-duplicate of the last kept frame
                ref = [p.copy() for p in planes]
                kept.append(float(cast(int, frame.pts) * frame.time_base) - origin)
        return kept


class Videoctx(Scanned):
    """What videoctx shows for a whole video: its contact sheet, one frame per shot."""

    name = "videoctx"

    def scan(self, path: Path) -> list[float]:
        return external.contact_sheet(path)

    def thin(self, times: list[float], n: int) -> list[float]:
        step = (len(times) - 1) / (n - 1) if n > 1 else 0.0
        return [times[round(i * step)] for i in range(n)]


class ClaudeRealVideo(Scanned):
    """claude-real-video capped with its own ``--max-frames``. (One call to its MCP tool shows
    the first frames in time order instead, up to 24, and leaves paging to the agent.)"""

    name = "claude-real-video"

    def scan(self, path: Path) -> list[float]:
        return external.crv_frames(path)

    def thin(self, times: list[float], n: int) -> list[float]:
        step = len(times) / n
        return [times[int(i * step)] for i in range(n)]


class Motus(Method):
    """MOTUS through its own index, built once per video in a cache of its own per variant.

    By default the transcript is the dataset's subtitle file, read only when the prompt shows
    subtitles. With ``asr`` (a Whisper model name or folder) the transcript is what speech
    recognition hears in the soundtrack instead, subtitle files are never read, and the speech
    is used in every condition: it is part of MOTUS's audio input, not text the prompt shows.
    """

    def __init__(
        self,
        name: str,
        cache: Path,
        *,
        detail: str = "full",
        audio: bool = True,
        transcript: bool = True,
        query: bool = True,
        config: AllocatorConfig = AllocatorConfig(),
        asr: str | None = None,
        shares: Shares | None = None,
        larger: float = 0.0,
        scout: Scout | None = None,
        side: int | None = None,
        again: bool = False,
    ) -> None:
        self.name = name
        folder = f"motus-{detail}" + (f"-asr-{Path(asr).name}" if asr else "")
        self.cache: Path = cache / folder
        self.detail = detail
        self.audio, self.transcript, self.query = audio, transcript, query
        self.config = config
        self.asr = asr
        self.shares = shares
        self.larger = larger  # share of a token budget kept to enlarge the most detailed frames
        self.scout = scout
        self.side = side  # every frame has this size, instead of the allocator's tiers
        self.again = again  # ask for half as many frames first, then for others (``halvings``)
        self._index: dict[Path, VideoIndex] = {}

    def prepare(self, q: Question) -> None:
        ix = self.index(q)
        if self.scout is not None:  # look at the usual shortlist now; a question may add to it
            ix.allocate(DEFAULT_LOOKS, scout=self.scout, use_transcript=False)

    def index(self, q: Question) -> VideoIndex:
        ix = self._index.get(q.path)
        if ix is None:
            subtitles = None if self.asr else q.subtitles
            ix = index_video(
                q.path,
                detail=self.detail,  # type: ignore[arg-type]
                cache=self.cache,
                subtitles=subtitles,
                asr=self.asr,
                look_ahead=BUDGET if self.scout is not None else 0,  # as the server does
            )
            if self.asr:
                tr, status = ix.transcript, ix.meta.get("asr") or {}
                if tr is not None and tr.source != "asr":
                    raise RuntimeError(
                        f"{tr.source} subtitles found ({tr.origin}), so speech recognition did "
                        f"not run; {self.name} expects videos without them"
                    )
                if status.get("status") not in ("ok", "no audio"):
                    raise RuntimeError(f"speech recognition did not run: {status}")
            self._index = {q.path: ix}  # one video at a time: questions arrive grouped
        return ix

    def plan(self, q: Question, req: Request) -> Plan:
        ix = self.index(q)
        start = time.perf_counter()
        use_text = self.transcript and (req.subtitles or self.asr is not None)
        query = None
        if self.query and (use_text or self.shares is not None or self.scout is not None):
            query = q.question + "\n" + "\n".join(q.options)
        notes: list[str] = []
        budget, config = req.budget, self.config
        if self.side is not None:
            return self._one_size(ix, req, self.side, query, use_text)
        ladder = [min(t, max(ix.size)) for t in config.tiers]
        cost = req.model.tier_cost(*ix.size) if req.model is not None else None
        if self.shares is not None and req.token_cap is not None and cost is not None:
            # as many small frames as the tokens buy, not N frames of the usual size
            budget = count_for(req.token_cap, cost(ladder[0]), self.larger)
            config = replace(config, tiers=(ladder[0], ladder[0], ladder[2]))
        alloc = ix.allocate(
            budget,
            query=query,
            use_audio=self.audio,
            use_transcript=use_text,
            config=config,
            shares=self.shares,
            notes=notes,
        )
        frames = alloc.frames
        if req.token_cap is not None and cost is not None:
            rank = None
            if self.config.tier_by == "spatial" or self.shares is not None:
                rank = [float(ix.spatial[f.index]) for f in frames]
            frames = fit_tokens(frames, req.token_cap, cost, ladder, rank, fill=True)
        prep = float(ix.meta["timings_s"].get("index", 0.0))
        if self.shares is not None and self.shares.rare > 0:
            prep += ix.looks().elapsed_s
        plan = tuple((f.t, f.tier) for f in frames)
        return Plan(plan, prep, time.perf_counter() - start, tuple(notes))

    def _one_size(
        self, ix: VideoIndex, req: Request, side: int, query: str | None, use_text: bool
    ) -> Plan:
        """Frames of one size, as many as the budget holds. A scout's thumbnails count as
        preparation: they are kept, and other questions about the video look at the same ones."""
        if self.scout is not None:
            ix.thumbnails(np.zeros(0, dtype=np.int64))  # what earlier sessions looked at
        looked, start = ix.thumbs_s, time.perf_counter()
        notes: list[str] = []
        times: list[float] = []
        for budget in halvings(req.budget) if self.again else [req.budget]:
            n = budget
            if side != DEFAULT_SIDE and req.token_cap is not None and req.model is not None:
                cap = req.token_cap * budget // req.budget
                n = max(1, cap // req.model.tokens(*fit(*ix.size, side)))
            alloc = ix.allocate(
                n - len(times),
                query=query,
                use_audio=self.audio,
                use_transcript=use_text,
                config=replace(self.config, tiers=(side, side, side)),
                scout=self.scout,
                seen=times,
                notes=notes,
            )
            times = sorted([*times, *(f.t for f in alloc.frames)])
        took = time.perf_counter() - start - (ix.thumbs_s - looked)
        prep = float(ix.meta["timings_s"].get("index", 0.0)) + ix.thumbs_s
        return Plan(tuple((t, side) for t in times), prep, took, tuple(notes))


DEFAULT_LOOKS = 32  # frames asked for when a scout looks at a video ahead of time
SPEECH = "+speech"
WOVEN = "+woven"
MATCHED = "+matched"
CONTEXT = "+context"
SAID = "+said"


class WithSpeech(Method):
    """Another method's frames, with part of the token cap spent on speech chosen for the
    question, shown as ``kind`` says. Only for ``--subtitles budgeted``, where ``bench.speech``
    carries it out and explains the kinds."""

    def __init__(self, inner: Method, kind: str = SPEECH, share: float = 0.4) -> None:
        self.inner, self.kind, self.share = inner, kind, share
        self.name = inner.name + kind
        self.cache = inner.cache

    def prepare(self, q: Question) -> None:
        self.inner.prepare(q)

    def plan(self, q: Question, req: Request) -> Plan:
        raise RuntimeError(f"{self.name} needs --subtitles budgeted")


def innermost(method: Method) -> Method:
    while isinstance(method, WithSpeech | Sized):
        method = method.inner
    return method


V2 = AllocatorConfig(within="settled", tier_by="spatial")  # candidates, off by default
ASR_MODEL = "base"  # resolved to <models>/whisper-base by the runner


def methods(cache: Path) -> dict[str, Callable[[], Method]]:
    """Every method the runner knows, by name.

    ``motus`` and ``motus-fast`` are the first design, :mod:`motus.allocator`. ``-v2`` adds two
    candidate changes, each also alone so a win can be credited: ``-settled`` (frames at calm points
    within segments, not novelty peaks) and ``-spatial`` (tiers by intra-coding cost, not by
    novelty). Which one ships is decided on the dev split, never on test. ``motus-asr`` reads
    speech from the soundtrack instead of the subtitle file (see :class:`Motus`).

    ``shares*`` are candidates for replacing it (:mod:`motus.shares`), on packet
    statistics only. With matched tokens they send as many frames at the smallest tier as the
    budget buys. ``-settle`` is even coverage at calm moments, ``-novelty`` adds a large novelty
    share and nothing else, ``-rare`` a large share for pictures that are unusual in the video
    (:mod:`motus.looks`) and nothing else, ``-nokey`` does without the preference for keyframes,
    ``-larger`` keeps 30% of the tokens to enlarge detailed frames.

    ``scout`` is the other candidate (:mod:`motus.scout`): packet sizes only draw up a shortlist,
    and thumbnails of those moments decide.

    ``<method>-<side>`` sends frames of another size, as many as the tokens buy, so that every
    method can be compared at the same size. ``-again`` keeps the frames of half the budget, and
    of half of that, and adds others: what a model has been shown that asked again until then.

    ``<any of them>+speech`` spends part of the token cap on speech that matches the question
    (:class:`WithSpeech`).
    """
    flat = AllocatorConfig(tiers=(448, 448, 448))

    def scouting(side: int) -> Method:
        return Motus(f"scout-{side}", cache, detail="fast", scout=Scout(), side=side)

    def sized(make: Callable[[], Method], side: int) -> Method:
        return Sized(make(), side)

    published: dict[str, Callable[[], Method]] = {
        "blind": Blind,
        "fps1": Fps,
        "keyframe": lambda: Keyframes(cache),
        "scene": lambda: Scene(cache),
        "mpdecimate": lambda: Mpdecimate(cache),
        "videoctx": lambda: Videoctx(cache),
        "claude-real-video": lambda: ClaudeRealVideo(cache),
    }
    plain: dict[str, Callable[[], Method]] = {
        "uniform": Uniform,
        **{f"uniform-{side}": partial(Uniform, side) for side in (160, 224, 320, 640, 896)},
        "uniform-320-again": partial(UniformAgain, 320),
        "oracle": Oracle,
        **{f"oracle-{side}": partial(Oracle, side) for side in (224, 320, 640, 896)},
        **published,
        **{f"{name}-320": partial(sized, make, 320) for name, make in published.items()},
        "motus": lambda: Motus("motus", cache),
        "motus-fast": lambda: Motus("motus-fast", cache, detail="fast"),
        **{
            f"motus-fast-{side}": partial(
                Motus, f"motus-fast-{side}", cache, detail="fast", side=side
            )
            for side in (224, 320)
        },
        "motus-noaudio": lambda: Motus("motus-noaudio", cache, audio=False),
        "motus-noquery": lambda: Motus("motus-noquery", cache, query=False),
        "motus-notext": lambda: Motus("motus-notext", cache, transcript=False),
        "motus-flat": lambda: Motus("motus-flat", cache, config=flat),
        "motus-settled": lambda: Motus(
            "motus-settled", cache, config=AllocatorConfig(within="settled")
        ),
        "motus-spatial": lambda: Motus(
            "motus-spatial", cache, config=AllocatorConfig(tier_by="spatial")
        ),
        "motus-v2": lambda: Motus("motus-v2", cache, config=V2),
        "motus-fast-v2": lambda: Motus("motus-fast-v2", cache, detail="fast", config=V2),
        "motus-asr": lambda: Motus("motus-asr", cache, asr=ASR_MODEL),
        "shares": lambda: Motus("shares", cache, detail="fast", shares=Shares()),
        "shares-settle": lambda: Motus(
            "shares-settle", cache, detail="fast", shares=Shares(novelty=0, query=0, place=0)
        ),
        "shares-nokey": lambda: Motus(
            "shares-nokey", cache, detail="fast", shares=Shares(key_margin=None)
        ),
        "shares-novelty": lambda: Motus(
            "shares-novelty", cache, detail="fast", shares=Shares(novelty=0.6, query=0, place=0)
        ),
        "shares-rare": lambda: Motus(
            "shares-rare",
            cache,
            detail="fast",
            shares=Shares(novelty=0, rare=0.6, query=0, place=0),
        ),
        "shares-larger": lambda: Motus(
            "shares-larger", cache, detail="fast", shares=Shares(), larger=0.3
        ),
        "scout": lambda: Motus("scout", cache, detail="fast", scout=Scout(), side=DEFAULT_SIDE),
        **{f"scout-{side}": partial(scouting, side) for side in (224, 320, 640)},
        "scout-320-again": lambda: Motus(
            "scout-320-again", cache, detail="fast", scout=Scout(), side=320, again=True
        ),
        "shares-asr": lambda: Motus(
            "shares-asr", cache, detail="fast", shares=Shares(), asr=ASR_MODEL
        ),
    }

    def spoken(make: Callable[[], Method], kind: str) -> Method:
        return WithSpeech(make(), kind)

    return plain | {
        name + kind: partial(spoken, make, kind)
        for name, make in plain.items()
        for kind in (SPEECH, WOVEN, MATCHED, CONTEXT, SAID)
    }


def check_asr(chosen: list[Method], models: Path) -> None:
    """Methods that recognise speech use the pinned local model and never download one: a run
    that silently fell back to no transcript, or fetched weights mid-run, would not be the
    method it names."""
    inner = [innermost(m) for m in chosen]
    needs = sorted({m.asr for m in inner if isinstance(m, Motus) and m.asr})
    if not needs:
        return
    os.environ.setdefault("MOTUS_WHISPER_DIR", str(models.resolve()))
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not speech.available():
        raise SystemExit(
            "speech recognition is not installed: "
            "uv pip install --offline --no-index --find-links models/wheels faster-whisper"
        )
    for name in needs:
        if speech.local_model(name) is None:
            raise SystemExit(
                f"no local Whisper model {name!r} under $MOTUS_WHISPER_DIR: "
                f"python -m bench.data fetch --only whisper-{name}"
            )
