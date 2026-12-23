"""Transcripts: subtitle parsing, source discovery, semantic shifts and query relevance."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from motus import errors
from motus.transcript import (
    Cue,
    Transcript,
    find_sidecar,
    load_transcript,
    parse_subtitles,
    relevance,
    search,
    semantic_shifts,
    tokens,
)

Clip = Callable[[str], Path]

SRT = (
    "﻿1\r\n00:00:00,500 --> 00:00:02,000\r\n<i>Hello</i> there &amp; welcome\r\n\r\n"
    "2\r\n00:00:02,500 --> 00:00:04,250\r\nSecond line\r\n{\\an8}continues here\r\n\r\n"
    "3\r\n01:02:03,004 --> 01:02:05,000\r\nlate\r\n"
)

VTT = """WEBVTT
Kind: captions
Language: en

NOTE this block is a comment
with two lines

intro
00:01.000 --> 00:03.500 align:start position:0%
<v Speaker>Welcome to the show</v>

00:00:04.000 --> 00:00:05.000
second <c.yellow>cue</c>
"""

# YouTube's auto-captions: every cue repeats the previous line, with 10 ms bridge cues
ROLLING = """WEBVTT

00:00:00.000 --> 00:00:02.000
we<00:00:00.500><c> start</c><00:00:01.000><c> here</c>

00:00:02.000 --> 00:00:02.010
we start here

00:00:02.010 --> 00:00:04.000
we start here
and<00:00:02.500><c> then</c><00:00:03.000><c> continue</c>

00:00:04.000 --> 00:00:04.010
and then continue

00:00:04.010 --> 00:00:06.000
and then continue
to the end
"""


def test_parse_srt() -> None:
    cues = parse_subtitles(SRT)
    assert cues == [
        Cue(0.5, 2.0, "Hello there & welcome"),
        Cue(2.5, 4.25, "Second line continues here"),
        Cue(3723.004, 3725.0, "late"),
    ]


def test_parse_vtt() -> None:
    assert parse_subtitles(VTT) == [
        Cue(1.0, 3.5, "Welcome to the show"),
        Cue(4.0, 5.0, "second cue"),
    ]


def test_rolling_captions_keep_each_line_once() -> None:
    cues = parse_subtitles(ROLLING)
    assert " ".join(c.text for c in cues) == "we start here and then continue to the end"
    assert [c.t0 for c in cues] == [0.0, 2.01, 4.01]


def test_sidecar_discovery(tmp_path: Path) -> None:
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"")
    assert find_sidecar(video) is None
    for name in ("talk2.srt", "talk.part2.srt", "talk.de.vtt"):
        (tmp_path / name).write_text(SRT, encoding="utf-8")
    assert find_sidecar(video) == (tmp_path / "talk.de.vtt", "de")  # the only one for talk.mp4
    (tmp_path / "talk.en.vtt").write_text(VTT, encoding="utf-8")
    assert find_sidecar(video) == (tmp_path / "talk.en.vtt", "en")  # English before others
    (tmp_path / "talk.srt").write_text(SRT, encoding="utf-8")
    assert find_sidecar(video) == (tmp_path / "talk.srt", None)  # exact name first
    odd = tmp_path / "odd[1].mp4"  # glob metacharacters in the name
    odd.write_bytes(b"")
    (tmp_path / "odd[1].srt").write_text(SRT, encoding="utf-8")
    assert find_sidecar(odd) == (tmp_path / "odd[1].srt", None)


def _mkv_with_subtitles(path: Path, srt: Path) -> Path:
    with av.open(str(srt)) as src, av.open(str(path), "w") as out:
        vs = out.add_stream("libx264", rate=4)
        vs.codec_context.width, vs.codec_context.height = 64, 64
        vs.codec_context.pix_fmt = "yuv420p"
        sub_in = src.streams.subtitles[0]
        sub_out = out.add_stream_from_template(sub_in)
        sub_out.metadata["language"] = "eng"
        for i in range(24):
            frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 4)
            out.mux(vs.encode(frame))
        out.mux(vs.encode(None))
        for pkt in src.demux(sub_in):
            if pkt.size:
                pkt.stream = sub_out
                out.mux(pkt)
    return path


def test_sources_in_order(tmp_path: Path) -> None:
    srt = tmp_path / "subs.srt"
    srt.write_text(
        SRT.replace("01:02:03,004 --> 01:02:05,000", "00:00:05,000 --> 00:00:05,500"),
        encoding="utf-8",
        newline="",  # as it is, on Windows too
    )
    video = _mkv_with_subtitles(tmp_path / "movie.mkv", srt)
    embedded = load_transcript(video)
    assert embedded is not None and embedded.source == "embedded"
    assert embedded.language == "eng" and embedded.origin == "stream 1 (srt)"
    assert [(round(c.t0, 3), round(c.t1, 3), c.text) for c in embedded.cues] == [
        (0.5, 2.0, "Hello there & welcome"),
        (2.5, 4.25, "Second line continues here"),
        (5.0, 5.5, "late"),
    ]
    (tmp_path / "movie.en.vtt").write_text(VTT, encoding="utf-8")
    side = load_transcript(video)
    assert side is not None and side.source == "sidecar" and side.language == "en"
    given = load_transcript(video, subtitles=srt)
    assert given is not None and given.source == "file" and given.cues[0].text.startswith("Hello")
    with pytest.raises(errors.MotusError):
        load_transcript(tmp_path / "nope.mp4")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg command")
def test_subtitles_inside_an_mp4(tmp_path: Path) -> None:
    srt, video = tmp_path / "a.srt", tmp_path / "movie.mp4"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,500\nHello, <i>world</i> & friends\n\n"
        "2\n00:00:05,250 --> 00:00:07,000\n"
        "Caf\u00e9 one\n\u0928\u092e\u0938\u094d\u0924\u0947 two\n",
        encoding="utf-8",
    )
    picture = ["-f", "lavfi", "-i", "color=size=64x64:rate=4:duration=8", "-i", str(srt)]
    kept = ["-c:v", "mpeg4", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", str(video)]
    subprocess.run(["ffmpeg", "-loglevel", "error", *picture, *kept], check=True)
    found = load_transcript(video)
    assert found is not None and found.origin == "stream 1 (mov_text)" and found.language == "eng"
    assert [(round(c.t0, 2), round(c.t1, 2), c.text) for c in found.cues] == [
        (1.0, 3.5, "Hello, world & friends"),
        (5.25, 7.0, "Caf\u00e9 one \u0928\u092e\u0938\u094d\u0924\u0947 two"),
    ]


def test_no_transcript(clip: Clip) -> None:
    assert load_transcript(clip("h264_mp4")) is None


COOKING = [
    "pasta",
    "boil",
    "water",
    "salt",
    "sauce",
    "tomato",
    "garlic",
    "basil",
    "olive",
    "oil",
    "simmer",
    "stir",
    "noodles",
]
ENGINE = [
    "engine",
    "spark",
    "plug",
    "wrench",
    "oil",
    "filter",
    "piston",
    "cylinder",
    "battery",
    "coolant",
    "torque",
    "bolt",
]


def two_topics(seed: int = 0, seconds: float = 240.0, switch: float = 120.0) -> Transcript:
    rng = np.random.default_rng(seed)
    cues = []
    for t in np.arange(0.0, seconds, 3.0):
        vocab = COOKING if t < switch else ENGINE
        words = rng.choice(vocab, size=6)
        cues.append(Cue(float(t), float(t) + 2.8, "so now we " + " ".join(words)))
    return Transcript(tuple(cues), "file", "synthetic")


def test_semantic_shift_at_the_topic_change() -> None:
    shifts = semantic_shifts(two_topics())
    assert [c.kind for c in shifts] == ["semantic_shift"]
    assert shifts[0].t == pytest.approx(120.0, abs=3.0)
    one_topic = Transcript(tuple(c for c in two_topics(switch=1e9).cues), "file", "synthetic")
    assert semantic_shifts(one_topic) == []
    assert semantic_shifts(Transcript((), "file", "empty")) == []


def test_search_and_relevance() -> None:
    tr = two_topics()
    hits = search(tr, "How do I change the spark plug?", top_k=3)
    assert hits and all(h.t0 >= 117.0 for h in hits)
    assert hits == sorted(hits, key=lambda h: -h.score)
    assert search(tr, "quantum chromodynamics") == []
    t = np.arange(0, 240, 0.5)
    rel = relevance(tr, "tomato sauce", t)
    assert rel.max() == 1.0 and rel[t < 118].mean() > 0.3 and rel[t > 125].max() == 0.0
    assert relevance(tr, "", t).max() == 0.0


def test_tokens_and_json_round_trip() -> None:
    assert tokens("The engine's spark-plug, and THE oil!") == ["engine's", "spark", "plug", "oil"]
    tr = two_topics()
    assert Transcript.from_json(tr.to_json()).cues[:3] == tuple(
        Cue(round(c.t0, 3), round(c.t1, 3), c.text) for c in tr.cues[:3]
    )
    assert tr.text(0.0, 6.0).count("so now we") == 2
