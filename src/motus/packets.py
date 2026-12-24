"""Tier 0: packet statistics from a demux pass. No decoding.

Per video packet: presentation time, coded size, container keyframe flag, and the picture
type (I/P/B) and hidden-frame flag read from the packet's own headers. Per audio packet:
time, size and duration. Arrays come back in presentation order.

Cost: one sequential read of the file plus a few header bytes per packet.
"""

from __future__ import annotations

import math
import time
from array import array
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import numpy.typing as npt

from motus import errors
from motus.bitstream import FrameType, make_parser
from motus.media import FRAMES, codec, is_cover_art, open_media, reading

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
I8 = npt.NDArray[np.int8]
BOOL = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class VideoPackets:
    t: F64  # seconds from container start, sorted ascending
    pts: I64  # raw timestamps in ``time_base`` (for seeking); -1 when unknown
    size: I64  # coded bytes
    key: BOOL  # container keyframe flag
    ftype: I8  # FrameType values
    hidden: BOOL  # packet carries a decoded-but-never-shown frame
    time_base: Fraction
    codec: str
    fps: float

    @property
    def n(self) -> int:
        return int(self.t.size)

    @property
    def duration_s(self) -> float:
        if self.n == 0:
            return 0.0
        return float(self.t[-1] - self.t[0]) + (1.0 / self.fps if self.fps else 0.0)

    def type_counts(self) -> dict[str, int]:
        return {ft.name: int((self.ftype == ft).sum()) for ft in FrameType}


@dataclass(frozen=True)
class AudioPackets:
    t: F64
    size: I64
    dur: F64
    codec: str
    sample_rate: int


@dataclass(frozen=True)
class Tier0:
    video: VideoPackets
    audio: AudioPackets | None
    elapsed_s: float

    @property
    def x_realtime(self) -> float:
        return self.video.duration_s / self.elapsed_s if self.elapsed_s > 0 else math.inf


def _rational(tb: object) -> Fraction:
    """PyAV time bases are Fraction-like; fall back to 1/90000 when a stream has none."""
    if tb is None:
        return Fraction(1, 90000)
    return Fraction(int(tb.numerator), int(tb.denominator))  # type: ignore[attr-defined]


def read_tier0(path: str | Path, *, audio: bool = True, max_seconds: float | None = None) -> Tier0:
    """Demux ``path`` once and return per-packet statistics for video (and audio)."""
    t0 = time.perf_counter()
    with open_media(path) as container, reading(path):
        videos = [s for s in container.streams.video if not is_cover_art(s)]
        if not videos:
            raise errors.no_video_stream(str(path))
        vs = videos[0]
        vcc = vs.codec_context
        parser = make_parser(vcc.name, vcc.extradata)
        rate = vs.average_rate or vs.guessed_rate or vs.base_rate
        fps = float(rate) if rate else 0.0
        a_s = container.streams.audio[0] if audio and container.streams.audio else None
        if a_s is not None and codec(a_s) is None:
            a_s = None
        origin = container.start_time / 1e6 if container.start_time is not None else 0.0
        vtb = _rational(vs.time_base)
        vtb_s = float(vtb)
        atb_s = float(_rational(a_s.time_base)) if a_s is not None else 0.0

        v_pts, v_t, v_size = array("q"), array("d"), array("q")
        v_key, v_type, v_hidden = array("b"), array("b"), array("b")
        a_t, a_size, a_dur = array("d"), array("q"), array("d")

        streams: list[int | av.stream.Stream] = [vs] if a_s is None else [vs, a_s]
        for pkt in container.demux(streams):
            if pkt.size == 0 or pkt.is_discard:
                continue
            ts = pkt.pts if pkt.pts is not None else pkt.dts
            if pkt.stream is vs:
                sec = ts * vtb_s - origin if ts is not None else math.nan
                if max_seconds is not None and sec > max_seconds:
                    break
                if len(v_t) == FRAMES:
                    raise errors.too_large(str(path), f"a video of over {FRAMES:,} frames")
                v_pts.append(ts if ts is not None else -1)
                v_t.append(sec)
                v_size.append(pkt.size)
                v_key.append(pkt.is_keyframe)
                if parser is not None:
                    parsed = parser(memoryview(pkt))  # type: ignore[arg-type]
                    v_type.append(int(parsed.ftype))
                    v_hidden.append(parsed.hidden)
            else:
                if len(a_t) == FRAMES:
                    raise errors.too_large(str(path), f"a soundtrack of over {FRAMES:,} packets")
                a_t.append(ts * atb_s - origin if ts is not None else math.nan)
                a_size.append(pkt.size)
                a_dur.append(pkt.duration * atb_s if pkt.duration else 0.0)

        n = len(v_t)
        t = np.asarray(v_t, dtype=np.float64)
        if n and np.isnan(t).any():  # missing timestamps: fall back to frame index / fps
            idx = np.arange(n, dtype=np.float64)
            t = np.where(np.isnan(t), idx / (fps or 25.0), t)
        if parser is None:
            ftype = np.where(np.asarray(v_key, dtype=bool), FrameType.I, FrameType.UNKNOWN)
            hidden = np.zeros(n, dtype=bool)
        else:
            ftype = np.asarray(v_type, dtype=np.int8)
            hidden = np.asarray(v_hidden, dtype=bool)
        order = np.argsort(t, kind="stable")
        video = VideoPackets(
            t=t[order],
            pts=np.asarray(v_pts, dtype=np.int64)[order],
            size=np.asarray(v_size, dtype=np.int64)[order],
            key=np.asarray(v_key, dtype=bool)[order],
            ftype=ftype.astype(np.int8)[order],
            hidden=hidden[order],
            time_base=vtb,
            codec=vcc.name,
            fps=fps,
        )
        audio_packets = None
        if a_s is not None:
            ao = np.argsort(np.asarray(a_t), kind="stable")
            audio_packets = AudioPackets(
                np.asarray(a_t, dtype=np.float64)[ao],
                np.asarray(a_size, dtype=np.int64)[ao],
                np.asarray(a_dur, dtype=np.float64)[ao],
                a_s.codec_context.name,
                int(a_s.codec_context.sample_rate or 0),
            )
    return Tier0(video, audio_packets, time.perf_counter() - t0)
