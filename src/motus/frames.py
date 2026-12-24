"""Frame extraction: decode chosen timestamps and resize each frame to its resolution tier.

Unlike the Tier 1 pass this is an ordinary decode (deblocking on, FFmpeg's own threading), since
these pixels are what the model sees. Requests are sorted and split into contiguous runs, one
decoder per run. Each request returns the frame displayed at that time: the last frame whose
timestamp is not after it, so a timestamp taken from the novelty curve's frame grid returns
exactly that frame.

A frame needs everything since the keyframe before it, so what is decoded is kept to a minimum:

- A decoder jumps ahead whenever a keyframe lies between it and the next request (read from the
  file's index in MP4; elsewhere it jumps when the request is more than ``reseek_s`` ahead).
- A keyframe asked for by its own timestamp is decoded alone.
- On the way to any other frame, frames that no other frame depends on are skipped until
  ``GUARD_S`` before it (H.264 and MPEG only: see ``SKIPPABLE``).

None of this may change the answer. After every request the timestamps of the packets read are
compared with the frame found; if a later frame was due, it is found again decoding everything.

Images keep the display geometry: non-square pixels are stretched to their display aspect ratio
and rotation metadata (phone recordings) is applied. The tier is the longer side in pixels and
never exceeds the source.
"""

from __future__ import annotations

import io
import os
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import av
from PIL import Image

from motus import errors
from motus.media import DECODE, check_packet, decoders, is_cover_art, open_media
from motus.packets import _rational

T = TypeVar("T")


@dataclass(frozen=True)
class ExtractedFrame:
    requested_t: float
    t: float  # presentation time of the frame returned
    tier: int
    image: Image.Image

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size

    def encode(self, fmt: str = "JPEG", quality: int = 90) -> bytes:
        buf = io.BytesIO()
        img = self.image.convert("RGB") if fmt.upper() == "JPEG" else self.image
        img.save(buf, format=fmt, quality=quality)
        return buf.getvalue()


def display_size(width: int, height: int, sar: float, rotation: int) -> tuple[int, int]:
    """Display width and height after the sample aspect ratio and a 90/270 degree rotation."""
    w = width * sar if sar > 0 else float(width)
    dw, dh = round(w), height
    return (dh, dw) if rotation % 180 == 90 else (dw, dh)


def fit(width: int, height: int, long_side: int) -> tuple[int, int]:
    """Scale ``(width, height)`` so the longer side is ``long_side``; never upscale."""
    scale = min(1.0, long_side / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


EPS = 1e-6
GUARD_S = 0.5
WORKERS = min(8, os.cpu_count() or 4)  # decoders at once
LARGE = 1920 * 1088  # pictures of more pixels than this get half as many: each decoder holds a
# dozen or more of them, 12 MB apiece in 4K
# Codecs whose streams say which frames nothing else depends on. HEVC says so only within one
# temporal layer (frames of a higher layer may still need them), and the decoders of VP9 and AV1
# either ignore the request or fix it when they open.
SKIPPABLE = frozenset({"h264", "mpeg1video", "mpeg2video", "mpeg4"})
Timed = tuple[float, av.VideoFrame]


def _to_image(frame: av.VideoFrame, tier: int, sar: float) -> Image.Image:
    dw, dh = display_size(frame.width, frame.height, sar, 0)  # stretch first, rotate after
    w, h = fit(dw, dh, tier)  # rotation does not change which side is longer
    img = frame.reformat(width=w, height=h, format="rgb24", interpolation="AREA").to_image()
    rotation = int(getattr(frame, "rotation", 0) or 0) % 360
    if rotation:
        # FFmpeg reports the display matrix angle counter-clockwise; PIL rotates the same way
        img = img.rotate(rotation, expand=True)
    return img


class _Reader:
    """One decoder over one file, moved forward from request to request."""

    def __init__(self, path: Path, container: Any, reseek_s: float, threads: int) -> None:
        self.path, self.container, self.reseek_s = path, container, reseek_s
        self.stream = next(s for s in container.streams.video if not is_cover_art(s))
        self.codec = self.stream.codec_context
        self.codec.options = DECODE
        self.codec.thread_type = "AUTO"
        self.codec.thread_count = threads
        self.skips = self.codec.name in SKIPPABLE
        self.tb = float(_rational(self.stream.time_base))
        self.origin = container.start_time / 1e6 if container.start_time is not None else 0.0
        self.indexed = "mp4" in container.format.name  # the header lists every frame
        self.packets: Iterator[av.Packet[Any]] | None = None  # None: nowhere yet, seek first
        self.due: list[float] = []  # times of the packets read and not yet passed
        self.ready: deque[Timed] = deque()  # decoded frames later than the last request
        self.shown: Timed | None = None  # the newest frame at or before the last request
        self.last_dts: int | None = None

    def _time(self, pts: int) -> float:
        return pts * self.tb - self.origin

    def _stamp(self, t: float) -> int:
        return round((t + self.origin) / self.tb)

    def _seek(self, t: float) -> None:
        if t > 0.0:
            self.container.seek(self._stamp(t), stream=self.stream, backward=True)
        else:  # a global seek to 0 reaches the first packet; in MPEG-TS a stream seek to the
            self.container.seek(0, backward=True)  # first timestamp can land late
        self.packets = self.container.demux(self.stream)
        self.due, self.shown, self.last_dts = [], None, None
        self.ready.clear()

    def _behind(self, want: float) -> bool:
        """Whether to seek for ``want`` instead of decoding on from here."""
        at = self.ready[0][0] if self.ready else self.shown[0] if self.shown else None
        if self.packets is None or at is None:
            return True
        if self.shown is not None and want < self.shown[0] - EPS:
            return True
        if self.indexed and self.last_dts is not None:
            entries = self.stream.index_entries
            k = entries.search_timestamp(self._stamp(want), backward=True, any_frame=False)
            if k >= 0:
                return bool(entries[k].timestamp > self.last_dts)  # a keyframe lies ahead
        return want - at > self.reseek_s

    def _alone(self, want: float) -> Timed | None:
        """After a seek: the keyframe at exactly ``want``, if that is where the file now is."""
        assert self.packets is not None
        first = next(self.packets, None)
        if first is None or not first.is_keyframe or first.pts is None:
            return None
        if abs(self._time(first.pts) - want) > EPS:
            return None
        check_packet(first, self.path)
        self.codec.skip_frame = "DEFAULT"
        self.packets = None  # the decoder is drained here; whatever comes next seeks
        for f in [*self.codec.decode(first), *self.codec.decode(None)]:
            if f.pts is not None and abs(self._time(f.pts) - want) <= EPS:
                return self._time(f.pts), f
        return None

    def _advance(self, want: float, every: bool) -> None:
        """Decode until the frame shown at ``want`` is known (``shown``), or the file ends."""
        assert self.packets is not None
        while True:
            while self.ready and self.ready[0][0] <= want + EPS:
                self.shown = self.ready.popleft()
            if self.ready or (self.shown is not None and self.shown[0] >= want - EPS):
                return
            packet = next(self.packets, None)
            if packet is None:
                return  # end of stream: the last frame stays on screen
            t = self._time(packet.pts) if packet.pts is not None else None
            skip = self.skips and not every and t is not None and t < want - GUARD_S
            self.codec.skip_frame = "NONREF" if skip else "DEFAULT"
            if t is not None and not packet.is_discard:
                self.due.append(t)
            if packet.dts is not None:
                self.last_dts = packet.dts
            check_packet(packet, self.path)
            for f in packet.decode():
                if f.pts is None:
                    raise errors.unreadable(str(self.path), "frames carry no timestamps")
                self.ready.append((self._time(f.pts), f))

    def find(self, want: float, every: bool = False) -> Timed:
        """The frame displayed at ``want`` seconds; the first or last one outside the video."""
        if every or self._behind(want):
            # Containers without an index may land after the target: go back further until the
            # first decoded frame is at or before ``want`` (or the seek reaches the start).
            back = 0.0
            while True:
                target = max(0.0, want - back)
                self._seek(target)
                if back == 0.0 and not every:
                    if (alone := self._alone(want)) is not None:
                        return alone
                    self._seek(target)
                self._advance(want, every)
                if self.shown is not None or target == 0.0:
                    break
                back = max(1.0, back * 4)  # landed late, or past the last keyframe
        else:
            self._advance(want, every)
        found = self.shown or (self.ready[0] if self.ready else None)
        expected = max((t for t in self.due if t <= want + EPS), default=None)
        if not every and expected is not None and (found is None or found[0] < expected - EPS):
            return self.find(want, every=True)  # a skipped frame was the one on screen
        if found is None:
            raise errors.unreadable(str(self.path), f"no frame decoded at {want:.3f} s")
        self.due = [t for t in self.due if t > want]
        return found


def _run(
    path: Path,
    requests: list[tuple[int, float, int]],
    then: Callable[[int, ExtractedFrame], T],
    reseek_s: float,
    threads: int,
) -> list[tuple[int, T]]:
    out: list[tuple[int, T]] = []
    with open_media(path) as container:
        reader = _Reader(path, container, reseek_s, threads)
        ratio = reader.stream.sample_aspect_ratio
        sar = float(ratio) if ratio else 1.0
        for order, want, tier in requests:
            t, frame = reader.find(want)
            image = _to_image(frame, tier, sar)
            out.append((order, then(order, ExtractedFrame(want, t, tier, image))))
    return out


def extract(
    path: str | Path,
    requests: list[tuple[float, int]],
    *,
    workers: int = WORKERS,
    reseek_s: float = 3.0,
) -> list[ExtractedFrame]:
    """Decode the frames shown at each ``(time_s, tier)`` request; results in request order."""
    return extract_each(path, requests, lambda _, f: f, workers=workers, reseek_s=reseek_s)


def extract_each(
    path: str | Path,
    requests: list[tuple[float, int]],
    then: Callable[[int, ExtractedFrame], T],
    *,
    workers: int = WORKERS,
    reseek_s: float = 3.0,
) -> list[T]:
    """What ``then`` makes of each frame, given its place among the requests. It is called as
    soon as the frame is there, on several threads, so that large frames need not all be held."""
    p = Path(path)
    if not p.is_file():
        raise errors.input_not_found(str(path))
    if not requests:
        return []
    with open_media(p) as container:
        sizes = [s.codec_context.width * s.codec_context.height for s in container.streams.video]
    pixels = max(sizes, default=0)
    workers = decoders(pixels, (workers + 1) // 2 if pixels > LARGE else workers)
    ordered = sorted((t, order, tier) for order, (t, tier) in enumerate(requests))
    jobs = [(order, t, tier) for t, order, tier in ordered]
    k = max(1, min(workers, len(jobs)))
    runs = [jobs[i * len(jobs) // k : (i + 1) * len(jobs) // k] for i in range(k)]
    threads = max(1, 4 // k)  # a little frame threading per decoder when there are few runs
    try:
        with ThreadPoolExecutor(k) as ex:
            parts = list(ex.map(lambda r: _run(p, r, then, reseek_s, threads), runs))
    except av.error.FFmpegError as e:
        raise errors.unreadable(str(path), f"decoding failed: {e.strerror or e}") from e
    return [f for _, f in sorted((x for part in parts for x in part), key=lambda x: x[0])]
