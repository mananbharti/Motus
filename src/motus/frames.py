"""Frame extraction: decode chosen timestamps and resize each frame to its resolution tier.

Unlike the Tier 1 pass this is an ordinary decode (deblocking on, FFmpeg's own threading), since
these pixels are what the model sees. Requests are sorted and split into contiguous runs, one
decoder per run; a decoder seeks only when the next timestamp is behind it or more than
``reseek_s`` ahead, and otherwise decodes forward. Each request returns the frame displayed at
that time: the last frame whose timestamp is not after it, so a timestamp taken from the novelty
curve's frame grid returns exactly that frame.

Images keep the display geometry: non-square pixels are stretched to their display aspect ratio
and rotation metadata (phone recordings) is applied. The tier is the longer side in pixels and
never exceeds the source.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import av
from PIL import Image

from motus import errors
from motus.codecs import _is_cover_art
from motus.packets import _rational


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


def _run(
    path: Path, requests: list[tuple[int, float, int]], reseek_s: float, threads: int
) -> list[tuple[int, ExtractedFrame]]:
    out: list[tuple[int, ExtractedFrame]] = []
    with av.open(str(path)) as container:
        vs = next(s for s in container.streams.video if not _is_cover_art(s))
        vs.codec_context.thread_type = "AUTO"
        vs.codec_context.thread_count = threads
        tb = float(_rational(vs.time_base))
        origin = container.start_time / 1e6 if container.start_time is not None else 0.0
        sar = float(vs.sample_aspect_ratio) if vs.sample_aspect_ratio else 1.0

        def timed(frames: Iterator[av.VideoFrame]) -> Iterator[Timed]:
            for f in frames:
                if f.pts is None:
                    raise errors.unreadable(str(path), "frames carry no timestamps")
                yield f.pts * tb - origin, f

        def seek_to(want: float) -> Iterator[Timed]:
            # Containers without an index may land after the target: back off until the first
            # decoded frame is at or before ``want`` (or the seek reaches the start).
            back = 0.0
            while True:
                target = max(0.0, want - back)
                if target > 0.0:
                    container.seek(int((target + origin) / tb), stream=vs, backward=True)
                else:  # a global seek to 0 reaches the first packet; in MPEG-TS a stream seek
                    container.seek(0, backward=True)  # to the first timestamp can land late
                stream = timed(container.decode(vs))
                first = next(stream, None)
                if first is not None and first[0] <= want + EPS:
                    return chain([first], stream)
                if target == 0.0:  # nothing earlier to try
                    return chain([first] if first is not None else [], stream)
                back = max(1.0, back * 4)  # landed late, or past the last keyframe: go earlier

        stream: Iterator[Timed] | None = None
        prev: Timed | None = None  # newest frame at or before the current request
        head: Timed | None = None  # decoded, after ``prev``, not yet consumed
        for order, want, tier in requests:
            pos = head[0] if head is not None else prev[0] if prev is not None else None
            if (
                stream is None
                or pos is None
                or (prev is not None and want < prev[0] - EPS)
                or want - pos > reseek_s
            ):
                stream, prev, head = seek_to(want), None, None
            while True:
                if head is None:
                    head = next(stream, None)
                    if head is None:
                        break  # end of stream: the last frame stays on screen
                if head[0] > want + EPS:
                    break
                prev, head = head, None
            chosen = prev if prev is not None else head  # before the first frame: the first
            if chosen is None:
                raise errors.unreadable(str(path), f"no frame decoded at {want:.3f} s")
            image = _to_image(chosen[1], tier, sar)
            out.append((order, ExtractedFrame(want, chosen[0], tier, image)))
    return out


def extract(
    path: str | Path,
    requests: list[tuple[float, int]],
    *,
    workers: int = 4,
    reseek_s: float = 3.0,
) -> list[ExtractedFrame]:
    """Decode the frames shown at each ``(time_s, tier)`` request; results in request order."""
    p = Path(path)
    if not p.is_file():
        raise errors.input_not_found(str(path))
    if not requests:
        return []
    try:
        av.open(str(p)).close()
    except av.error.FFmpegError as e:
        raise errors.unreadable(str(path), str(e)) from e
    ordered = sorted((t, order, tier) for order, (t, tier) in enumerate(requests))
    jobs = [(order, t, tier) for t, order, tier in ordered]
    k = max(1, min(workers, len(jobs)))
    runs = [jobs[i * len(jobs) // k : (i + 1) * len(jobs) // k] for i in range(k)]
    threads = max(1, 4 // k)  # a little frame threading per decoder when there are few runs
    with ThreadPoolExecutor(k) as ex:
        parts = list(ex.map(lambda r: _run(p, r, reseek_s, threads), runs))
    return [f for _, f in sorted((x for part in parts for x in part), key=lambda x: x[0])]
