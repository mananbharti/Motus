"""Tier 1: motion-vector and quantiser statistics from one decode pass.

The video is decoded with ``flags2=+export_mvs`` and ``export_side_data=venc_params`` and each
frame's side data is reduced to a few numbers. Only bitstream syntax is used, so the in-loop
deblocking filter is skipped (``skip_loop_filter=all``): it changes pixels, never the exported
vectors or quantisers (the tests check this field for field), and it saves decode time. Pixels
from this pass are never shown to a model; frames are extracted separately.

Parallelism. FFmpeg's frame-threaded H.264 decoder exports wrong vectors for some B-frames, and
different ones from run to run (measured with PyAV 19.1 / libavcodec 63: 3-15 of 192 frames on a
B-frame test clip, 0 when single-threaded). So each decoder runs single-threaded, and the file is
split at keyframes into chunks decoded concurrently (PyAV releases the GIL while decoding). A
chunk must start exactly on its keyframe; if any does not, the whole file is decoded again in one
sequential pass rather than return a gap.

Per frame, in presentation order:

- ``mv_mean``, ``mv_p95``: block-area-weighted mean and 95th percentile of |MV|, in pixels.
- ``mv_zero``: area fraction of blocks that move less than half a pixel.
- ``mv_spread``: area-weighted standard deviation of the vector field, in pixels. A camera pan
  has a large mean and a small spread; one person moving in a static shot the reverse.
- ``qp``: area-weighted mean quantiser (frame QP plus per-block deltas).

A frame without vectors (an intra frame, or a codec whose decoder exports none) gets NaN, never
0. Vectors span the distance to their reference: a P-frame that follows two B-frames reports
about three frames' worth of motion. ``novelty.motion_signal`` therefore normalises per picture
type, as ``novelty.bytes_signal(mode="per_type")`` does for packet sizes.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import av
import av.sidedata.sidedata as sd
import numpy as np
import numpy.typing as npt
from av.sidedata.encparams import VideoEncParams

from motus import errors
from motus.bitstream import FrameType
from motus.media import DECODE, decoders, is_cover_art, open_media
from motus.packets import VideoPackets, _rational, read_tier0

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
I8 = npt.NDArray[np.int8]

ZERO_MV_PX = 0.5
# AVPictureType -> FrameType. S (MPEG-4 global motion) and SP are predicted; SI is intra.
_PICT = {1: FrameType.I, 2: FrameType.P, 3: FrameType.B, 4: FrameType.P, 5: FrameType.I,
         6: FrameType.P, 7: FrameType.B}  # fmt: skip
_MV = sd.Type.MOTION_VECTORS
_QP = sd.Type.VIDEO_ENC_PARAMS
_NAN4 = (math.nan, math.nan, math.nan, math.nan)


@dataclass(frozen=True)
class MotionStats:
    t: F64  # seconds from container start (same clock as Tier 0), ascending
    pts: I64  # frame timestamps in the stream time base; -1 when unknown
    ftype: I8  # decoder-reported picture type (FrameType values)
    mv_mean: F64
    mv_p95: F64
    mv_zero: F64
    mv_spread: F64
    qp: F64
    width: int
    height: int
    codec: str
    workers: int
    chunks: int  # decoded independently; 1 after a sequential fallback
    elapsed_s: float
    error: str | None = None  # decoding stopped early; the arrays cover what was decoded
    fallback: str | None = None  # why chunked decoding was abandoned, if it was

    @property
    def n(self) -> int:
        return int(self.t.size)

    @property
    def duration_s(self) -> float:
        return float(self.t[-1] - self.t[0]) if self.n > 1 else 0.0

    @property
    def x_realtime(self) -> float:
        return self.duration_s / self.elapsed_s if self.elapsed_s > 0 else math.inf

    @property
    def has_motion_vectors(self) -> bool:
        return bool(np.isfinite(self.mv_mean).any())

    @property
    def has_qp(self) -> bool:
        return bool(np.isfinite(self.qp).any())


def _wsum(w: F64, x: npt.NDArray[np.floating] | npt.NDArray[np.integer]) -> float:
    # Deliberately not ``w @ x``: a dot product goes to BLAS, and OpenBLAS's own thread pool,
    # started for every frame, stalls the concurrent chunk decoders (measured 7.8x -> 40x).
    return float(np.multiply(w, x).sum())


def mv_stats(mvs: npt.NDArray[np.void]) -> tuple[float, float, float, float]:
    """(mean, p95, zero fraction, spread) of one frame's motion vectors, weighted by block area."""
    if mvs.size == 0:
        return _NAN4
    w = mvs["w"].astype(np.float64) * mvs["h"]
    total = float(w.sum())
    if total <= 0:
        return _NAN4
    scale = np.maximum(mvs["motion_scale"], 1).astype(np.float64)
    mx = mvs["motion_x"] / scale
    my = mvs["motion_y"] / scale
    mag = np.hypot(mx, my)
    mean = _wsum(w, mag) / total
    order = np.argsort(mag, kind="stable")
    cum = np.cumsum(w[order])
    p95 = float(mag[order][min(int(np.searchsorted(cum, 0.95 * total)), mag.size - 1)])
    zero = float(w[mag < ZERO_MV_PX].sum()) / total
    cx, cy = _wsum(w, mx) / total, _wsum(w, my) / total
    spread = math.sqrt(max(0.0, _wsum(w, (mx - cx) ** 2 + (my - cy) ** 2) / total))
    return mean, p95, zero, spread


def mean_qp(params: VideoEncParams) -> float:
    """Frame QP plus the area-weighted mean per-block delta, read straight from the side data.

    Equivalent to ``params.qp_map().mean()`` for H.264 (checked in the tests) and about 50x
    cheaper, since ``qp_map`` builds the map block by block in Python.
    """
    base = float(params.qp)
    nb, size, offset = int(params.nb_blocks), int(params.block_size), int(params.blocks_offset)
    if nb == 0 or size < 20:
        return base
    raw = np.frombuffer(params, dtype=np.uint8)
    # AVVideoBlockParams: int src_x, src_y, w, h; int32 delta_qp (stride ``block_size``)
    blocks = raw[offset : offset + nb * size].view(np.int32).reshape(nb, size // 4)
    w = blocks[:, 2].astype(np.float64) * blocks[:, 3]
    total = float(w.sum())
    return base + (_wsum(w, blocks[:, 4]) / total if total > 0 else 0.0)


Row = tuple[float, int, int, float, float, float, float, float]


@dataclass(frozen=True)
class _Chunk:
    start_pts: int | None  # keyframe that opens the chunk; None = from the beginning of the file
    end_pts: int | None  # first pts of the next chunk; None = to the end
    back_pts: int | None = None  # the keyframe before ``start_pts``: second seek target


@dataclass(frozen=True)
class _Decoded:
    rows: list[Row]
    error: str | None
    width: int
    height: int
    codec: str


def plan_chunks(packets: VideoPackets, workers: int, per_worker: int = 4) -> list[_Chunk]:
    """Split at keyframes into about ``workers * per_worker`` chunks of similar coded size."""
    whole = [_Chunk(None, None)]
    if workers <= 1 or packets.n == 0 or (packets.pts < 0).any():
        return whole
    keys = np.nonzero(packets.key)[0]
    keys = keys[keys > 0]
    if keys.size == 0:
        return whole
    cum = np.cumsum(packets.size)
    k = min(int(keys.size) + 1, workers * per_worker)
    goals = cum[-1] * np.arange(1, k) / k
    picks = keys[np.clip(np.searchsorted(cum[keys], goals), 0, keys.size - 1)]
    bounds = sorted({int(packets.pts[i]) for i in picks})
    key_pts = np.sort(packets.pts[packets.key])
    back = {b: int(key_pts[j - 1]) if (j := int(np.searchsorted(key_pts, b))) > 0 else None
            for b in bounds}  # fmt: skip
    edges: list[int | None] = [None, *bounds, None]
    return [_Chunk(a, b, back[a] if a is not None else None) for a, b in pairwise(edges)]


def _positioned(
    container: av.container.InputContainer, vs: av.video.stream.VideoStream, chunk: _Chunk
) -> Iterator[av.Packet[av.video.stream.VideoStream]]:
    """Demux from a packet at or before the chunk's keyframe in decode order.

    Containers without an index (MPEG-TS, raw streams) can land just past the requested
    keyframe; the decoder would then skip to the following one. So check the first packet, and
    if it is late, seek once more to the keyframe before. If that is late too, yield nothing:
    the empty chunk fails the join check and the file is decoded sequentially instead.
    """
    if chunk.start_pts is None:
        yield from container.demux(vs)
        return
    for target in (chunk.start_pts, chunk.back_pts):
        if target is None:
            continue
        container.seek(target, stream=vs, backward=True, any_frame=False)
        stream = container.demux(vs)
        first = next((pkt for pkt in stream if pkt.size), None)
        if first is None or first.pts is None:
            return
        if first.pts < chunk.start_pts or (first.pts == chunk.start_pts and first.is_keyframe):
            yield first
            yield from stream
            return


def _decode(
    path: Path,
    chunk: _Chunk,
    options: dict[str, str],
    qp: bool,
    max_seconds: float | None,
) -> _Decoded:
    rows: list[Row] = []
    error: str | None = None
    with open_media(path) as container:
        vs = next(s for s in container.streams.video if not is_cover_art(s))
        cc = vs.codec_context
        cc.options = cast(Any, options)
        cc.thread_type = "SLICE"  # never FRAME: see the module docstring
        cc.thread_count = 1
        tb = float(_rational(vs.time_base))
        origin = container.start_time / 1e6 if container.start_time is not None else 0.0
        rate = vs.average_rate or vs.guessed_rate or vs.base_rate
        fps = float(rate) if rate else 25.0
        try:
            for i, frame in enumerate(_frames(cc, _positioned(container, vs, chunk))):
                pts = frame.pts
                if pts is not None and chunk.start_pts is not None and pts < chunk.start_pts:
                    continue  # leading frames that belong to the previous chunk
                if pts is not None and chunk.end_pts is not None and pts >= chunk.end_pts:
                    break  # output is in display order: everything before end_pts is done
                sec = pts * tb - origin if pts is not None else i / fps
                if max_seconds is not None and sec > max_seconds:
                    break
                vectors = frame.side_data.get(_MV)
                stats = mv_stats(vectors.to_ndarray()) if vectors is not None else _NAN4
                params = frame.side_data.get(_QP) if qp else None
                q = mean_qp(params) if params is not None else math.nan
                ptype = int(_PICT.get(int(frame.pict_type), FrameType.UNKNOWN))
                rows.append((sec, pts if pts is not None else -1, ptype, *stats, q))
        except av.error.FFmpegError as e:
            where = f"{rows[-1][0]:.2f} s" if rows else "the start"
            error = f"decoding stopped after {where}: {e}"
        return _Decoded(rows, error, int(cc.width), int(cc.height), str(cc.name))


def _frames(
    cc: av.video.codeccontext.VideoCodecContext,
    packets: Iterator[av.Packet[av.video.stream.VideoStream]],
) -> Iterator[av.VideoFrame]:
    for pkt in packets:  # the demuxer ends with an empty packet, which flushes the decoder
        yield from cc.decode(pkt)


def _joins_ok(chunks: list[_Chunk], parts: list[_Decoded]) -> str | None:
    for chunk, part in zip(chunks, parts, strict=True):
        if part.error:
            return part.error
        if chunk.start_pts is None:
            continue
        if not part.rows:
            return f"chunk at pts {chunk.start_pts} decoded no frames"
        if part.rows[0][1] != chunk.start_pts:
            return f"chunk at pts {chunk.start_pts} began at pts {part.rows[0][1]}"
    pts = [r[1] for part in parts for r in part.rows]
    if any(b <= a for a, b in pairwise(pts)):
        return "chunks overlap or are out of order"
    return None


def read_tier1(
    path: str | Path,
    *,
    packets: VideoPackets | None = None,
    workers: int = 4,
    max_seconds: float | None = None,
    qp: bool = True,
    skip_deblock: bool = True,
) -> MotionStats:
    """Decode ``path`` and return per-frame motion-vector and QP statistics.

    ``packets`` (from Tier 0) places the chunk boundaries; it is read here when not given.
    ``skip_deblock=False`` exists to verify the claim in the module docstring.
    """
    p = Path(path)
    t0 = time.perf_counter()
    with open_media(path) as container:
        sizes = [s.codec_context.width * s.codec_context.height for s in container.streams.video]
    workers = decoders(max(sizes, default=0), workers)
    if packets is None:
        packets = read_tier0(p, audio=False, max_seconds=max_seconds).video
    options = {"flags2": "+export_mvs", **DECODE}
    if qp:
        options["export_side_data"] = "venc_params"
    if skip_deblock:
        options["skip_loop_filter"] = "all"

    chunks = plan_chunks(packets, workers)
    if max_seconds is not None and len(chunks) > 1:
        limit = packets.pts[packets.t <= max_seconds]
        last = int(limit[-1]) if limit.size else 0
        chunks = [c for c in chunks if c.start_pts is None or c.start_pts <= last]

    def run(c: _Chunk) -> _Decoded:
        return _decode(p, c, options, qp, max_seconds)

    fallback = None
    if len(chunks) == 1:
        parts = [run(chunks[0])]
    else:
        with ThreadPoolExecutor(min(workers, len(chunks))) as ex:
            parts = list(ex.map(run, chunks))
        fallback = _joins_ok(chunks, parts)
        if fallback is not None:
            chunks = [_Chunk(None, None)]
            parts = [run(chunks[0])]
    rows = [r for part in parts for r in part.rows]
    if not rows:
        raise errors.unreadable(str(path), parts[0].error or "no frames decoded")
    arr = np.asarray(rows, dtype=np.float64).reshape(-1, 8)
    arr = arr[np.argsort(arr[:, 0], kind="stable")]
    first = parts[0]
    return MotionStats(
        t=arr[:, 0].copy(),
        pts=arr[:, 1].astype(np.int64),
        ftype=arr[:, 2].astype(np.int8),
        mv_mean=arr[:, 3].copy(),
        mv_p95=arr[:, 4].copy(),
        mv_zero=arr[:, 5].copy(),
        mv_spread=arr[:, 6].copy(),
        qp=arr[:, 7].copy(),
        width=first.width,
        height=first.height,
        codec=first.codec,
        workers=workers,
        chunks=len(chunks),
        elapsed_s=time.perf_counter() - t0,
        error=next((part.error for part in parts if part.error), None),
        fallback=fallback,
    )


@dataclass(frozen=True)
class AlignedMotion:
    """Tier 1 statistics on Tier 0's frame grid: one value per packet, NaN where unmatched."""

    mv_mean: F64
    mv_p95: F64
    mv_zero: F64
    mv_spread: F64
    qp: F64
    matched: int


def align(packets: VideoPackets, motion: MotionStats) -> AlignedMotion:
    """Match decoded frames to demuxed packets by timestamp (exact pts), falling back to
    presentation order when timestamps are missing and the counts agree."""
    n = packets.n
    idx = np.full(n, -1, dtype=np.int64)
    if motion.n:
        order = np.argsort(motion.pts, kind="stable")
        sorted_pts = motion.pts[order]
        pos = np.clip(np.searchsorted(sorted_pts, packets.pts), 0, motion.n - 1)
        hit = (sorted_pts[pos] == packets.pts) & (packets.pts >= 0)
        idx[hit] = order[pos[hit]]
        if (idx >= 0).sum() < n // 2 and motion.n == n:
            idx = np.arange(n)

    def take(values: F64) -> F64:
        out = np.full(n, np.nan)
        ok = idx >= 0
        out[ok] = values[idx[ok]]
        return out

    return AlignedMotion(
        take(motion.mv_mean),
        take(motion.mv_p95),
        take(motion.mv_zero),
        take(motion.mv_spread),
        take(motion.qp),
        int((idx >= 0).sum()),
    )
