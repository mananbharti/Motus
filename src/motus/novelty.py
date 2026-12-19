"""Per-frame novelty from bitstream signals (master doc, section 5.3).

    novelty(t) = w1 * norm(mv_mag_mean(t)) + w2 * norm(mv_mag_p95(t))
               + w3 * norm(log(packet_bytes(t))) + w4 * is_keyframe_or_scene_boundary(t)

``norm`` is a per-video robust z-score (median / MAD). When a signal is unavailable (Tier 0
only, or a codec without motion vectors) its term is dropped and the remaining weights are
scaled up so they keep the same total; missing values are never filled with zeros.

Packet bytes can be normalised three ways (``BytesMode``):
- ``raw``: the doc's formula, z-score of log bytes over all frames.
- ``per_type``: log bytes centred on the median of their own picture type (I, P, B, hidden),
  so an I-frame is compared with other I-frames instead of looking novel just for being an
  I-frame. One pooled robust scale is used for all types: a type with only a few frames (often
  the I-frames) would otherwise get an unstable scale of its own.
- ``per_type_detrended``: ``per_type`` after subtracting a slow per-type trend (block medians
  over ``detrend_s`` seconds), which removes bitrate drift from rate control.
``raw`` is the default until the dev split shows otherwise (ablation target).

Motion-vector statistics are always centred per picture type (``motion_signal``): a vector spans
the distance to its reference, so P-frames that follow B-frames report several frames' motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from motus.bitstream import FrameType
from motus.motion import AlignedMotion
from motus.packets import VideoPackets

F64 = npt.NDArray[np.float64]
BytesMode = Literal["raw", "per_type", "per_type_detrended"]
_MAD_TO_SIGMA = 1.4826


def robust_z(x: npt.ArrayLike) -> F64:
    """Median/MAD z-score. NaNs stay NaN. A constant signal maps to zeros."""
    a = np.asarray(x, dtype=np.float64)
    out = np.full_like(a, np.nan)
    ok = ~np.isnan(a)
    if not ok.any():
        return out
    v = a[ok]
    med = np.median(v)
    scale = _MAD_TO_SIGMA * np.median(np.abs(v - med))
    if scale <= 1e-12:  # more than half the values identical: fall back to mean deviation
        scale = float(np.mean(np.abs(v - med)))
    out[ok] = (v - med) / scale if scale > 1e-12 else 0.0
    return out


def _block_trend(t: F64, y: F64, block_s: float) -> F64:
    """Slow trend of ``y`` over time: medians of ``block_s`` blocks, linearly interpolated."""
    if y.size < 3:
        return np.full_like(y, np.median(y) if y.size else 0.0)
    blocks = np.floor((t - t[0]) / block_s).astype(np.int64)
    ids = np.unique(blocks)
    centers = np.array([t[blocks == b].mean() for b in ids])
    medians = np.array([np.median(y[blocks == b]) for b in ids])
    return np.asarray(np.interp(t, centers, medians), dtype=np.float64)


def _picture_groups(packets: VideoPackets) -> npt.NDArray[np.int64]:
    groups = np.array(packets.ftype, dtype=np.int64)
    groups[packets.hidden] = 100  # hidden reference frames form their own group
    return groups


def _centre(y: F64) -> F64:
    ok = np.isfinite(y)
    return y - np.median(y[ok]) if ok.any() else y


def bytes_signal(packets: VideoPackets, mode: BytesMode = "raw", detrend_s: float = 10.0) -> F64:
    """Normalised log packet size per frame, in presentation order."""
    logb = np.log(np.maximum(packets.size, 1).astype(np.float64))
    if mode == "raw":
        return robust_z(logb)
    groups = _picture_groups(packets)
    resid = np.empty_like(logb)
    for g in np.unique(groups):
        m = groups == g
        y = logb[m]
        if mode == "per_type_detrended":
            y = y - _block_trend(packets.t[m], y, detrend_s)
        resid[m] = _centre(y)
    return robust_z(resid)


def motion_signal(values: F64, packets: VideoPackets) -> F64 | None:
    """Robust z of a Tier 1 statistic aligned to ``packets``, centred per picture type with one
    pooled scale. NaN (no vectors, e.g. intra frames) stays NaN; None if no frame has a value."""
    if not np.isfinite(values).any():
        return None
    groups = _picture_groups(packets)
    resid = np.full_like(values, np.nan)
    for g in np.unique(groups):
        m = groups == g
        resid[m] = _centre(values[m])
    return robust_z(resid)


@dataclass(frozen=True)
class NoveltyWeights:
    """Hand-set initial weights. Fit on the dev split only, never on test (master doc 5.3)."""

    mv_mean: float = 1.0
    mv_p95: float = 0.5
    log_bytes: float = 1.0
    boundary: float = 0.5
    # Not in the doc's formula. Localised action (one object moving in a static shot) barely
    # moves the mean or p95 but shows up as spread. Off until the dev split says otherwise.
    mv_spread: float = 0.0

    @property
    def total(self) -> float:
        return self.mv_mean + self.mv_p95 + self.log_bytes + self.boundary + self.mv_spread


def novelty(
    *,
    bytes_z: F64 | None,
    boundary: npt.NDArray[np.bool_] | None,
    mv_mean_z: F64 | None = None,
    mv_p95_z: F64 | None = None,
    mv_spread_z: F64 | None = None,
    weights: NoveltyWeights = NoveltyWeights(),
) -> F64:
    """Combine the available signals. Every given array must have one value per frame."""
    terms: list[tuple[float, F64]] = []
    if mv_mean_z is not None:
        terms.append((weights.mv_mean, mv_mean_z))
    if mv_p95_z is not None:
        terms.append((weights.mv_p95, mv_p95_z))
    if mv_spread_z is not None and weights.mv_spread > 0:
        terms.append((weights.mv_spread, mv_spread_z))
    if bytes_z is not None:
        terms.append((weights.log_bytes, bytes_z))
    if boundary is not None:
        terms.append((weights.boundary, boundary.astype(np.float64)))
    if not terms:
        raise ValueError("novelty needs at least one signal")
    n = terms[0][1].size
    if any(arr.size != n for _, arr in terms):
        raise ValueError("all signals must have one value per frame")
    total = weights.total
    present = sum(w for w, _ in terms)
    scale = total / present if present > 0 else 1.0
    out = np.zeros(n, dtype=np.float64)
    for w, arr in terms:
        out += (w * scale) * np.nan_to_num(arr, nan=0.0)
    return out


def tier0_novelty(
    packets: VideoPackets, mode: BytesMode = "raw", weights: NoveltyWeights = NoveltyWeights()
) -> F64:
    """Novelty from packet statistics alone: bytes plus the keyframe indicator."""
    boundary = packets.key | (packets.ftype == FrameType.I)
    return novelty(bytes_z=bytes_signal(packets, mode), boundary=boundary, weights=weights)


def tier1_novelty(
    packets: VideoPackets,
    motion: AlignedMotion,
    mode: BytesMode = "raw",
    weights: NoveltyWeights = NoveltyWeights(),
) -> F64:
    """The doc's full formula: motion-vector terms when the decoder exported vectors, packet
    bytes and the keyframe indicator always. Falls back to Tier 0 weighting when no vectors."""
    boundary = packets.key | (packets.ftype == FrameType.I)
    return novelty(
        bytes_z=bytes_signal(packets, mode),
        boundary=boundary,
        mv_mean_z=motion_signal(motion.mv_mean, packets),
        mv_p95_z=motion_signal(motion.mv_p95, packets),
        mv_spread_z=motion_signal(motion.mv_spread, packets) if weights.mv_spread > 0 else None,
        weights=weights,
    )


def spatial_detail(packets: VideoPackets, qp: F64 | None = None) -> F64:
    """Per frame, the intra-coding cost of its shot: the size of the latest I-frame at or before
    it (the first one for frames before any), times ``2 ** (QP / 6)`` when every I-frame has a
    decoder-reported QP (H.264-style quantisers halve the bits about every 6 steps).

    An encoder spends intra bits on edges, texture and text, so this ranks how much a frame
    gains from pixels; motion does not enter it. Film grain and noise also cost bits, so grainy
    footage reads as detailed. NaN everywhere when the stream has no I-frames.
    """
    intra = np.nonzero(packets.key | (packets.ftype == FrameType.I))[0]
    if intra.size == 0:
        return np.full(packets.n, np.nan)
    cost = packets.size[intra].astype(np.float64)
    if qp is not None and np.isfinite(qp[intra]).all():
        cost = cost * np.exp2(qp[intra] / 6.0)
    pos = np.searchsorted(packets.t[intra], packets.t, side="right") - 1
    out: F64 = cost[np.clip(pos, 0, intra.size - 1)]
    return out
