"""Allocator: which frames to show a model, and at what resolution, by codec statistics alone.

MOTUS's first design. The server uses :mod:`motus.scout`, which also looks at thumbnails; this one
stays as ``--picker segments`` and as a baseline of the benchmark.

Input is a per-frame novelty curve on the video's own frame grid plus candidate boundaries;
output is a time-ordered list of frames with a resolution tier each, and a manifest that says
how the budget was spent.

1. Segment. Boundaries are keyframes, novelty peaks above ``peak_z`` and any extra boundaries
   (audio change points, when given). Boundaries closer than ``merge_s`` merge; segments longer
   than ``max_segment_s`` are split evenly so a long static stretch cannot starve the budget.
2. Fit the budget. If there are more segments than frames, the lowest-mass segment merges into
   its lower-mass neighbour, repeatedly, until there is one segment per frame or fewer. With
   dense boundaries (a keyframe every few seconds) this step, not step 3, decides where frames go:
   every surviving segment then gets exactly one.
3. Water-fill. Segment mass is the time integral of ``softplus(novelty)`` (novelty is a z-score
   and can be negative), plus ``boundary_bonus_s`` seconds of the curve's median density for each
   extra boundary inside the segment. Each segment gets at least one frame, the rest in proportion
   to ``mass ** alpha`` (``alpha=1`` proportional, ``0`` uniform), rounded by largest remainder so
   the counts sum exactly to the budget, and capped by what fits in the segment at
   ``min_spacing_s``.
4. Pick frames. ``within="peaks"``: highest-novelty frames at least ``min_spacing_s``
   apart, with the frame at each extra boundary raised by ``boundary_pick_z`` so that where the
   picture is flat, the moment the sound or topic changed is the one shown.
   ``within="stratified"``: the segment cut into equal parts, the peak of each part; it trades
   some peak focus for coverage.
   ``within="settled"``: equal parts too, but in the middle half of each part the
   calmest frame (lowest novelty averaged over +-``settle_s``). Novelty still decides how many
   frames a segment gets; the frames themselves avoid the change in progress (a slide sliding
   in, a dissolve, motion blur), which peak picking lands on.
5. Tier. ``tier_by="novelty"``: within the chosen set, the top ``top_q`` by novelty
   get the largest tier, the bottom ``bottom_q`` the smallest, the rest the middle one.
   ``tier_by="spatial"``: pixels follow detail, not motion. ``spatial`` is the
   intra-coding cost of each frame's shot; every frame starts at the middle tier, frames below
   ``spatial_low`` times the median of the chosen set drop to the smallest, and the pixels that
   frees go to frames above ``spatial_high`` times the median, most detailed first, one step to
   the largest tier while the total stays within every frame at the middle tier. So the chosen
   set never costs more pixels than the same frames sent at the middle tier. Tiers are never
   above the source resolution.

``segment_weight`` multiplies segment mass before water-filling: query-aware reweighting from
the transcript plugs in there.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
BOOL = npt.NDArray[np.bool_]

MOST_PIECES = 100_000  # of one segment; at a minute each, those of 69 days


@dataclass(frozen=True)
class AllocatorConfig:
    alpha: float = 0.7
    merge_s: float = 1.5
    max_segment_s: float = 60.0
    min_spacing_s: float = 0.25
    peak_z: float = 2.0  # novelty peaks above this become segment boundaries
    boundary_bonus_s: float = 2.0  # mass per extra boundary, in seconds of median density
    boundary_pick_z: float = 1.0  # preference for the frame at an extra boundary when picking
    within: Literal["peaks", "stratified", "settled"] = "peaks"
    settle_s: float = 0.5  # half-width of the novelty average "settled" picking minimises
    tiers: tuple[int, int, int] = (224, 448, 896)  # longer side in pixels
    tier_by: Literal["novelty", "spatial"] = "novelty"
    spatial_low: float = 0.6  # x median of the chosen frames: below, the smallest tier
    spatial_high: float = 1.5  # above, the largest tier, as far as the freed pixels go
    bottom_q: float = 0.3
    top_q: float = 0.1


@dataclass(frozen=True)
class Frame:
    t: float  # presentation time in seconds, on the video's frame grid
    index: int  # frame index into the novelty curve
    tier: int  # longer side in pixels
    novelty: float
    segment: int


@dataclass(frozen=True)
class Segment:
    t0: float
    t1: float
    mass: float
    frames: int


@dataclass(frozen=True)
class Allocation:
    frames: list[Frame]
    segments: list[Segment]
    budget: int
    config: AllocatorConfig = field(default_factory=AllocatorConfig)

    def tier_counts(self) -> dict[int, int]:
        out = dict.fromkeys(self.config.tiers, 0)
        for f in self.frames:
            out[f.tier] = out.get(f.tier, 0) + 1
        return out

    def manifest(self) -> dict[str, object]:
        return {
            "budget": self.budget,
            "allocated": len(self.frames),
            "config": asdict(self.config),
            "tiers": self.tier_counts(),
            "segments": [asdict(s) for s in self.segments],
            "frames": [asdict(f) for f in self.frames],
        }


def softplus(x: F64) -> F64:
    return np.logaddexp(0.0, x)


def _peaks(novelty: F64, threshold: float) -> npt.NDArray[np.int64]:
    """Indices of local maxima above ``threshold``."""
    if novelty.size < 3:
        return np.zeros(0, dtype=np.int64)
    mid = novelty[1:-1]
    is_peak = (mid > threshold) & (mid >= novelty[:-2]) & (mid > novelty[2:])
    return np.nonzero(is_peak)[0] + 1


def segment_bounds(
    t: F64,
    novelty: F64,
    keyframe: BOOL,
    extra_s: F64 | None,
    config: AllocatorConfig,
) -> npt.NDArray[np.int64]:
    """Frame indices where segments start (the first is always 0)."""
    n = t.size
    cand = np.concatenate(
        [
            np.nonzero(keyframe)[0],
            _peaks(novelty, config.peak_z),
            np.searchsorted(t, extra_s) if extra_s is not None and extra_s.size else [],
        ]
    ).astype(np.int64)
    cand = np.unique(cand[(cand > 0) & (cand < n)])
    cand = cand[t[cand] <= t[-1] - config.merge_s]  # no sliver of a segment at the very end
    starts = [0]
    for i in cand:  # merge boundaries closer than merge_s, keeping the earlier one
        if t[i] - t[starts[-1]] >= config.merge_s:
            starts.append(int(i))
    # force-split segments longer than max_segment_s into equal pieces, of which more than
    # there are frames would do nothing: the times are only what the file says
    out = [np.asarray(starts)]
    for a, b in itertools.pairwise([*starts, n]):
        span = t[b - 1] - t[a]
        if span > config.max_segment_s:
            pieces = min(math.ceil(span / config.max_segment_s), MOST_PIECES)
            at = t[a] + span * np.arange(1, pieces) / pieces
            out.append(np.unique(np.searchsorted(t, at)))
    return np.unique(np.concatenate(out))


def _merge_to(starts: list[int], mass: list[float], k: int) -> tuple[list[int], list[float]]:
    """Until at most ``k`` segments remain, merge the lowest-mass segment into its lower-mass
    neighbour (ties to the earlier one), so dull stretches are absorbed first."""
    n = len(starts)
    if n <= k:
        return starts, mass
    alive = [True] * n
    nxt = [*range(1, n), -1]
    prv = [-1, *range(n - 1)]
    m = list(mass)
    version = [0] * n
    heap = [(m[i], i, 0) for i in range(n)]
    heapq.heapify(heap)
    count = n
    while count > k and heap:
        _, i, v = heapq.heappop(heap)
        if not alive[i] or version[i] != v:
            continue
        p, q = prv[i], nxt[i]
        j = p if q < 0 or (p >= 0 and m[p] <= m[q]) else q
        a, b = (j, i) if j < i else (i, j)  # the earlier segment survives
        m[a] += m[b]
        alive[b] = False
        nxt[a] = nxt[b]
        if nxt[b] >= 0:
            prv[nxt[b]] = a
        version[a] += 1
        version[b] += 1
        heapq.heappush(heap, (m[a], a, version[a]))
        count -= 1
    keep = [i for i in range(n) if alive[i]]
    return [starts[i] for i in keep], [m[i] for i in keep]


def water_fill(weight: F64, budget: int, capacity: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Integer frame counts in proportion to ``weight``, summing to ``min(budget, capacity.sum())``.

    Largest remainder: each segment gets the floor of its proportional share, at least one and at
    most its capacity; then the counts are corrected one frame at a time, taking from the most
    over-served segment or giving to the most under-served one, until they sum to the budget.
    """
    n = weight.size
    budget = int(min(budget, int(capacity.sum())))
    if n > budget:
        raise ValueError("more segments than budget: merge first")
    total = float(weight.sum())
    want = weight / total * budget if total > 0 else np.full(n, budget / n)
    counts = np.clip(np.floor(want).astype(np.int64), 1, capacity)
    gap = want - counts  # positive: under-served
    while (diff := int(counts.sum()) - budget) != 0:
        if diff > 0:
            cand = np.where(counts > 1, gap, np.inf)
            i = int(np.argmin(cand))  # most over-served first; ties to the earlier segment
            counts[i] -= 1
        else:
            cand = np.where(counts < capacity, gap, -np.inf)
            i = int(np.argmax(cand))
            counts[i] += 1
        gap[i] = want[i] - counts[i]
    return counts


def moving_mean(t: F64, x: F64, half_s: float) -> F64:
    """Mean of ``x`` over frames within ``half_s`` seconds of each frame (``t`` ascending)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    lo = np.searchsorted(t, t - half_s, side="left")
    hi = np.searchsorted(t, t + half_s, side="right")
    out: F64 = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    return out


def _settled(t: F64, nov: F64, k: int, half_s: float) -> list[int]:
    calm = moving_mean(t, nov, half_s)
    edges = np.linspace(t[0], t[-1] + 1e-9, k + 1)
    out: list[int] = []
    for a, b in itertools.pairwise(edges):
        span = b - a
        idx = np.nonzero((t >= a + 0.25 * span) & (t < b - 0.25 * span))[0]
        if idx.size == 0:
            idx = np.nonzero((t >= a) & (t < b))[0]
        if idx.size:
            # ties (a still shot) go to the frame nearest the middle of the part
            off = np.abs(t[idx] - (a + b) / 2) / max(span, 1e-9)
            out.append(int(idx[np.argmin(calm[idx] + 1e-6 * off)]))
    return out


def _pick(
    t: F64, nov: F64, k: int, spacing: float, within: str, settle_s: float = 0.5
) -> list[int]:
    """``k`` frame indices (into this segment's arrays), at least ``spacing`` seconds apart."""
    if k <= 0 or t.size == 0:
        return []
    if within == "settled":
        return _settled(t, nov, k, settle_s)
    if within == "stratified":
        edges = np.linspace(t[0], t[-1] + 1e-9, k + 1)
        out: list[int] = []
        for a, b in itertools.pairwise(edges):
            idx = np.nonzero((t >= a) & (t < b))[0]
            if idx.size:
                out.append(int(idx[np.argmax(nov[idx])]))
        return out
    chosen: list[int] = []
    for i in np.argsort(-nov, kind="stable"):
        if all(abs(t[i] - t[j]) >= spacing for j in chosen):
            chosen.append(int(i))
            if len(chosen) == k:
                break
    return chosen


def _tiers(rank: F64, config: AllocatorConfig, source_long_side: int | None) -> list[int]:
    n = rank.size
    small, mid, large = config.tiers
    if source_long_side:
        small, mid, large = (min(x, source_long_side) for x in (small, mid, large))
    out = [mid] * n
    order = np.argsort(rank, kind="stable")  # ascending
    n_bottom = int(config.bottom_q * n + 0.5)  # round half up, not Python's half-to-even
    n_top = min(n - n_bottom, int(config.top_q * n + 0.5))
    for i in order[:n_bottom]:
        out[int(i)] = small
    for i in order[n - n_top :] if n_top else []:
        out[int(i)] = large
    return out


def spatial_tiers(sp: F64, config: AllocatorConfig, source_long_side: int | None) -> list[int]:
    """Tiers for frames of detail ``sp``: see ``tier_by="spatial"`` above."""
    small, mid, large = config.tiers
    if source_long_side:
        small, mid, large = (min(x, source_long_side) for x in (small, mid, large))
    n = sp.size
    med = float(np.median(sp))
    ratio = sp / med if med > 0 else np.ones(n)
    out = [mid] * n
    spare = 0  # pixels (long side squared; the aspect ratio is the video's) below all-mid
    for i in np.argsort(ratio, kind="stable"):
        if ratio[i] >= config.spatial_low:
            break
        out[int(i)] = small
        spare += mid * mid - small * small
    for i in np.argsort(-ratio, kind="stable"):
        if ratio[i] <= config.spatial_high:
            break
        extra = large * large - mid * mid
        if extra <= spare:
            out[int(i)] = large
            spare -= extra
    return out


def allocate(
    t: F64,
    novelty: F64,
    budget: int,
    *,
    keyframe: BOOL | None = None,
    eligible: BOOL | None = None,
    extra_boundaries_s: F64 | None = None,
    segment_weight: F64 | None = None,
    source_long_side: int | None = None,
    spatial: F64 | None = None,
    config: AllocatorConfig = AllocatorConfig(),
) -> Allocation:
    """Choose up to ``budget`` frames from a novelty curve.

    ``t`` must be ascending. ``eligible`` masks the frames that can be shown (hidden reference
    frames cannot). ``segment_weight`` is a per-frame multiplier on novelty mass, applied before
    segments merge and frames are shared out; query-aware reweighting (relevance of the
    transcript around each frame to the question) plugs in here. ``spatial`` (per frame, any
    scale) ranks frames for tiers when ``config.tier_by == "spatial"``."""
    if t.size != novelty.size:
        raise ValueError("t and novelty must have the same length")
    if budget < 1 or t.size == 0:
        return Allocation([], [], budget, config)
    ok = np.ones(t.size, dtype=bool) if eligible is None else eligible.astype(bool)
    idx = np.nonzero(ok)[0]
    tt, nv = t[idx], np.nan_to_num(novelty[idx], nan=0.0)
    key = np.zeros(idx.size, dtype=bool) if keyframe is None else keyframe[idx]
    starts = segment_bounds(tt, nv, key, extra_boundaries_s, config).tolist()

    dt = np.diff(tt, append=tt[-1] + (np.median(np.diff(tt)) if tt.size > 1 else 1.0))
    density = softplus(nv) * dt
    score = nv.copy()  # what picking ranks by
    extra = np.asarray([] if extra_boundaries_s is None else extra_boundaries_s, dtype=np.float64)
    inside = extra[(extra >= tt[0]) & (extra <= tt[-1])]
    if inside.size:
        at = np.clip(np.searchsorted(tt, inside), 0, tt.size - 1)
        rate = float(np.median(softplus(nv)))  # mass per second at a typical frame
        np.add.at(density, at, config.boundary_bonus_s * rate)
        score[np.unique(at)] += config.boundary_pick_z
    if segment_weight is not None:
        density = density * np.nan_to_num(segment_weight[idx], nan=1.0)
    edges = [*starts, tt.size]
    mass = [float(density[a:b].sum()) for a, b in itertools.pairwise(edges)]
    starts, mass = _merge_to(starts, mass, budget)
    edges = [*starts, tt.size]

    capacity = np.asarray(
        [
            max(1, int((tt[b - 1] - tt[a]) // config.min_spacing_s) + 1)
            for a, b in itertools.pairwise(edges)
        ],
        dtype=np.int64,
    )
    counts = water_fill(np.asarray(mass) ** config.alpha, budget, capacity)

    rank = nv if config.within == "settled" else score  # settling looks for calm, not bonuses
    picked: list[tuple[int, int]] = []  # (index into tt, segment)
    for s, (a, b) in enumerate(itertools.pairwise(edges)):
        k = int(counts[s])
        for i in _pick(tt[a:b], rank[a:b], k, config.min_spacing_s, config.within, config.settle_s):
            picked.append((a + i, s))
    picked.sort()
    sel = np.asarray([p for p, _ in picked], dtype=np.int64)
    tiers = _tiers(nv[sel], config, source_long_side) if sel.size else []
    if config.tier_by == "spatial" and spatial is not None and sel.size:
        sp = spatial[idx][sel].astype(np.float64)
        if np.isfinite(sp).any():
            sp = np.where(np.isfinite(sp), sp, np.nanmedian(sp))
            tiers = spatial_tiers(sp, config, source_long_side)
    frames = [
        Frame(float(tt[p]), int(idx[p]), tier, float(nv[p]), s)
        for (p, s), tier in zip(picked, tiers, strict=True)
    ]
    segments = [
        Segment(float(tt[a]), float(tt[b - 1]), m, int(c))
        for (a, b), m, c in zip(itertools.pairwise(edges), mass, counts, strict=True)
    ]
    return Allocation(frames, segments, budget, config)


def uniform(t: F64, budget: int, eligible: BOOL | None = None) -> npt.NDArray[np.int64]:
    """Baseline: indices of ``budget`` frames at evenly spaced times (segment midpoints)."""
    ok = np.ones(t.size, dtype=bool) if eligible is None else eligible.astype(bool)
    idx = np.nonzero(ok)[0]
    if budget < 1 or idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    lo, hi = t[idx[0]], t[idx[-1]]
    targets = lo + (np.arange(budget) + 0.5) * (hi - lo) / budget
    pos = np.clip(np.searchsorted(t[idx], targets), 0, idx.size - 1)
    prev = np.clip(pos - 1, 0, idx.size - 1)
    nearer = np.where(np.abs(t[idx][prev] - targets) <= np.abs(t[idx][pos] - targets), prev, pos)
    return np.unique(idx[nearer])
