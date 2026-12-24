"""Shares: split a frame budget between even coverage and whatever stands out.

An alternative to the segment allocator (:mod:`motus.allocator`), kept for comparison. Every
signal is turned into a density over time with mean 1, and the densities are mixed with fixed
shares; frames then go at equal steps of the mixture's cumulative mass, one per step:

    density(t) = coverage * 1 + novelty * n(t) + rare * r(t) + query * q(t) + place * p(t)

- coverage: even in time, whatever the other shares leave over.
- novelty: ``softplus`` of the bitstream novelty curve, so stretches where the picture keeps
  changing get more frames than still ones.
- rare: how unusual the picture is for this video (:mod:`motus.looks`), so that a face the
  video keeps returning to does not take a frame every time.
- query: how well the speech around each moment matches the question (BM25).
- place: where in the video the question points ("at the end", "at 12:30"; :func:`places`).

A signal that has nothing to say (no transcript, no match, no such words) gives its share back to
coverage. With every other share at zero this is uniform sampling, and in general no stretch of
the video is sampled more than ``1 / coverage`` times more sparsely than uniform sampling would:
the density never falls below the coverage share.

Within its step each frame may settle: of the frames in the middle half, the calmest is shown
(lowest novelty over +-``settle_s``), which avoids dissolves and motion blur. A keyframe there is
preferred when its surroundings are calm (at most ``key_margin`` above the video's median): it
decodes on its own, while any other frame first needs everything since the keyframe before it.

Asking for more is cheap: given the frames already ``seen``, the new ones go into the widest gaps
between them, so eight frames and then eight more cover the video nearly as evenly as sixteen
chosen at once, and only the new ones are paid for.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from motus.allocator import (
    Allocation,
    AllocatorConfig,
    Frame,
    Segment,
    moving_mean,
    softplus,
    spatial_tiers,
)

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
BOOL = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Shares:
    novelty: float = 0.3
    rare: float = 0.0
    query: float = 0.4
    place: float = 0.4
    min_coverage: float = 0.2  # the other shares are scaled down together to leave this much
    settle_s: float = 0.5  # 0: take the frame in the middle of each step instead
    key_margin: float | None = 0.5  # in novelty units (robust z); None: no keyframe preference
    # A look that fills a share c of the video gets frames at a rate of c ** -rare_power: at 0.5 a
    # look seen four times as long gets twice the frames, at 1 the same number.
    rare_power: float = 0.5

    def __post_init__(self) -> None:
        given = (self.novelty, self.rare, self.query, self.place)
        if min(given) < 0 or not 0 < self.min_coverage <= 1:
            raise ValueError("shares cannot be negative, and coverage must keep some")


def _mean_one(x: F64, dt: F64) -> F64 | None:
    """``x`` scaled to a time average of 1, or None when it is zero (or empty) throughout."""
    total = float((x * dt).sum())
    return x * (float(dt.sum()) / total) if total > 0 else None


def mix(
    t: F64,
    novelty: F64,
    shares: Shares,
    relevance: F64 | None = None,
    place: F64 | None = None,
    common: F64 | None = None,
) -> tuple[F64, dict[str, float]]:
    """The density at every frame, and the share each signal really got."""
    dt = np.diff(t, append=t[-1] + (np.median(np.diff(t)) if t.size > 1 else 1.0))
    signals = {
        "novelty": (shares.novelty, softplus(novelty)),
        "rare": (shares.rare, None if common is None else common**-shares.rare_power),
        "query": (shares.query, relevance),
        "place": (shares.place, place),
    }
    active: dict[str, tuple[float, F64]] = {}
    for name, (share, x) in signals.items():
        if share > 0 and x is not None and (d := _mean_one(x, dt)) is not None:
            active[name] = (share, d)
    asked = sum(s for s, _ in active.values())
    scale = min(1.0, (1.0 - shares.min_coverage) / asked) if asked > 0 else 1.0
    got = {name: s * scale for name, (s, _) in active.items()}
    got["coverage"] = 1.0 - sum(got.values())
    density = np.full(t.size, got["coverage"])
    for name, (_, d) in active.items():
        density = density + got[name] * d
    return density, got


def steps(t: F64, density: F64, n: int) -> I64:
    """Which of ``n`` equal steps of cumulative mass each frame falls in."""
    dt = np.diff(t, append=t[-1] + (np.median(np.diff(t)) if t.size > 1 else 1.0))
    mass = density * dt
    middle = np.cumsum(mass) - mass / 2
    out: I64 = np.minimum((middle / mass.sum() * n).astype(np.int64), n - 1)
    return out


def calmness(t: F64, novelty: F64, key: BOOL | None, half_s: float) -> F64:
    """Mean novelty within ``half_s`` of each frame: the lower, the calmer. Keyframes are left
    out of the mean: they are large because they are self-contained, whatever happens around
    them."""
    if key is None or not key.any() or key.all():
        return moving_mean(t, novelty, half_s)
    share = moving_mean(t, (~key).astype(np.float64), half_s)
    mean = moving_mean(t, np.where(key, 0.0, novelty), half_s)
    out: F64 = np.where(share > 0, mean / np.maximum(share, 1e-12), novelty)
    return out


def positions(n: int, seen: F64) -> list[tuple[float, float]]:
    """``n`` new places in [0, 1] that together with the places ``seen`` leave the gaps as even
    as they can be, and the spacing around each. With nothing seen: the middles of ``n`` steps.

    A gap between two frames that takes m new ones is cut into m + 1 spacings. A gap at an end
    of the video is cut into m + 1/2: uniform sampling leaves half a spacing there too.
    """
    cuts = np.concatenate([[0.0], np.sort(seen), [1.0]])
    width = np.diff(cuts)
    extra = np.ones(width.size)
    extra[0] -= 0.5
    extra[-1] -= 0.5
    new = np.zeros(width.size, dtype=np.int64)
    for _ in range(n):
        parts = new + extra
        spacing = np.where(parts > 0, width / np.maximum(parts, 1e-12), np.inf)
        new[int(np.argmax(spacing))] += 1
    out: list[tuple[float, float]] = []
    for k in np.nonzero(new)[0]:
        gap = float(width[k] / (new[k] + extra[k]))
        first = float(cuts[k]) + (gap / 2 if k == 0 else gap)
        out += [(first + i * gap, gap) for i in range(int(new[k]))]
    return out


def place_frames(
    t: F64,
    novelty: F64,
    density: F64,
    n: int,
    settle_s: float = 0.5,
    key: BOOL | None = None,
    key_margin: float | None = None,
    seen: list[int] | None = None,
) -> list[int]:
    """``n`` frame indices, in time order, at even steps of cumulative mass; fewer only if the
    video has no more. Frames already ``seen`` are not picked again and count as steps taken."""
    free = np.ones(t.size, dtype=np.bool_)
    free[seen or []] = False
    if n >= int(free.sum()):
        return [int(i) for i in np.nonzero(free)[0]]
    mass = density * np.diff(t, append=t[-1] + np.median(np.diff(t)))
    cum = (np.cumsum(mass) - mass / 2) / mass.sum()
    calm = calmness(t, novelty, key, settle_s) if settle_s > 0 else np.zeros(t.size)
    cheap = np.zeros(t.size, dtype=np.bool_)
    if key is not None and key_margin is not None:
        cheap = key & (calm <= np.median(calm) + key_margin)
    picked: list[int] = []
    for place, gap in positions(n, cum[~free] if seen else np.zeros(0)):
        off = np.abs(cum - place) / gap  # 0 at the middle of the step, 0.5 at its ends
        idx = np.nonzero(free & (off <= 0.25))[0]
        if settle_s > 0 and idx.size:
            if cheap[idx].any():
                idx = idx[cheap[idx]]
            best = int(idx[np.argmin(calm[idx] + 1e-6 * off[idx])])
        else:
            best = int(np.argmin(np.where(free, off, np.inf)))
        picked.append(best)
        free[best] = False
    return sorted(picked)


_WHERE = r"(?:video|film|movie|clip|recording|footage|show|episode|match|game|play|story)"
_PART = r"(?:scene|shot|part|section|segment|minute|minutes|second|seconds|frame|frames|moment)s?"
_START = re.compile(
    rf"\b(?:(?:at|in|from|near) the (?:very )?(?:beginning|start|opening)\b(?! of the (?!{_WHERE}))"
    rf"|(?:beginning|start|opening) of the {_WHERE}\b|opening {_PART}\b"
    rf"|first (?:few |\w+ )?{_PART}\b)",
    re.I,
)
_END = re.compile(
    rf"\b(?:(?:at|in|near|towards?) the (?:very )?end\b(?! of the (?!{_WHERE}))"
    rf"|end(?:ing)? of the {_WHERE}\b|(?:last|final|closing|ending) (?:few |\w+ )?{_PART}\b"
    rf"|{_WHERE}(?:'s)? (?:end|ending)\b)",
    re.I,
)
_MIDDLE = re.compile(
    rf"\b(?:in|at|near) the middle\b(?! of the (?!{_WHERE}))|\bmiddle of the {_WHERE}\b", re.I
)
_CLOCK = re.compile(r"\b(?:(\d{1,2}):)?([0-5]?\d):([0-5]\d)\b(?!\s*(?:am|pm|a\.m|p\.m))", re.I)
_SPOKEN = re.compile(
    r"\b(?:at|after|around) (?:the )?(\d{1,6})(?:st|nd|rd|th)? (second|minute)s?\b", re.I
)


def places(question: str, duration: float) -> list[tuple[float, float]]:
    """The time ranges a question names, in seconds.

    Reads "at the beginning", "in the final scene", "the end of the video" (each a tenth of the
    video), "in the middle" (its middle third) and times such as "12:30" or "at the 45th second"
    that lie inside the video. "The end of the street" names no time and is skipped.
    """
    tenth = 0.1 * duration
    out: list[tuple[float, float]] = []
    if _START.search(question):
        out.append((0.0, tenth))
    if _MIDDLE.search(question):
        out.append((duration / 3, 2 * duration / 3))
    if _END.search(question):
        out.append((duration - tenth, duration))
    at = [
        int(h or 0) * 3600 + int(m) * 60 + int(s)
        for h, m, s in (x.groups() for x in _CLOCK.finditer(question))
    ]
    at += [
        int(x.group(1)) * (60 if x.group(2).lower() == "minute" else 1)
        for x in _SPOKEN.finditer(question)
    ]
    around = max(3.0, 0.01 * duration)
    out += [(max(0.0, s - around), s + around) for s in at if s <= duration]
    return out


def place_density(t: F64, question: str, duration: float) -> F64 | None:
    """1 where the question points, 0 elsewhere; None when it names no time."""
    spans = places(question, duration)
    if not spans:
        return None
    out = np.zeros(t.size)
    for a, b in spans:
        out[(t >= a) & (t <= b)] = 1.0
    return out if out.any() else None


def allocate_shares(
    t: F64,
    novelty: F64,
    budget: int,
    *,
    keyframe: BOOL | None = None,
    eligible: BOOL | None = None,
    relevance: F64 | None = None,
    common: F64 | None = None,
    question: str | None = None,
    duration: float | None = None,
    source_long_side: int | None = None,
    spatial: F64 | None = None,
    config: AllocatorConfig = AllocatorConfig(),
    shares: Shares = Shares(),
    seen: Sequence[float] = (),
) -> Allocation:
    """Choose ``budget`` frames by shares; the counterpart of :func:`motus.allocator.allocate`.
    ``seen`` are the times of frames shown before: the new ones fill the gaps they left.

    All frames get the middle tier, or tiers by detail when ``config.tier_by == "spatial"``. The
    allocation's segments are the steps, so the manifest shows where the budget went."""
    if budget < 1 or t.size == 0:
        return Allocation([], [], budget, config)
    idx = np.arange(t.size) if eligible is None else np.nonzero(eligible)[0]
    if idx.size == 0:
        return Allocation([], [], budget, config)
    tt, nv = t[idx], np.nan_to_num(novelty[idx], nan=0.0)
    end = float(tt[-1]) if duration is None else duration
    density, _ = mix(
        tt,
        nv,
        shares,
        relevance=None if relevance is None else relevance[idx],
        place=None if question is None else place_density(tt, question, end),
        common=None if common is None else common[idx],
    )
    key = None if keyframe is None else keyframe[idx]
    shown = [int(k) for k in np.unique(np.searchsorted(tt, np.asarray(seen) + 1e-3, "right") - 1)]
    shown = [k for k in shown if k >= 0]
    picked = place_frames(tt, nv, density, budget, shares.settle_s, key, shares.key_margin, shown)
    middle = config.tiers[1] if not source_long_side else min(config.tiers[1], source_long_side)
    tiers = [middle] * len(picked)
    if config.tier_by == "spatial" and spatial is not None:
        sp = spatial[idx][picked].astype(np.float64)
        if np.isfinite(sp).any():
            sp = np.where(np.isfinite(sp), sp, np.nanmedian(sp))
            tiers = spatial_tiers(sp, config, source_long_side)
    step = steps(tt, density, budget) if budget < tt.size else np.arange(tt.size)
    dt = np.diff(tt, append=tt[-1] + (np.median(np.diff(tt)) if tt.size > 1 else 1.0))
    segments = []
    for k in np.unique(step):
        inside = np.nonzero(step == k)[0]
        held = sum(int(step[p] == k) for p in picked)
        mass = float((density * dt)[inside].sum())
        segments.append(Segment(float(tt[inside[0]]), float(tt[inside[-1]]), mass, held))
    where = {int(k): i for i, k in enumerate(np.unique(step))}
    frames = [
        Frame(float(tt[p]), int(idx[p]), tier, float(nv[p]), where[int(step[p])])
        for p, tier in zip(picked, tiers, strict=True)
    ]
    return Allocation(frames, segments, budget, config)


def count_for(cap: int, small: int, detail: float) -> int:
    """How many frames at the smallest tier a token budget buys when the share ``detail`` of it
    is kept back to show the most detailed ones larger."""
    return max(1, math.floor(cap * (1.0 - detail) / small))
