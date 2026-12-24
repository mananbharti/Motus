"""Shortlist, look, spread: choosing frames so that brief things are caught as well.

Packet sizes tell for next to nothing when much of the picture changed, but not into what.
Decoding the whole video tells, and is what makes frame pickers slow. This goes between:

1. Shortlist: the keyframes (each decodes alone), the largest bursts of data whose outcome no
   keyframe shows, and moments the caller adds, such as change points in the sound.
2. Look: a thumbnail of each shortlisted moment, and of nothing else.
3. Spread: take one moment after another, always the one farthest from all those taken, where
   distance counts time as well as how much of the picture differs, and is stretched for
   moments that came with much data or that the question points at.

With one unchanging picture this comes close to even sampling: for up to 64 frames no gap is longer
than 1.8 even steps. A notice that is up for two seconds is taken early, because nothing else
looks like it. Looks are measured against what usually changes from one to the next: in a film
every shot is new, so none is unusual, and time decides again. In any case no long stretch goes
without a frame.

The first design, :mod:`motus.allocator`, goes by packet statistics alone.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import numpy.typing as npt

from motus.allocator import Allocation, AllocatorConfig, Frame, Segment, spatial_tiers
from motus.shares import place_density, positions

F64 = npt.NDArray[np.float64]
BOOL = npt.NDArray[np.bool_]
U8 = npt.NDArray[np.uint8]
I64 = npt.NDArray[np.int64]
Look = Callable[[I64], U8]  # frame indices, ascending -> thumbnails, (n, height, width, 3)

SIDE = 64  # longer side of a thumbnail
BLOCK = 4  # thumbnail pixels to a side of the blocks that are compared
CLEAR = 24.0  # difference (0-255, any colour channel) at which a block has fully changed
BLANK = 2.0  # spread of a thumbnail's pixels below which it shows nothing
BIG = 100.0  # size of a burst that counts in full, in robust units; films stay below about 15
MOST = 2000  # moments looked at because of what is heard; an hour with subtitles has up to 500


@dataclass(frozen=True)
class Scout:
    """What is shortlisted, and what counts as different. The values were set on the synthetic
    recordings of the benchmark's dev split, where neighbouring values do as well."""

    keyframes: int = 128  # looked at; of more, an even selection
    bursts: int = 32  # looked at, or ``per_frame`` for every frame asked for if that is more
    per_frame: int = 2
    window_s: float = 0.4  # a burst is the data spent in a window of this length
    apart_s: float = 1.0
    settle_s: float = 0.6  # its outcome is looked for up to this long after its peak
    alike: float = 5.0  # changing this % of the picture weighs as much as one even step in time,
    usual: float = 50.0  # or this percentile of the changes from one look to the next, if more
    gap: float = 2.5  # no stretch longer than this many even steps goes without a frame
    burst: float = 0.5  # moments right after a large burst that settled count for 1 + this
    place: float = 3.0  # those the question names ("at the end", "at 3:20") for 1 + this
    query: float = 3.0  # and those whose speech matches the question for up to as much
    spoken: int = 4  # stretches of speech looked at because they match the question best

    def __post_init__(self) -> None:
        if self.keyframes < 1 or min(self.bursts, self.per_frame, self.spoken) < 0:
            raise ValueError("a shortlist needs at least one keyframe and no negative counts")
        weights = min(self.burst, self.query, self.place)
        if min(self.window_s, self.apart_s, self.alike) <= 0 or weights < 0:
            raise ValueError("windows and distances must be positive")
        if self.gap < 1:
            raise ValueError("no choice of frames leaves gaps shorter than one even step")


@dataclass(frozen=True)
class Burst:
    peak: float  # when the most data arrives
    after: float  # the first moment from then on at which little more does
    size: float  # data above the usual, in robust units
    settled: bool  # whether little more does soon after; a moving camera goes on and on


def bursts(t: F64, size: F64, key: BOOL, scout: Scout = Scout(), most: int = 1000) -> list[Burst]:
    """The moments at which unusually much data arrives, largest first.

    Keyframes are left out: they are large because they repeat the whole picture. Data is added
    up over a window because encoders spread one change over neighbouring packets, and reorder
    them; something small moving across a noisy picture shows in the sum alone.
    """
    plain = np.nonzero(~key)[0]
    if plain.size < 3:
        return []
    s = size.astype(np.float64)
    usual = float(np.median(s[plain]))
    s[key] = np.interp(np.nonzero(key)[0], plain, np.minimum(s[plain], usual))
    total = np.concatenate([[0.0], np.cumsum(s)])
    a = np.searchsorted(t, t - scout.window_s / 2)
    b = np.searchsorted(t, t + scout.window_s / 2, side="right")
    spent = total[b] - total[a]
    middle = float(np.median(spent))
    spread = 1.4826 * float(np.median(np.abs(spent - middle))) + 0.05 * middle + 1.0
    z = (spent - middle) / spread

    out: list[Burst] = []
    free = np.ones(t.size, dtype=np.bool_)
    for i in np.argsort(-z, kind="stable"):
        if z[i] < 2 or len(out) == most:
            break
        if not free[i]:
            continue
        near = slice(*np.searchsorted(t, [t[i] - scout.apart_s, t[i] + scout.apart_s]))
        free[near] = False
        quiet = 0.2 * float(np.max(s[int(a[i]) : int(b[i])]))
        soon = range(int(i), int(np.searchsorted(t, t[i] + scout.settle_s)))
        after = next((k for k in soon if float(np.max(s[k + 1 : k + 4], initial=0.0)) < quiet), -1)
        out.append(Burst(float(t[i]), float(t[max(after, i)]), float(z[i]), after >= 0))
    return out


def shortlist(
    t: F64,
    key: BOOL,
    found: list[Burst],
    n: int,
    *,
    scout: Scout = Scout(),
    extra: Sequence[float] = (),
) -> I64:
    """Indices of the frames worth a look when ``n`` are wanted, in time order: keyframes, the
    outcomes of the ``found`` bursts that none of them shows, and the ``extra`` times."""
    keys = np.nonzero(key)[0]
    if keys.size > scout.keyframes:
        keys = keys[np.linspace(0, keys.size - 1, scout.keyframes).round().astype(np.int64)]
    shown = t[keys]
    peaks = np.array([b.peak for b in found])
    sizes = np.array([b.size for b in found])
    hidden: list[float] = []
    for b in found:
        if len(hidden) == max(scout.bursts, scout.per_frame * n):
            break
        # its outcome lasts until the next burst of a comparable size
        later = peaks[(peaks > b.peak) & (sizes >= 0.3 * b.size)]
        until = later.min() if later.size else np.inf
        if not ((shown >= b.after) & (shown < until)).any():
            hidden.append(b.after)
    out = {int(k) for k in keys} | {int(k) for k in np.searchsorted(t, hidden)}

    def add(x: float, reach: float) -> None:
        """Unless something within ``reach`` seconds is on the list already."""
        have = t[np.fromiter(out, dtype=np.int64)] if out else np.zeros(0)
        if not (np.abs(have - x) <= reach).any():
            out.add(max(0, int(np.searchsorted(t, x + 1e-3, side="right")) - 1))

    for x in extra:
        add(float(x), scout.apart_s)
    length = float(t[-1] - t[0])
    for place, step in positions(n, np.zeros(0)):  # something to take in every even step
        add(float(t[0]) + place * length, step * length / 2)
    return np.array(sorted(out), dtype=np.int64)


def around(t0: float, t1: float, every: float = 2.0) -> list[float]:
    """Moments to look at because of what is said from ``t0`` to ``t1``: people name a thing a
    little before or after it is shown. ``t1`` comes from the subtitles and can lie anywhere, so
    there is an end to them."""
    a, b = max(0.0, t0 - 1), t1 + 1
    n = max(2, int(np.ceil((t1 - t0 + 2) / every)) + 1)
    if n > MOST:
        return [float(x) for x in a + np.arange(MOST) * ((b - a) / (n - 1))]
    return [float(x) for x in np.linspace(a, b, n)]


def stir(at: F64, found: list[Burst], scout: Scout = Scout()) -> F64:
    """For each time, the size of the largest burst that settled there or up to ``apart_s``
    before, from 0 (none) to 1 (``BIG`` or more), on a logarithmic scale."""
    out = np.zeros(at.size)
    for b in found:
        if not b.settled:
            continue
        since = at - b.peak
        near = (since >= -scout.window_s / 2) & (since <= scout.apart_s)
        out[near] = np.maximum(out[near], min(1.0, np.log1p(b.size) / np.log1p(BIG)))
    return out


def difference(thumbs: U8) -> F64:
    """How much of the picture differs between any two thumbnails, in %."""
    n, h, w = thumbs.shape[:3]
    rows, cols = np.arange(0, h, BLOCK), np.arange(0, w, BLOCK)
    summed = np.add.reduceat(np.add.reduceat(thumbs.astype(np.float64), rows, 1), cols, 2)
    pixels = np.outer(np.diff(rows, append=h), np.diff(cols, append=w))
    blocks = (summed / pixels[None, :, :, None] / CLEAR).reshape(n, -1, thumbs.shape[3])
    colours = np.moveaxis(blocks, 2, 0).astype(np.float32)
    out = np.zeros((n, n))
    for i in range(n - 1):
        most = np.abs(colours[0, i + 1 :] - colours[0, i])
        for c in colours[1:]:
            np.maximum(most, np.abs(c[i + 1 :] - c[i]), out=most)
        out[i, i + 1 :] = np.minimum(most, 1).mean(1)
    whole: F64 = 100 * (out + out.T)
    return whole


def spread(
    t: F64,
    apart: F64,
    n: int,
    span: tuple[float, float],
    *,
    scout: Scout = Scout(),
    weight: F64 | None = None,
    blank: BOOL | None = None,
    seen: Sequence[int] = (),
) -> list[int]:
    """``n`` of the moments ``t`` (seconds, ascending), in time order: one after another, the one
    farthest from all taken before and from those already ``seen``. ``apart`` is their
    difference in %, ``weight`` stretches the distances to moments that matter more, and
    ``blank`` ones are taken only when nothing else is left.

    A moment is passed over when taking it would leave too few frames to keep every stretch
    below ``scout.gap`` even steps, so that new looks cannot use up the frames that time needs.

    The ends of ``span`` count as places where the most typical picture was seen half a step
    away, so frames keep half a step's distance from them as in even sampling, unless something
    unusual is on show there.
    """
    n = min(n, t.size - len(set(seen)))
    if n < 1:
        return []
    step = max(span[1] - span[0], 1e-9) / (n + len(set(seen)))
    changes = np.diag(apart, 1)
    usual = float(np.percentile(changes, scout.usual)) if changes.size else 0.0
    look = apart / max(scout.alike, usual)
    typical = int(np.argmin(apart.sum(1)))
    end = 2 * np.minimum(t - span[0], span[1] - t) / step
    near = np.hypot(look[typical], np.maximum(end, 0.0))
    for k in seen:
        near = np.minimum(near, np.hypot(look[k], (t - t[k]) / step))
    order = np.ones(t.size) if weight is None else weight
    free = np.ones(t.size, dtype=np.bool_)
    free[list(seen)] = False
    shows = np.ones(t.size, dtype=np.bool_) if blank is None else ~blank
    reach = scout.gap * step

    def wanting(stretch: F64) -> F64:
        """How many frames it takes to cut a stretch without any into short enough ones."""
        out: F64 = np.maximum(np.ceil(stretch / reach - 1e-9) - 1, 0)
        return out

    # half a gap is allowed at either end, as if there were a frame as far outside
    marks = np.array(sorted([span[0] - reach / 2, *t[list(seen)], span[1] + reach / 2]))
    taken: list[int] = []
    for left in range(n - 1, -1, -1):
        among = free & shows if (free & shows).any() else free.copy()
        after = np.clip(np.searchsorted(marks, t, side="right"), 1, marks.size - 1)
        a, b = marks[after - 1], marks[after]
        need = wanting(np.diff(marks)).sum() - wanting(b - a) + wanting(t - a) + wanting(b - t)
        among &= need <= max(left, float(need[among].min()))
        k = int(np.argmax(np.where(among, near * order, -1.0)))
        taken.append(k)
        free[k] = False
        marks = np.insert(marks, np.searchsorted(marks, t[k]), t[k])
        near = np.minimum(near, np.hypot(look[k], (t - t[k]) / step))
    return sorted(taken)


def allocate_scout(
    t: F64,
    novelty: F64,
    size: F64,
    keyframe: BOOL,
    budget: int,
    look: Look,
    *,
    eligible: BOOL | None = None,
    relevance: F64 | None = None,
    question: str | None = None,
    points: Sequence[float] = (),
    source_long_side: int | None = None,
    spatial: F64 | None = None,
    config: AllocatorConfig = AllocatorConfig(),
    scout: Scout = Scout(),
    seen: Sequence[float] = (),
) -> Allocation:
    """Choose ``budget`` frames by scouting; the counterpart of :func:`motus.allocator.allocate`.

    ``points`` are moments worth a look for reasons other than packet sizes, ``seen`` the times
    of frames shown before: the new ones are the farthest from those. All frames get the middle
    tier, or tiers by detail when ``config.tier_by == "spatial"``. The allocation's segments are
    the stretches that each frame stands for: up to halfway to the next one.
    """
    idx = np.arange(t.size) if eligible is None else np.nonzero(eligible)[0]
    if budget < 1 or idx.size == 0:
        return Allocation([], [], budget, config)
    tt, span = t[idx], (float(t[idx[0]]), float(t[idx[-1]]))
    inside = [x for x in points if span[0] <= x <= span[1]]
    if len(inside) > MOST:
        inside = [float(x) for x in np.sort(inside)[_evenly(len(inside), MOST)]]
    found = bursts(tt, size[idx], keyframe[idx], scout)
    listed = shortlist(tt, keyframe[idx], found, budget, scout=scout, extra=inside)
    old = np.searchsorted(tt, np.asarray(seen, dtype=np.float64) + 1e-3, side="right") - 1
    old = np.unique(old[old >= 0])
    listed = np.union1d(listed, old)
    if listed.size - old.size < budget:  # short or bare video: take what there is
        listed = np.union1d(listed, _evenly(tt.size, budget + old.size))
    at = tt[listed]
    thumbs = look(idx[listed])
    weight = 1.0 + scout.burst * stir(at, found, scout)
    if relevance is not None:
        weight += scout.query * relevance[idx][listed]
    named = None if question is None else place_density(at, question, span[1])
    if named is not None:
        weight += scout.place * named
    picked = spread(
        at,
        difference(thumbs),
        budget,
        span,
        scout=scout,
        weight=weight,
        blank=thumbs.reshape(at.size, -1).std(axis=1) < BLANK,
        seen=[int(k) for k in np.searchsorted(listed, old)],
    )
    frames_at = listed[picked]
    middle = config.tiers[1] if not source_long_side else min(config.tiers[1], source_long_side)
    tiers = [middle] * len(picked)
    if config.tier_by == "spatial" and spatial is not None:
        sp = spatial[idx][frames_at].astype(np.float64)
        if np.isfinite(sp).any():
            sp = np.where(np.isfinite(sp), sp, np.nanmedian(sp))
            tiers = spatial_tiers(sp, config, source_long_side)
    nv = np.nan_to_num(novelty[idx], nan=0.0)
    cuts = [span[0], *((tt[frames_at][1:] + tt[frames_at][:-1]) / 2), span[1]]
    segments = []
    for i, (t0, t1) in enumerate(pairwise(cuts)):
        last = i == len(cuts) - 2
        part = slice(*np.searchsorted(tt, [t0, t1 + 1e-9 if last else t1]))
        mass = float(np.maximum(nv[part], 0).sum())
        segments.append(Segment(float(t0), float(t1), mass, 1))
    frames = [
        Frame(float(tt[p]), int(idx[p]), tier, float(nv[p]), i)
        for i, (p, tier) in enumerate(zip(frames_at, tiers, strict=True))
    ]
    return Allocation(frames, segments, budget, config)


def ahead(
    t: F64, size: F64, keyframe: BOOL, budget: int, *, eligible: BOOL, scout: Scout = Scout()
) -> I64:
    """The frames that choosing ``budget`` from the whole video starts by looking at. The sound
    and the question put others on the list, but these can be read before either is known."""
    idx = np.nonzero(eligible)[0]
    if budget < 1 or idx.size == 0:
        return idx[:0]
    tt, key = t[idx], keyframe[idx]
    return idx[shortlist(tt, key, bursts(tt, size[idx], key, scout), budget, scout=scout)]


def _evenly(size: int, n: int) -> I64:
    where = np.linspace(0, size - 1, min(n, size) * 2 + 1)[1::2]
    return np.unique(where.round().astype(np.int64))
