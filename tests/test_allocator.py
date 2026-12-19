"""Allocator: segmentation, merging, water-filling, frame picking and tiers."""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest

from motus.allocator import (
    AllocatorConfig,
    _merge_to,
    allocate,
    segment_bounds,
    uniform,
    water_fill,
)


def _cap(n: int, c: int = 10_000) -> np.ndarray:
    return np.full(n, c, dtype=np.int64)


@pytest.mark.parametrize(
    ("weights", "budget", "capacity", "expected"),
    [
        ([1, 1, 2], 8, None, [2, 2, 4]),
        ([1, 1, 1], 10, None, [4, 3, 3]),  # largest remainder; ties to the earlier segment
        ([100, 1, 1], 3, None, [1, 1, 1]),  # the floor of one frame wins
        ([10, 1], 10, [3, 100], [3, 7]),  # capacity caps, the rest moves on
        ([1, 1], 50, [5, 5], [5, 5]),  # budget above capacity: everything that fits
    ],
)
def test_water_fill(
    weights: list[float], budget: int, capacity: list[int] | None, expected: list[int]
) -> None:
    w = np.asarray(weights, dtype=np.float64)
    cap = _cap(w.size) if capacity is None else np.asarray(capacity, dtype=np.int64)
    assert water_fill(w, budget, cap).tolist() == expected


def test_water_fill_needs_merged_segments() -> None:
    with pytest.raises(ValueError):
        water_fill(np.ones(5), 3, _cap(5))


def test_merge_absorbs_the_lowest_mass_segment_first() -> None:
    # 1 (at 10) joins its lighter neighbour (at 20); then the 1 at 40 joins its only neighbour
    starts, mass = _merge_to([0, 10, 20, 30, 40], [5.0, 1.0, 1.0, 9.0, 1.0], 3)
    assert starts == [0, 10, 30] and mass == [5.0, 2.0, 10.0]
    assert _merge_to([0, 5], [1.0, 2.0], 4) == ([0, 5], [1.0, 2.0])  # nothing to do


def test_segments_merge_close_boundaries_and_split_long_ones() -> None:
    t = np.arange(0, 200, 0.5)
    key = np.zeros(t.size, dtype=bool)
    key[[4, 5, 20]] = True  # at 2.0, 2.5 (closer than 1.5 s to 2.0: merged) and 10 s
    starts = segment_bounds(t, np.zeros(t.size), key, None, AllocatorConfig())
    s = t[starts]
    assert s[0] == 0 and 2.0 in s and 2.5 not in s and 10.0 in s
    lengths = np.diff(np.append(s, t[-1]))
    assert lengths.max() <= 60.0 + 1e-9  # 190 s of static video split into <= 60 s pieces


def test_novelty_peaks_and_extra_boundaries_open_segments() -> None:
    t = np.arange(0, 30, 0.1)
    nov = np.zeros(t.size)
    nov[150] = 5.0  # a spike at 15 s
    key = np.zeros(t.size, dtype=bool)
    starts = segment_bounds(t, nov, key, np.asarray([22.0]), AllocatorConfig())
    assert set(np.round(t[starts], 6)) == {0.0, 15.0, 22.0}


def _curve(seconds: float = 120.0, fps: float = 30.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(0, seconds, 1 / fps)
    rng = np.random.default_rng(0)
    nov = rng.normal(-0.5, 0.3, t.size)
    nov[(t > 60) & (t < 70)] += 3.0  # an eventful ten seconds
    key = np.zeros(t.size, dtype=bool)
    key[:: int(2 * fps)] = True
    return t, nov, key


def test_allocation_spends_the_budget_and_follows_novelty() -> None:
    t, nov, key = _curve()
    a = allocate(t, nov, 16, keyframe=key)
    ts = np.asarray([f.t for f in a.frames])
    assert len(a.frames) == 16 and sum(s.frames for s in a.segments) == 16
    assert (np.diff(ts) > 0).all()  # time order, no duplicates
    in_event = ((ts > 60) & (ts < 70)).sum()
    u = t[uniform(t, 16)]
    assert in_event >= 4 and ((u > 60) & (u < 70)).sum() <= 2  # uniform: about 1.3


@pytest.mark.parametrize(("alpha", "expected"), [(0.0, [10, 10]), (0.7, [5, 15]), (1.0, [3, 17])])
def test_alpha_shapes_water_filling(alpha: float, expected: list[int]) -> None:
    # Two 60 s segments (one keyframe at 60 s, no novelty peaks): quiet, then busy.
    t = np.arange(0, 120, 0.5)
    nov = np.where(t < 60, -1.0, 1.5)
    key = t == 60.0
    a = allocate(t, nov, 20, keyframe=key, config=AllocatorConfig(alpha=alpha, peak_z=99.0))
    assert [s.frames for s in a.segments] == expected


def test_min_spacing_within_segments() -> None:
    t, nov, key = _curve()
    for within in ("peaks", "stratified"):
        a = allocate(t, nov, 64, keyframe=key, config=AllocatorConfig(within=within))
        by_segment: dict[int, list[float]] = {}
        for f in a.frames:
            by_segment.setdefault(f.segment, []).append(f.t)
        for times in by_segment.values():
            assert all(b - a >= 0.25 - 1e-9 for a, b in itertools.pairwise(times))


def test_tiers_follow_quantiles_and_never_upscale() -> None:
    t, nov, key = _curve()
    a = allocate(t, nov, 20, keyframe=key)
    assert a.tier_counts() == {224: 6, 448: 12, 896: 2}  # bottom 30 %, top 10 %
    top = max(a.frames, key=lambda f: f.novelty)
    assert top.tier == 896
    small = allocate(t, nov, 20, keyframe=key, source_long_side=320)
    assert {f.tier for f in small.frames} <= {224, 320}


def test_eligible_mask_and_edge_cases() -> None:
    t, nov, key = _curve(10.0)
    hidden = np.zeros(t.size, dtype=bool)
    hidden[1::2] = True
    a = allocate(t, nov, 8, keyframe=key, eligible=~hidden)
    assert all(not hidden[f.index] for f in a.frames)
    assert allocate(t, nov, 0).frames == []
    assert allocate(np.zeros(0), np.zeros(0), 8).frames == []
    few = allocate(t[:3], nov[:3], 50)  # 3 frames, 0.07 s apart: room for one at 0.25 s spacing
    assert len(few.frames) == 1
    with pytest.raises(ValueError):
        allocate(t, nov[:-1], 8)


def test_manifest_round_trips_to_json() -> None:
    import json

    t, nov, key = _curve()
    m = allocate(t, nov, 8, keyframe=key).manifest()
    assert json.loads(json.dumps(m))["allocated"] == 8


def test_uniform_baseline() -> None:
    t = np.arange(0, 100, 0.5)
    idx = uniform(t, 10)
    assert idx.size == 10
    assert np.allclose(np.diff(t[idx]), 10.0, atol=0.5)


def test_one_hour_allocation_is_fast() -> None:
    # Gate P0 asks for < 50 ms on a 1-hour video; the bound here only catches regressions.
    n = 30 * 3600
    t = np.arange(n) / 30.0
    nov = np.random.default_rng(1).standard_normal(n)
    key = np.zeros(n, dtype=bool)
    key[::60] = True
    start = time.perf_counter()
    a = allocate(t, nov, 64, keyframe=key)
    assert len(a.frames) == 64
    assert time.perf_counter() - start < 0.5


def test_extra_boundaries_add_the_bonus_mass() -> None:
    t = np.arange(0, 120, 0.5)
    nov = np.full(t.size, -0.5)
    key = np.isin(t, np.arange(0, 120, 10.0))
    cfg = AllocatorConfig(peak_z=99.0)
    plain = allocate(t, nov, 24, keyframe=key, extra_boundaries_s=np.asarray([55.0]), config=cfg)
    no_bonus = AllocatorConfig(peak_z=99.0, boundary_bonus_s=0.0)
    flat = allocate(
        t, nov, 24, keyframe=key, extra_boundaries_s=np.asarray([55.0]), config=no_bonus
    )
    seg = {s.t0: s for s in plain.segments}
    seg0 = {s.t0: s for s in flat.segments}
    assert 55.0 in seg and 55.0 in seg0  # the boundary opens a segment either way
    rate = float(np.log1p(np.exp(-0.5)))  # softplus of the flat curve: its median density
    assert seg[55.0].mass - seg0[55.0].mass == pytest.approx(2.0 * rate)
    assert seg[55.0].frames >= seg0[55.0].frames


def test_flat_segments_show_the_boundary_frame() -> None:
    t = np.arange(0, 60, 0.2)
    nov = np.zeros(t.size)
    key = np.isin(np.round(t, 6), [10.0, 20.0, 30.0, 40.0, 50.0])
    # 21.0 is within merge_s of the keyframe at 20 s: no segment of its own, but its frame wins
    a = allocate(t, nov, 6, keyframe=key, extra_boundaries_s=np.asarray([21.0]))
    assert any(abs(f.t - 21.0) < 1e-6 for f in a.frames)
    b = allocate(t, nov, 6, keyframe=key)
    assert not any(abs(f.t - 21.0) < 1e-6 for f in b.frames)


def test_no_segment_sliver_at_the_end() -> None:
    t = np.arange(0, 30, 0.1)
    key = np.zeros(t.size, dtype=bool)
    a = allocate(t, np.zeros(t.size), 4, keyframe=key, extra_boundaries_s=np.asarray([29.5]))
    assert all(s.t0 < 29.0 for s in a.segments)


def test_settled_picking_avoids_the_change_in_progress() -> None:
    t = np.arange(0, 20, 0.04)  # 25 fps, one segment (no keyframes, no peaks above peak_z)
    nov = np.zeros(t.size)
    burst = (t >= 9.0) & (t < 11.0)  # a slide sliding in: novelty high while it moves
    nov[burst] = 1.5
    peak = allocate(t, nov, 1, config=AllocatorConfig(peak_z=99))
    settled = allocate(t, nov, 1, config=AllocatorConfig(peak_z=99, within="settled"))
    assert 9.0 <= peak.frames[0].t < 11.0  # the doc's rule shows the change mid-way
    (f,) = settled.frames
    assert not 8.5 <= f.t < 11.45  # a calm second around it: clear of the burst
    assert 5.0 <= f.t < 15.0  # in the middle half of the segment


def test_settled_picking_spreads_over_a_still_segment() -> None:
    t = np.arange(0, 40, 0.04)
    got = allocate(t, np.zeros(t.size), 4, config=AllocatorConfig(peak_z=99, within="settled"))
    assert [round(f.t) for f in got.frames] == [5, 15, 25, 35]  # middle of each quarter


def test_spatial_tiers_give_pixels_to_detail_not_motion() -> None:
    t = np.arange(0, 100, 1.0)
    nov = np.zeros(t.size)
    nov[[5, 15, 25, 35, 45, 55, 65, 75, 85, 95]] = np.linspace(3, 4, 10)  # motion peaks
    spatial = np.full(t.size, 10.0)
    spatial[40:50] = 50.0  # a detailed (text) stretch with no motion
    spatial[0:40] = 1.0  # four flat stretches (titles, black): their pixels fund one upgrade
    key = (np.arange(t.size) % 10) == 0
    cfg = AllocatorConfig(merge_s=0.5, tier_by="spatial")
    got = allocate(t, nov, 10, keyframe=key, spatial=spatial, config=cfg)
    tier = {round(f.t): f.tier for f in got.frames}
    assert [s for s, x in tier.items() if x == 896] == [45]  # the detailed frame
    assert sorted(s for s, x in tier.items() if x == 224) == [5, 15, 25, 35]  # the flat ones
    pixels = sum(f.tier**2 for f in got.frames)
    assert pixels <= len(got.frames) * 448**2  # never more than every frame at the middle tier
    spatial[30:40] = 10.0  # three flat frames free too little for an upgrade
    fewer = allocate(t, nov, 10, keyframe=key, spatial=spatial, config=cfg)
    assert 896 not in {f.tier for f in fewer.frames}
    doc = allocate(t, nov, 10, keyframe=key, spatial=spatial, config=AllocatorConfig(merge_s=0.5))
    assert [f.t for f in doc.frames] == [f.t for f in got.frames]  # same frames, other tiers
    assert any(f.tier == 896 and round(f.t) != 45 for f in doc.frames)


def test_spatial_tiers_leave_uniform_detail_alone() -> None:
    t = np.arange(0, 100, 1.0)
    nov = np.zeros(t.size)
    key = (np.arange(t.size) % 10) == 0
    rng = np.random.default_rng(0)
    spatial = 10.0 * (1 + 0.2 * rng.standard_normal(t.size))  # all text cards, say
    cfg = AllocatorConfig(merge_s=0.5, tier_by="spatial")
    got = allocate(t, nov, 10, keyframe=key, spatial=spatial, config=cfg)
    assert {f.tier for f in got.frames} == {448}  # no forced 224s, unlike quantile tiers
