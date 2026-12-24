"""The share-based allocator: uniform at its base, bounded gaps, and what each share adds."""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from motus.allocator import AllocatorConfig
from motus.shares import (
    Shares,
    allocate_shares,
    count_for,
    mix,
    place_density,
    place_frames,
    places,
    positions,
)

FPS = 25.0
T = np.arange(0, 100, 1 / FPS)
FLAT = np.zeros(T.size)
NONE = Shares(novelty=0, query=0, place=0, settle_s=0)


def times(n: int, shares: Shares, novelty: np.ndarray = FLAT, **kw: object) -> list[float]:
    return [f.t for f in allocate_shares(T, novelty, n, shares=shares, **kw).frames]  # type: ignore[arg-type]


@pytest.mark.parametrize("n", [1, 7, 8, 64])
def test_without_shares_it_is_uniform_sampling(n: int) -> None:
    want = [(k + 0.5) * 100 / n for k in range(n)]
    assert times(n, NONE) == pytest.approx(want, abs=1 / FPS)
    busy = np.where(T < 20, 6.0, 0.0)
    assert times(n, NONE, busy) == pytest.approx(want, abs=1 / FPS)


def test_novelty_draws_frames_but_leaves_no_hole() -> None:
    busy = np.where((T >= 40) & (T < 50), 8.0, -4.0)  # a tenth of the video holds the action
    for share in (0.3, 0.6):
        got = times(20, Shares(novelty=share, query=0, place=0, settle_s=0), busy)
        inside = sum(40 <= t < 50 for t in got)
        assert inside == pytest.approx(20 * (share + (1 - share) / 10), abs=1.1)
        gaps = [b - a for a, b in itertools.pairwise([0.0, *got, 100.0])]
        assert max(gaps) <= 100 / 20 / (1 - share) + 2 / FPS  # at most 1/coverage x uniform


def test_shares_go_back_to_coverage_when_a_signal_is_silent() -> None:
    s = Shares(novelty=0.3, query=0.4, place=0.4, min_coverage=0.2)
    _, got = mix(T, FLAT, s)
    assert got == pytest.approx({"novelty": 0.3, "coverage": 0.7})
    _, got = mix(T, FLAT, s, relevance=np.zeros(T.size))  # nothing in the speech matches
    assert got == pytest.approx({"novelty": 0.3, "coverage": 0.7})
    match = np.where(T > 90, 1.0, 0.0)
    density, got = mix(T, FLAT, s, relevance=match, place=match)
    assert got["coverage"] == pytest.approx(0.2)  # the others are scaled down to leave this
    assert got["novelty"] / got["query"] == pytest.approx(0.75)
    assert density.mean() == pytest.approx(1.0) and density.min() >= 0.2
    with pytest.raises(ValueError, match="negative"):
        Shares(novelty=-0.1)


def test_frames_settle_away_from_a_change() -> None:
    novelty = np.where(np.abs(T - 50) < 1.0, 9.0, 0.0)  # a dissolve in the middle of the step
    assert times(1, NONE, novelty)[0] == pytest.approx(50, abs=1 / FPS)
    calm = times(1, Shares(novelty=0, query=0, place=0), novelty)[0]
    assert abs(calm - 50) >= 1.4 and 25 <= calm <= 75
    assert times(1, Shares(novelty=0, query=0, place=0))[0] == pytest.approx(50, abs=1 / FPS)


def test_new_places_even_out_the_gaps_that_were_left() -> None:
    assert [p for p, _ in positions(4, np.zeros(0))] == [0.125, 0.375, 0.625, 0.875]
    places = [p for p, _ in positions(2, np.array([0.5]))]
    assert places == pytest.approx([1 / 6, 5 / 6])  # each end: a spacing and a half
    # one wide gap takes them all: three frames cut 0.8 into four
    assert [p for p, _ in positions(3, np.array([0.1, 0.9]))] == pytest.approx([0.3, 0.5, 0.7])


@pytest.mark.parametrize("first", [1, 5, 8, 13])
def test_asking_for_more_pays_only_for_new_frames(first: int) -> None:
    rng = np.random.default_rng(first)
    novelty = rng.normal(0, 1, T.size) + 6 * (rng.random(T.size) < 0.01)
    had: list[float] = []
    for n in (first, 8, 16):
        new = [f.t for f in allocate_shares(T, novelty, n, shares=NONE, seen=had).frames]
        assert len(new) == n and new == sorted(new) and not set(new) & set(had)
        had = sorted([*had, *(round(t, 3) for t in new)])  # as an agent hands them back
    edges = np.array([0.0, *had, 100.0])
    assert np.diff(edges)[1:-1].max() < 2.05 * 100 / len(had)  # never far from even

    few = allocate_shares(T[:10], novelty[:10], 6, shares=NONE)
    rest = allocate_shares(T[:10], novelty[:10], 6, shares=NONE, seen=[f.t for f in few.frames])
    assert len(few.frames) == 6 and len(rest.frames) == 4  # and then the video is used up


def test_common_looks_get_fewer_frames_per_second() -> None:
    chart = (T >= 40) & (T < 50)  # on screen once for a tenth of the time, the face otherwise
    common = np.where(chart, 0.1, 0.9)
    some = replace(NONE, rare=0.8)
    even, rare = times(20, NONE, common=common), times(20, some, common=common)
    inside = [sum(40 <= t < 50 for t in ts) for ts in (even, rare)]
    assert inside[0] == 2 and inside[1] in (4, 5)  # three times the rate, minus the even share
    one_each = replace(NONE, rare=1.0, rare_power=1.0, min_coverage=0.01)
    assert sum(40 <= t < 50 for t in times(20, one_each, common=common)) == 10  # half for each
    assert times(20, some) == even  # nothing known about the looks


def test_calm_keyframes_are_preferred_because_they_decode_alone() -> None:
    key = np.zeros(T.size, dtype=bool)
    key[[1000, 1300, 1490]] = True  # 40, 52 and 59.6 s, all in the middle half of one step
    novelty = np.where(key, 7.0, 0.0)  # a keyframe is always large
    novelty[(T > 51) & (T < 53) & ~key] = 6.0  # the one at 52 s sits inside a dissolve
    novelty[(T > 44) & (T < 46)] = -1.0  # the calmest moment of all has no keyframe
    even = Shares(novelty=0, query=0, place=0)
    alloc = allocate_shares(T, novelty, 1, keyframe=key, shares=even)
    assert alloc.frames[0].t in (T[1000], T[1490])
    free = Shares(novelty=0, query=0, place=0, key_margin=None)
    assert 44 < allocate_shares(T, novelty, 1, keyframe=key, shares=free).frames[0].t < 46
    # a video of busy surroundings only: the keyframe has nothing over the calmest frame
    busy = np.where(np.abs(T - 45) < 1, 0.0, 6.0) + np.where(key, 1.0, 0.0)
    only = np.zeros(T.size, dtype=bool)
    only[1300] = True
    strict = Shares(novelty=0, query=0, place=0, key_margin=-0.5)
    assert 44 < allocate_shares(T, busy, 1, keyframe=only, shares=strict).frames[0].t < 46


@pytest.mark.parametrize(
    ("question", "want"),
    [
        ("Why is the dog barking at the beginning of the video?", [(0, 60)]),
        ("What is shown in the opening shot?", [(0, 60)]),
        ("What happens in the first few minutes?", [(0, 60)]),
        ("How many peppers are on the plate in the video's final shot?", [(540, 600)]),
        ("What does she say at the end?", [(540, 600)]),
        ("How does the movie end?", [(540, 600)]),
        ("Who enters in the middle of the video?", [(200, 400)]),
        ("What is on the table at 03:20?", [(194, 206)]),
        ("What does he pick up at 65 seconds?", [(59, 71)]),
        ("Where is the house at the end of the street?", []),
        ("What is at the beginning of the road?", []),
        ("Who wins the game at 17:10?", []),  # the video is only ten minutes long
        ("What did he do at 7:30 pm?", []),
        ("What was the final score?", []),
        ("Which team is first?", []),
        (f"What is shown at {'9' * 5000} seconds?", []),  # more digits than Python reads
    ],
)
def test_places_named_in_a_question(question: str, want: list[tuple[float, float]]) -> None:
    assert places(question, 600.0) == [pytest.approx(w) for w in want]


def test_a_named_place_gets_its_share() -> None:
    got = times(20, Shares(settle_s=0, novelty=0), question="What happens at the end?")
    assert sum(t >= 90 for t in got) == pytest.approx(20 * (0.4 + 0.6 / 10), abs=1.1)
    assert place_density(T, "What happens?", 100.0) is None


def test_small_videos_and_tiny_budgets() -> None:
    assert allocate_shares(T, FLAT, 0).frames == []
    few = T[:5]
    assert len(allocate_shares(few, FLAT[:5], 12).frames) == 5  # no frame twice
    spike = np.full(T.size, 1e-9)
    spike[1000] = 1.0  # one frame outweighs every step but still counts once
    picked = place_frames(T, FLAT, spike, 10)
    assert len(picked) == len(set(picked)) == 10 and picked == sorted(picked)
    shown = np.ones(T.size, dtype=bool)
    shown[::2] = False
    alloc = allocate_shares(T, FLAT, 6, eligible=shown)
    assert all(shown[f.index] for f in alloc.frames)
    assert sum(s.frames for s in alloc.segments) == 6 and alloc.manifest()["allocated"] == 6


def test_tiers_and_token_counts() -> None:
    detail = np.where(T < 50, 1.0, 8.0)
    spatial = AllocatorConfig(tier_by="spatial")
    alloc = allocate_shares(T, FLAT, 8, spatial=detail, config=spatial, source_long_side=1280)
    small_first = [f.tier for f in alloc.frames]
    assert small_first[:4] == [224] * 4 and set(small_first[4:]) <= {448, 896}
    plain = allocate_shares(T, FLAT, 8, source_long_side=320)
    assert {f.tier for f in plain.frames} == {320}  # never above the source
    assert count_for(984, 37, 0.0) == 26 and count_for(984, 37, 0.3) == 18
    assert count_for(20, 37, 0.0) == 1
