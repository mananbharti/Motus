"""Files from strangers may be made to be slow. What is done with them grows with their size and not
with its square, and each of these used to take minutes or far longer."""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np
import pytest

from motus.audio import SR, ChangePoint, _Features, clearest_first, dedupe
from motus.bitstream import FrameType, make_parser
from motus.bitstream.av1 import iter_obus
from motus.bitstream.common import MOST_UNITS, iter_annexb, iter_length_prefixed
from motus.excerpts import _spread
from motus.novelty import _block_trend
from motus.transcript import Cue, Transcript, bm25, relevance, tokens, windows

RNG = np.random.default_rng(7)


@contextmanager
def soon(seconds: float = 10.0) -> Iterator[None]:
    """Far more than it takes, for slow computers."""
    began = time.perf_counter()
    yield
    assert time.perf_counter() - began < seconds


@pytest.mark.parametrize(
    "units",
    [
        pytest.param(lambda n: iter_annexb(b"\0\0\1\x0c" * n), id="start codes"),
        pytest.param(lambda n: iter_length_prefixed(b"\1\x0c" * n, 1), id="lengths"),
        pytest.param(lambda n: iter_obus(b"\x12\0" * n), id="AV1"),
    ],
)
def test_a_packet_of_millions_of_units(units: Callable[[int], Iterator[object]]) -> None:
    assert len(list(units(5))) == 5
    with soon():
        assert len(list(units(3_000_000))) == MOST_UNITS


@pytest.mark.parametrize("codec", ["h264", "hevc", "av1"])
def test_a_picture_type_behind_too_many_units_is_unknown(codec: str) -> None:
    parser = make_parser(codec, None)
    assert parser is not None
    filler = {"h264": b"\0\0\1\x0c\xff", "hevc": b"\0\0\1\x4c\1\xff", "av1": b"\x12\0"}[codec]
    with soon():
        assert parser(filler * 1_000_000)[0] is FrameType.UNKNOWN


def test_parameter_sets_without_end() -> None:
    """Every one of 255 lists claims 65,535 entries, and none of them is there."""
    head = b"\1" + bytes(20) + b"\3\xff"
    with soon():
        for body in (b"\x22\xff\xff" * 255, b"\x22\xff\xff" + b"\0\3\x44\1\xc1" * 65_535):
            assert make_parser("hevc", head + body) is not None


def slow_trend(t: np.ndarray, y: np.ndarray, block_s: float) -> np.ndarray:
    blocks = np.floor((t - t[0]) / block_s)
    ids = np.unique(blocks)
    centers = [t[blocks == b].mean() for b in ids]
    return np.interp(t, centers, [np.median(y[blocks == b]) for b in ids])


def test_a_trend_over_many_blocks() -> None:
    t = np.cumsum(RNG.exponential(1.5, 400))
    y = RNG.normal(size=400)
    np.testing.assert_allclose(_block_trend(t, y, 10.0), slow_trend(t, y, 10.0))
    n = 300_000
    with soon():
        apart = _block_trend(np.arange(n) * 60.0, np.arange(n) % 7.0, 10.0)
    np.testing.assert_allclose(apart, np.arange(n) % 7.0)


def test_the_order_of_a_choice() -> None:
    """The middle first, then the middle of the widest gap that is left."""
    for n in (1, 2, 3, 10, 57):
        order = _spread(n)
        assert sorted(order) == list(range(n))
        for k in range(1, n):
            taken = [-1, *sorted(order[:k]), n]
            widest = max(b - a - 1 for a, b in itertools.pairwise(taken))
            left = max(a for a in taken if a < order[k])
            right = min(b for b in taken if b > order[k])
            assert right - left - 1 == widest and order[k] == (left + 1 + right) // 2
    with soon():
        assert len(_spread(300_000)) == 300_000


def talk(n: int, step: float) -> Transcript:
    words = ("proof", "lemma", "river", "stone", "light", "paper", "music", "glass")
    said = (f"{words[i % 8]} {words[(i * i) % 7]} {i % 11}" for i in range(n))
    return Transcript(tuple(Cue(i * step, i * step + 1, s) for i, s in enumerate(said)), "file", "")


def test_the_speech_around_every_frame() -> None:
    tr, times = talk(200, 2.5), np.sort(RNG.uniform(-5, 520, 900))
    found = windows(tr)
    score = bm25([w.words for w in found], tokens("the proof on paper"))
    slow = np.zeros(times.size)
    for w, s in zip(found, score / score.max(), strict=True):
        near = (times >= w.t0 - 1) & (times < w.t1 + 1)
        slow[near] = np.maximum(slow[near], s)
    np.testing.assert_allclose(relevance(tr, "the proof on paper", times), slow)
    long = talk(60_000, 5.0)
    with soon():
        assert relevance(long, "proof", np.arange(0, 300_000, 1.0)).max() == 1


def slow_dedupe(points: list[ChangePoint], window: float) -> list[ChangePoint]:
    kept: list[ChangePoint] = []
    for c in clearest_first(points):
        if all(abs(c.t - k.t) >= window for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c.t)


def test_changes_of_the_sound_that_lie_close() -> None:
    kinds = ("pause_end", "acoustic_change", "sound_event", "semantic_shift")

    def points(n: int, apart: float) -> list[ChangePoint]:
        at, strength = RNG.uniform(0, n * apart, n), RNG.uniform(0, 9, n)
        return [ChangePoint(float(t), kinds[i % 4], float(strength[i])) for i, t in enumerate(at)]

    for apart in (0.1, 0.5, 2.0):
        some = points(300, apart)
        assert dedupe(some, 0.5) == slow_dedupe(some, 0.5)
    with soon():
        assert len(dedupe(points(100_000, 5.0), 0.5)) > 80_000


def test_sound_in_very_small_pieces() -> None:
    x = np.sin(np.arange(30 * SR) / 9).astype(np.float32)
    whole, bits = _Features(), _Features()
    whole.push(x)
    with soon():
        for i in range(0, x.size, 2):
            bits.push(x[i : i + 2])
    for a in (whole, bits):
        a.finish()
    assert len(whole.done) == len(bits.done)
    for one, other in zip(whole.done, bits.done, strict=True):
        assert all(np.array_equal(a, b) for a, b in zip(one, other, strict=True))
