"""Thumbnails of keyframes, and how much of a video looks like each moment."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from motus.errors import MotusError
from motus.index import index_video, load_index
from motus.looks import Looks, at, commonness, read_looks
from motus.packets import read_tier0
from motus.shares import Shares

Clip = Callable[[str], Path]


def painted(*shots: tuple[float, int]) -> Looks:
    """One keyframe per shot: (start, grey level), or a random picture for a negative level."""
    thumbs = [
        np.random.default_rng(-g).integers(0, 256, (18, 32, 3), dtype=np.uint8)
        if g < 0
        else np.full((18, 32, 3), g, dtype=np.uint8)
        for _, g in shots
    ]
    return Looks(np.array([t for t, _ in shots]), np.stack(thumbs))


def test_a_look_that_returns_counts_every_time() -> None:
    # face, chart, face, face from another take, a caption: 100 s in all
    looks = painted((0, 60), (40, -1), (50, 60), (80, 64), (95, 240))
    share = commonness(looks, 100.0)
    assert share[[0, 2]] == pytest.approx([0.85, 0.85], abs=0.01)  # 40 + 30 + 15 s
    assert share[3] == pytest.approx(0.85, abs=0.03)  # nearly the same picture
    assert share[1] == pytest.approx(0.10, abs=1e-3) and share[4] == pytest.approx(0.05, abs=1e-3)


def test_values_carry_over_from_the_keyframe_before() -> None:
    looks = painted((0.5, 10), (4, 20), (9, 30))
    got = at(looks, np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.5, 3.9, 4.0, 8.0, 9.0, 50.0]))
    assert got.tolist() == [1, 1, 1, 2, 2, 3, 3]


@pytest.mark.parametrize("key", ["h264_mp4", "h264_ts", "vp9_webm"])
def test_looks_of_a_real_file(clip: Clip, key: str) -> None:
    path = clip(key)
    v = read_tier0(path, audio=False).video
    keys = v.t[v.key & ~v.hidden]
    looks = read_looks(path, keys)
    assert looks.thumbs.shape == (keys.size, 18, 32, 3) and looks.t.tolist() == keys.tolist()
    few = read_looks(path, keys, most=2)
    assert few.t.tolist() == [keys[0], keys[-1]]
    # 0-3 s texture A, 3-5 s texture B, 5-8 s texture C (a keyframe every 2 s: 0, 2, 4, 6)
    share = at(looks, commonness(looks, 8.0), np.array([1.0, 3.5, 7.0]))
    assert share == pytest.approx([0.5, 0.5, 0.25], abs=0.13)


def test_no_keyframes_no_looks(clip: Clip) -> None:
    looks = read_looks(clip("h264_mp4"), np.zeros(0))
    assert looks.t.size == 0 and commonness(looks, 8.0).size == 0


def test_the_index_reads_looks_once_and_when_asked(clip: Clip, tmp_path: Path) -> None:
    source = tmp_path / "v.mp4"
    shutil.copy(clip("h264_mp4"), source)
    ix = index_video(source, cache=tmp_path / "cache")
    kept = ix.root / "looks.npz"
    plain = ix.allocate(4, shares=Shares(rare=0))
    assert not kept.exists()  # nobody asked
    rare = Shares(novelty=0, rare=0.8, query=0, place=0)
    first = ix.allocate(4, shares=rare)
    assert kept.is_file() and len(first.frames) == len(plain.frames) == 4
    common = ix.commonness()
    assert common is not None and common.shape == ix.t.shape and 0 < common.min() < 1

    written = kept.stat().st_mtime_ns
    source.unlink()  # from here on only the kept looks can answer
    again = load_index(ix.video_id, tmp_path / "cache")
    assert again.allocate(4, shares=rare).frames == first.frames
    assert kept.stat().st_mtime_ns == written
    kept.write_bytes(b"damaged")
    with pytest.raises(MotusError):  # they would have to be read again, and the video is gone
        again.commonness()
