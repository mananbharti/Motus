from __future__ import annotations

import numpy as np
import pytest

from motus.bitstream import FrameType
from motus.novelty import NoveltyWeights, bytes_signal, novelty, robust_z, tier0_novelty
from motus.packets import read_tier0
from tests import synth

# ------------------------------------------------------------------- Tier 0


def test_tier0_counts_and_order(clip) -> None:  # type: ignore[no-untyped-def]
    r = read_tier0(clip("h264_mp4"))
    v = r.video
    assert v.n == synth.FPS * synth.SECONDS
    assert np.all(np.diff(v.t) > 0), "presentation order, strictly increasing"
    assert v.t[0] == pytest.approx(0.0, abs=1 / synth.FPS)
    assert v.duration_s == pytest.approx(synth.SECONDS, abs=0.05)
    keys = np.flatnonzero(v.key)
    assert list(keys) == list(range(0, v.n, 48)), "fixed 2 s GOP"
    assert np.all(v.ftype[v.key] == FrameType.I)
    assert v.type_counts()["UNKNOWN"] == 0
    assert r.audio is not None and r.audio.codec == "aac"
    assert r.audio.t[-1] == pytest.approx(synth.SECONDS, abs=0.1)


def test_tier0_max_seconds(clip) -> None:  # type: ignore[no-untyped-def]
    v = read_tier0(clip("h264_mp4"), audio=False, max_seconds=2.0).video
    assert v.t.max() <= 2.0 + 1e-9
    assert v.n < synth.FPS * synth.SECONDS


def test_tier0_annexb_stream(clip) -> None:  # type: ignore[no-untyped-def]
    v = read_tier0(clip("h264_ts"), audio=False).video
    assert v.n == synth.FPS * synth.SECONDS
    assert v.type_counts()["UNKNOWN"] == 0


# ------------------------------------------------------------------ novelty


def test_robust_z_properties() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    z = robust_z(x)
    assert z[2] == pytest.approx(0.0)
    assert z[-1] > 10, "outlier stands out instead of flattening the rest"
    assert np.allclose(robust_z(x * 7 + 3), z), "invariant to affine rescaling"
    assert np.all(robust_z(np.full(6, 5.0)) == 0)
    with_nan = robust_z(np.array([1.0, np.nan, 3.0]))
    assert np.isnan(with_nan[1]) and not np.isnan(with_nan[0])


def test_missing_signals_renormalise_weights() -> None:
    n = 5
    b = np.ones(n)
    w = NoveltyWeights(mv_mean=1.0, mv_p95=1.0, log_bytes=1.0, boundary=1.0)
    only_bytes = novelty(bytes_z=b, boundary=None, weights=w)
    assert np.allclose(only_bytes, 4.0), "one present signal carries the full weight total"
    both = novelty(bytes_z=b, boundary=np.ones(n, dtype=bool), weights=w)
    assert np.allclose(both, 4.0)
    with pytest.raises(ValueError):
        novelty(bytes_z=None, boundary=None)
    with pytest.raises(ValueError):
        novelty(bytes_z=np.ones(3), boundary=np.ones(4, dtype=bool))


def _rank_of(times: np.ndarray, scores: np.ndarray, t: float) -> int:
    order = np.argsort(-scores, kind="stable")
    frame = int(np.argmin(np.abs(times - t)))
    return int(np.flatnonzero(order == frame)[0])


def test_per_type_bytes_find_scene_cuts(clip) -> None:  # type: ignore[no-untyped-def]
    v = read_tier0(clip("h264_mp4"), audio=False).video
    z = bytes_signal(v, "per_type")
    for cut in synth.CUTS_S:
        assert _rank_of(v.t, z, cut) < 3, f"cut at {cut}s should be a top-3 byte outlier"


def test_tier0_novelty_modes_run(clip) -> None:  # type: ignore[no-untyped-def]
    v = read_tier0(clip("vp9_webm"), audio=False).video
    for mode in ("raw", "per_type", "per_type_detrended"):
        nov = tier0_novelty(v, mode=mode)  # type: ignore[arg-type]
        assert nov.shape == (v.n,) and np.isfinite(nov).all()


def _packets(t: list[float], size: list[int], ftype: list[int]):  # type: ignore[no-untyped-def]
    from fractions import Fraction

    from motus.packets import VideoPackets

    n = len(t)
    return VideoPackets(
        t=np.asarray(t, dtype=np.float64),
        pts=np.arange(n, dtype=np.int64),
        size=np.asarray(size, dtype=np.int64),
        key=np.asarray([f == FrameType.I for f in ftype]),
        ftype=np.asarray(ftype, dtype=np.int8),
        hidden=np.zeros(n, dtype=bool),
        time_base=Fraction(1, 1),
        codec="h264",
        fps=1.0,
    )


def test_spatial_detail_follows_the_shot_intra_cost() -> None:
    from motus.novelty import spatial_detail

    i, p = int(FrameType.I), int(FrameType.P)
    pk = _packets([0, 1, 2, 3, 4, 5], [9000, 300, 200, 2000, 100, 100], [p, i, p, i, p, p])
    sd = spatial_detail(pk)
    # frames take the latest I-frame at or before them; the first frame, the first I-frame
    assert sd.tolist() == [300, 300, 300, 2000, 2000, 2000]
    qp = np.asarray([np.nan, 30.0, 31.0, 24.0, 25.0, 25.0])
    scaled = spatial_detail(pk, qp)
    assert scaled[1] == pytest.approx(300 * 2**5) and scaled[3] == pytest.approx(2000 * 2**4)
    partial = qp.copy()
    partial[3] = np.nan  # one I-frame without QP: sizes are left unscaled rather than mixed
    assert spatial_detail(pk, partial).tolist() == sd.tolist()
    none = _packets([0, 1], [10, 10], [p, p])
    assert np.isnan(spatial_detail(none)).all()
