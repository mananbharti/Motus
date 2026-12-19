"""Tier 1 statistics on synthetic clips with known motion (layout in tests/synth.py)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import av
import av.sidedata.sidedata as sd
import numpy as np
import pytest
from av.sidedata.encparams import VideoEncParams

from motus import codecs, errors, motion
from motus.bitstream import FrameType
from motus.motion import MotionStats, align, mean_qp, read_tier1
from motus.novelty import NoveltyWeights, tier1_novelty
from motus.packets import read_tier0
from tests import synth

Clip = Callable[[str], Path]


@pytest.fixture(scope="module")
def h264(clip: Clip) -> MotionStats:
    return read_tier1(clip("h264_mp4"))


def _median(
    m: MotionStats, values: np.ndarray, lo: float, hi: float, types: tuple[int, ...]
) -> float:
    sel = (m.t > lo) & (m.t < hi) & np.isin(m.ftype, types)
    return float(np.nanmedian(values[sel]))


PB = (FrameType.P, FrameType.B)


def test_every_frame_once_with_vectors_and_qp(h264: MotionStats) -> None:
    assert h264.n == synth.FPS * synth.SECONDS and h264.error is None
    assert h264.has_motion_vectors and h264.has_qp
    intra = h264.ftype == FrameType.I
    assert intra.any() and np.isnan(h264.mv_mean[intra]).all()  # NaN, never a fake 0
    assert np.isfinite(h264.mv_mean[~intra]).all()
    q = h264.qp[np.isfinite(h264.qp)]
    assert q.size == h264.n and ((q >= 0) & (q <= 51)).all()


def test_static_pan_and_local_motion(h264: MotionStats) -> None:
    # static texture: nothing moves
    assert _median(h264, h264.mv_mean, 0.3, 2.9, PB) < 0.1
    assert _median(h264, h264.mv_zero, 0.3, 2.9, PB) > 0.95
    # 2 px/frame pan: B-frames reference the adjacent frame, P-frames reach back three frames
    assert 1.8 < _median(h264, h264.mv_mean, 3.2, 4.8, (FrameType.B,)) < 2.2
    assert 5.5 < _median(h264, h264.mv_mean, 3.2, 4.8, (FrameType.P,)) < 6.5
    # a pan is uniform: small spread relative to its magnitude
    pan_spread = _median(h264, h264.mv_spread, 3.2, 4.8, PB)
    assert pan_spread < 0.5 * _median(h264, h264.mv_mean, 3.2, 4.8, PB)
    # a small object moving in a static shot: tiny mean, visible spread
    assert _median(h264, h264.mv_mean, 6.05, 6.45, PB) < 0.5
    assert _median(h264, h264.mv_spread, 6.05, 6.45, PB) > 0.3
    assert _median(h264, h264.mv_spread, 6.6, 7.9, PB) < 0.05


FIELDS = ("t", "pts", "ftype", "mv_mean", "mv_p95", "mv_zero", "mv_spread", "qp")


def _same(a: MotionStats, b: MotionStats) -> None:
    for name in FIELDS:
        assert np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True), name


def test_skipping_deblock_changes_no_statistic(clip: Clip, h264: MotionStats) -> None:
    _same(read_tier1(clip("h264_mp4"), skip_deblock=False), h264)


@pytest.mark.parametrize("key", ["h264_mp4", "h264_ts", "mpeg4_mp4"])
def test_chunked_decode_equals_one_sequential_pass(clip: Clip, key: str) -> None:
    # Keyframes every 2 s in the 8 s clip: four chunks decoded concurrently must reproduce a
    # single-threaded pass exactly, B-frames included (frame threading does not; see motion.py).
    chunked = read_tier1(clip(key), workers=4)
    assert chunked.chunks == 4 and chunked.fallback is None
    _same(chunked, read_tier1(clip(key), workers=1))


def test_bad_join_falls_back_to_one_pass(clip: Clip, monkeypatch: pytest.MonkeyPatch) -> None:
    real = motion._decode

    def shifted(path: Path, chunk: motion._Chunk, *args: object) -> motion._Decoded:
        out = real(path, chunk, *args)  # type: ignore[arg-type]
        if chunk.start_pts is not None:  # pretend each later chunk lost its first frame
            return motion._Decoded(out.rows[1:], out.error, out.width, out.height, out.codec)
        return out

    monkeypatch.setattr(motion, "_decode", shifted)
    m = read_tier1(clip("h264_mp4"), workers=4)
    assert m.chunks == 1 and m.fallback is not None and "began at pts" in m.fallback
    assert m.n == synth.FPS * synth.SECONDS


def test_mean_qp_matches_pyav_qp_map(clip: Clip) -> None:
    with av.open(str(clip("h264_mp4"))) as c:
        st = c.streams.video[0]
        st.codec_context.options = {"export_side_data": "venc_params"}
        for checked, frame in enumerate(c.decode(st), 1):
            params = frame.side_data.get(sd.Type.VIDEO_ENC_PARAMS)
            assert isinstance(params, VideoEncParams)
            assert mean_qp(params) == pytest.approx(float(params.qp_map().mean()), abs=1e-9)
            if checked == 30:
                break


@pytest.mark.parametrize("key", ["h264_mp4", "mpeg4_mp4", "hevc_mp4", "vp9_webm", "av1_mp4"])
def test_signals_match_the_codec_table(clip: Clip, key: str) -> None:
    m = read_tier1(clip(key))
    table = codecs.static(m.codec)
    assert m.n == synth.FPS * synth.SECONDS
    assert (m.has_motion_vectors, m.has_qp) == (table.motion_vectors, table.qp)


@pytest.mark.parametrize("key", ["h264_mp4", "h264_ts"])
def test_align_matches_every_packet(clip: Clip, key: str) -> None:
    path = clip(key)
    packets = read_tier0(path, audio=False).video
    aligned = align(packets, read_tier1(path))
    assert aligned.matched == packets.n
    intra = packets.ftype == FrameType.I
    assert np.isfinite(aligned.mv_mean[~intra]).all() and np.isnan(aligned.mv_mean[intra]).all()


def test_tier1_novelty_ranks_motion_above_static(clip: Clip) -> None:
    path = clip("h264_mp4")
    packets = read_tier0(path, audio=False).video
    aligned = align(packets, read_tier1(path))
    t, inter = packets.t, packets.ftype != FrameType.I

    def mean_in(nov: np.ndarray, lo: float, hi: float) -> float:
        return float(nov[(t > lo) & (t < hi) & inter].mean())

    nov = tier1_novelty(packets, aligned, mode="per_type")
    assert mean_in(nov, 3.2, 4.8) > mean_in(nov, 0.3, 2.9) + 1.0  # pan above static
    # local motion only registers once the spread term is switched on
    spread = tier1_novelty(packets, aligned, "per_type", NoveltyWeights(mv_spread=1.0))
    assert mean_in(spread, 6.05, 6.45) > mean_in(spread, 6.6, 7.9) + 1.0


def test_max_seconds_and_errors(clip: Clip, tmp_path: Path) -> None:
    m = read_tier1(clip("h264_mp4"), max_seconds=2.0)
    assert m.n > 0 and m.t.max() <= 2.0
    with pytest.raises(errors.MotusError) as e:
        read_tier1(tmp_path / "missing.mp4")
    assert e.value.code == "input_not_found"
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video" * 100)
    with pytest.raises(errors.MotusError) as e:
        read_tier1(bad)
    assert e.value.code == "unreadable_media"
