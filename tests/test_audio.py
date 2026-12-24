"""Audio signals: activity, change points on the shared timeline, robustness, streaming."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from motus import errors
from motus.audio import SR, AudioConfig, _Features, activity, change_points, read_audio
from tests import synth

Clip = Callable[[str], Path]


@pytest.fixture(scope="module")
def soundtrack(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("audio")
    return synth.encode_audio(root / "scene.m4a", synth.soundtrack())


def test_change_points_land_on_the_events(soundtrack: Path) -> None:
    a = read_audio(soundtrack)
    assert a is not None and a.codec == "aac" and a.sample_rate == 44100 and a.channels == 1
    assert [c.kind for c in a.change_points] == [k for k, _ in synth.SOUND_EVENTS]
    for c, (_, t) in zip(a.change_points, synth.SOUND_EVENTS, strict=True):
        assert c.t == pytest.approx(t, abs=0.03)
    (s0, e0), (s1, e1) = a.activity_intervals()
    assert s0 == pytest.approx(0.0, abs=0.03) and e0 == pytest.approx(4.0, abs=0.05)
    assert s1 == pytest.approx(6.0, abs=0.03) and e1 == pytest.approx(20.0, abs=0.05)
    assert a.duration_s == pytest.approx(20.0, abs=0.05) and not a.notes
    assert a.boundaries_s(("acoustic_change",)).tolist() == pytest.approx([10.0, 14.0], abs=0.03)


@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_times_share_the_video_timeline(tmp_path: Path, offset: float) -> None:
    # tone 0-3 s, silence 3-5 s, tone 5-8 s, delayed by ``offset`` against the video
    path = synth.encode(tmp_path / "av.mp4", synth.SPECS["h264_mp4"], audio_offset_s=offset)
    a = read_audio(path)
    assert a is not None
    assert [c.kind for c in a.change_points] == ["pause_end"]
    assert a.change_points[0].t == pytest.approx(5.0 + offset, abs=0.03)


def test_timestamp_gaps_become_silence(tmp_path: Path) -> None:
    t = np.arange(6 * 48000) / 48000
    tone = (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    path = synth.encode_audio(tmp_path / "gap.mka", tone, sample_rate=48000, gaps={3.0: 1.0})
    a = read_audio(path)
    assert a is not None
    assert [(c.kind, round(c.t, 1)) for c in a.change_points] == [("pause_end", 4.0)]
    assert a.duration_s == pytest.approx(7.0, abs=0.05)
    # two gaps within a second, less than the pieces the sound is handed over in
    two = synth.encode_audio(tmp_path / "two.mka", tone, sample_rate=48000, gaps={3.0: 1, 3.4: 1})
    b = read_audio(two)
    assert b is not None and b.duration_s == pytest.approx(8.0, abs=0.05)
    sounding = [(round(s, 1), round(e, 1)) for s, e in b.activity_intervals()]
    assert sounding == [(0.0, 3.0), (4.0, 4.4), (5.4, 8.0)]


def test_sound_that_goes_on_in_another_form(tmp_path: Path) -> None:
    """A film in stereo after the news in mono, as a recorded broadcast has them."""
    recorded = b""
    for k, (layout, rate) in enumerate((("mono", 48000), ("stereo", 44100))):
        part = tmp_path / f"{k}.ts"
        with av.open(str(part), "w") as out:
            s = out.add_stream("mp2", rate=rate)
            s.codec_context.layout = layout
            for i in range(0, 3 * rate, 1152):
                x = 6000 * np.sin(2 * np.pi * 330 * np.arange(i, i + 1152) / rate)
                both = np.repeat(x.astype(np.int16), k + 1)[None]
                frame = av.AudioFrame.from_ndarray(both, format="s16", layout=layout)
                frame.sample_rate, frame.pts = rate, 3 * k * rate + i
                frame.time_base = Fraction(1, rate)
                out.mux(s.encode(frame))
            out.mux(s.encode(None))
        recorded += part.read_bytes()
    (tmp_path / "all.ts").write_bytes(recorded)
    a = read_audio(tmp_path / "all.ts")
    assert a is not None and not a.notes
    assert a.duration_s == pytest.approx(6.0, abs=0.1)
    [(start, end)] = a.activity_intervals()
    assert end - start == pytest.approx(6.0, abs=0.1)


def test_steady_sound_and_silence_have_no_change_points(tmp_path: Path) -> None:
    t = np.arange(20 * 44100) / 44100
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    steady = read_audio(synth.encode_audio(tmp_path / "tone.m4a", tone))
    assert steady is not None and steady.change_points == [] and steady.active.all()
    quiet = read_audio(synth.encode_audio(tmp_path / "silence.m4a", np.zeros_like(tone)))
    assert quiet is not None and quiet.change_points == [] and not quiet.active.any()


def test_activity_hysteresis_and_minimum_durations() -> None:
    e = np.full(1000, -20.0, dtype=np.float32)  # 10 ms hops
    e[100:150] = -80.0  # 0.5 s dip: shorter than min_pause_s, so still sound
    e[300:400] = -80.0  # a 1 s pause
    e[400:420] = -62.0  # between the off and on thresholds: stays off
    e[600:610] = -62.0  # the same level during sound: stays on
    e[700:] = -80.0  # a final pause...
    e[800:805] = -20.0  # ...with a 50 ms blip: too short to count as sound
    act = activity(e)
    assert act[100:150].all() and act[600:610].all()
    assert not act[300:420].any() and act[420:700].all()
    assert not act[700:].any()
    cps = change_points(0.0, np.zeros(1000, np.float32), np.zeros((100, 40), np.float32), act)
    assert [c.kind for c in cps] == ["pause_end"]  # the final pause never ends: no point there
    assert cps[0].t == pytest.approx(4.2) and cps[0].strength == pytest.approx(1.2)


def test_features_do_not_depend_on_chunking() -> None:
    x = synth.soundtrack(sample_rate=SR, seconds=6.0)
    whole = _Features(block=1000)
    whole.push(x)
    whole.finish()
    pieces = _Features(block=20)
    rng = np.random.default_rng(0)
    i = 0
    while i < x.size:
        n = int(rng.integers(1, 3000))
        pieces.push(x[i : i + n])
        i += n
    pieces.finish()
    for a, b in zip(whole.arrays(), pieces.arrays(), strict=True):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def test_dedupe_prefers_pauses_then_strength(soundtrack: Path) -> None:
    a = read_audio(soundtrack, config=AudioConfig(dedupe_s=5.0))
    assert a is not None
    # the pause at 6 s outranks the change at 10 s; the change at 14 s outranks the click at 12 s
    got = [(c.kind, round(c.t)) for c in a.change_points]
    assert got == [("pause_end", 6), ("acoustic_change", 14)]


def test_no_audio_and_errors(clip: Clip, tmp_path: Path) -> None:
    assert read_audio(clip("h264_ts")) is None  # no audio stream
    with pytest.raises(errors.MotusError) as e:
        read_audio(tmp_path / "missing.mp4")
    assert e.value.code == "input_not_found"
    bad = tmp_path / "bad.m4a"
    bad.write_bytes(b"\x00" * 1000)
    with pytest.raises(errors.MotusError) as e:
        read_audio(bad)
    assert e.value.code == "unreadable_media"


def test_max_seconds(soundtrack: Path) -> None:
    a = read_audio(soundtrack, max_seconds=8.0)
    assert a is not None and a.duration_s == pytest.approx(8.0, abs=0.02)
    assert [c.kind for c in a.change_points] == ["pause_end"]
