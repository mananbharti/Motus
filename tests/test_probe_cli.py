from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from motus.cli import main
from motus.codecs import detect, static
from motus.errors import MotusError
from motus.probe import probe
from tests import synth


def test_probe_reads_headers(clip) -> None:  # type: ignore[no-untyped-def]
    info = probe(clip("h264_mp4"))
    assert info.video.codec == "h264"
    assert (info.video.width, info.video.height) == (synth.W, synth.H)
    assert info.video.fps == pytest.approx(synth.FPS)
    assert info.duration_s == pytest.approx(synth.SECONDS, abs=0.1)
    assert info.audio is not None and info.audio.codec == "aac"
    assert info.audio.sample_rate == 48000 and info.audio.channels == 1
    assert info.capabilities.motion_vectors and not info.notes


def test_probe_notes_reduced_signal(clip) -> None:  # type: ignore[no-untyped-def]
    info = probe(clip("vp9_webm"))
    assert not info.capabilities.motion_vectors
    assert any("Tier 0" in n for n in info.notes)


def test_probe_errors(tmp_path: Path) -> None:
    with pytest.raises(MotusError) as e:
        probe(tmp_path / "missing.mp4")
    assert e.value.code == "input_not_found"
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video at all" * 100)
    with pytest.raises(MotusError) as e:
        probe(junk)
    assert e.value.code == "unreadable_media"
    audio_only = tmp_path / "tone.m4a"
    with av.open(str(audio_only), "w") as out:
        s = out.add_stream("aac", rate=48000)
        s.codec_context.layout = "mono"
        n = s.codec_context.frame_size or 1024
        for k in range(10):
            f = av.AudioFrame.from_ndarray(
                np.zeros((1, n), np.float32), format="fltp", layout="mono"
            )
            f.sample_rate, f.pts, f.time_base = 48000, k * n, Fraction(1, 48000)
            out.mux(s.encode(f))
        out.mux(s.encode(None))
    with pytest.raises(MotusError) as e:
        probe(audio_only)
    assert e.value.code == "no_video_stream"


# Measured FFmpeg behaviour (PyAV 19.1): which decoders export motion vectors and QP.
DETECT = {
    "h264_mp4": (True, True),
    "mpeg4_mp4": (True, True),
    "hevc_mp4": (False, False),
    "vp9_webm": (False, True),
    "av1_mp4": (False, False),
}


@pytest.mark.parametrize("key", sorted(DETECT))
def test_capability_detection(clip, key: str) -> None:  # type: ignore[no-untyped-def]
    caps = detect(clip(key))
    assert (caps.motion_vectors, caps.qp) == DETECT[key]
    assert caps.measured and caps.frame_types
    st = static(caps.codec)
    assert (st.motion_vectors, st.qp) == (caps.motion_vectors, caps.qp), "static table agrees"


def test_cli_tier0_and_errors(clip, capsys: pytest.CaptureFixture[str]) -> None:  # type: ignore[no-untyped-def]
    assert main(["tier0", str(clip("h264_mp4")), "--mode", "per_type"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["frames"] == synth.FPS * synth.SECONDS and out["codec"] == "h264"
    assert main(["probe", "/nonexistent/clip.mp4"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "input_not_found"


def test_cli_tier1(clip, capsys: pytest.CaptureFixture[str]) -> None:  # type: ignore[no-untyped-def]
    assert main(["tier1", str(clip("h264_mp4")), "--mode", "per_type", "--top", "5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["motion_vectors"] and out["qp"] and out["chunks"] == 4 and not out["notes"]
    assert len(out["top_novelty_s"]) == 5
    assert main(["tier1", str(clip("hevc_mp4"))]) == 0
    out = json.loads(capsys.readouterr().out)
    assert not out["motion_vectors"] and "no motion vectors" in out["notes"][0]


def test_cli_frames(clip, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:  # type: ignore[no-untyped-def]
    out_dir = tmp_path / "frames"
    args = ["frames", str(clip("h264_mp4")), "--budget", "6", "--out", str(out_dir)]
    args += ["--whisper-model", "none"]  # the default asks for speech recognition
    assert main([*args, "--side", "160"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["signal_tier"] == 0 and [f["tier"] for f in out["frames"]] == [160] * 6

    segments = ["--picker", "segments"]  # the master doc's allocator, with motion vectors
    assert main([*args, *segments]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["signal_tier"] == 1 and len(out["frames"]) == 6 and not out["notes"]
    assert all(Path(f["path"]).is_file() for f in out["frames"])
    assert json.loads((out_dir / "manifest.json").read_text())["allocated"] == 6
    assert {"tier0", "tier1", "allocate", "extract", "total"} <= set(out["timings_s"])
    assert main(["frames", str(clip("vp9_webm")), "--budget", "4", *segments]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["signal_tier"] == 0 and "packet statistics only" in out["notes"][0]


def test_cli_index_and_overview(clip, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:  # type: ignore[no-untyped-def]
    cache = str(tmp_path / "cache")
    assert main(["index", str(clip("h264_mp4")), "--cache", cache]) == 0
    facts = json.loads(capsys.readouterr().out)
    assert len(facts["video_id"]) == 16 and facts["detail"] == "fast"
    assert main(["overview", facts["video_id"], "--cache", cache, "--rows", "3"]) == 0
    ov = json.loads(capsys.readouterr().out)
    assert ov["video_id"] == facts["video_id"] and len(ov["segments"]) <= 3
    assert main(["overview", "0123456789abcdef", "--cache", cache]) == 2
