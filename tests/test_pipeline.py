"""End to end on synthetic clips: picture, sound and transcript fused into one allocation."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from motus.cli import main
from motus.pipeline import frames_for, select

Clip = Callable[[str], Path]

SUBS = """1
00:00:00,200 --> 00:00:01,400
we are boiling pasta in salted water

2
00:00:01,500 --> 00:00:02,900
then the tomato sauce with garlic and basil

3
00:00:05,200 --> 00:00:06,500
now the engine: remove the spark plug

4
00:00:06,600 --> 00:00:07,900
check the spark plug gap with a feeler gauge
"""


@pytest.fixture
def subtitled(clip: Clip, tmp_path: Path) -> Path:
    video = tmp_path / "lesson.mp4"
    shutil.copy(clip("h264_mp4"), video)
    (tmp_path / "lesson.srt").write_text(SUBS)
    return video


def test_audio_boundaries_reach_the_allocator(clip: Clip) -> None:
    sel = select(clip("h264_mp4"), 6)
    assert sel.audio is not None and sel.transcript is None
    assert [(c.kind, round(c.t, 1)) for c in sel.change_points] == [("pause_end", 5.0)]
    assert {"tier0", "tier1", "audio", "transcript", "allocate"} <= set(sel.timings_s)
    assert len(sel.allocation.frames) == 6 and not sel.notes
    quiet = select(clip("h264_mp4"), 6, audio=False)
    assert quiet.audio is None and quiet.change_points == []


def test_query_moves_frames_to_the_matching_speech(subtitled: Path) -> None:
    # more frames than segments, so water-filling (not the floor of one each) decides
    base = select(subtitled, 12)
    assert base.transcript is not None and base.transcript.source == "sidecar"
    asked = select(subtitled, 12, query="How is the spark plug checked?", query_weight=4.0)

    def late(sel: object) -> int:
        return sum(1 for f in sel.allocation.frames if f.t >= 5.0)  # type: ignore[attr-defined]

    assert late(asked) > late(base)
    assert sum(s.frames for s in asked.allocation.segments) == 12


def test_query_without_transcript_is_reported(clip: Clip) -> None:
    sel = select(clip("h264_mp4"), 4, query="anything")
    assert any("no transcript" in n for n in sel.notes)


def test_frames_follow_the_allocation(clip: Clip) -> None:
    sel = select(clip("h264_mp4"), 5)
    images = frames_for(sel)
    assert [round(i.t, 6) for i in images] == [round(f.t, 6) for f in sel.allocation.frames]
    assert "extract" in sel.timings_s


def test_cli_frames_with_query(subtitled: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["frames", str(subtitled), "--budget", "5", "--query", "spark plug"]
    assert main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["transcript"] == {
        "source": "sidecar",
        "origin": str(subtitled.with_suffix(".srt")),
        "language": None,
        "cues": 4,
    }
    assert out["asr"] is None  # subtitles were found, so speech recognition never ran
    assert out["audio"]["codec"] == "aac" and out["change_points"][0][1] == "pause_end"
    assert len(out["frames"]) == 5 and np.isfinite([f["t"] for f in out["frames"]]).all()
