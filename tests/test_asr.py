"""Speech recognition glue, against a stand-in for faster-whisper; one test uses the real model
when it is installed and on disk."""

from __future__ import annotations

import importlib.util
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from motus import asr
from motus.index import index_video, load_index
from motus.pipeline import analyse
from motus.server import _index_facts
from tests import synth
from tests.fakes import FakeWhisper

Clip = Callable[[str], Path]
REPO = Path(__file__).resolve().parents[1]
SRT = "1\n00:00:00,500 --> 00:00:02,000\nThe kettle is on.\n\n"


def test_wanted_and_model_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert asr.wanted("base") and asr.wanted("small")
    assert not any(asr.wanted(x) for x in (None, "", "none", "Off", " NONE "))
    models = tmp_path / "models"
    for name in ("whisper-base", "small"):
        (models / name).mkdir(parents=True)
        (models / name / "model.bin").write_bytes(b"")
    assert asr.local_model(str(models / "small")) == models / "small"
    assert asr.local_model(str(models)) is None  # a folder without a model
    monkeypatch.chdir(models)
    assert asr.local_model("small") is None  # a name is not a folder that happens to be here
    assert asr.local_model("./small") == models / "small"
    monkeypatch.setenv("MOTUS_WHISPER_DIR", str(models))
    assert asr.local_model("base") == models / "whisper-base"
    assert asr.local_model("small") == models / "small"
    assert asr.local_model("medium") is None  # nothing there yet: downloaded


@pytest.mark.parametrize("model", ["somebody/whisper-base", "./models", "basse"])
def test_only_whisper_models_are_loaded(whisper: type[FakeWhisper], clip: Clip, model: str) -> None:
    tr, status = asr.attempt(clip("h264_mp4"), model)
    assert tr is None and status["status"] == "failed" and whisper.loads == []


def test_cues_follow_the_words_on_the_container_clock(
    whisper: type[FakeWhisper], tmp_path: Path
) -> None:
    offset = 1.5  # the soundtrack starts 1.5 s into the file
    video = synth.encode(tmp_path / "late.mp4", synth.SPECS["h264_mp4"], audio_offset_s=offset)
    ((start, x),) = asr.samples(video)
    assert start == pytest.approx(offset, abs=0.03) and x.dtype == np.float32
    tr = asr.transcribe(video, "base")
    assert tr is not None and tr.source == "asr" and tr.origin == "whisper:base"
    assert tr.language == "en" and tr.notes == ("language detected: en (p=0.97)",)
    # cue times are rounded to the millisecond on the file's clock
    assert [(round(c.t0 - start, 2), round(c.t1 - start, 2), c.text) for c in tr.cues] == [
        (0.4, 2.6, "Pour the water slowly."),  # tightened to the words
        (5.0, 6.5, "Then wait."),
    ]
    ((audio, kw),) = whisper.calls
    assert audio.size == pytest.approx(synth.SECONDS * asr.SR, rel=0.02)  # all of the track
    assert kw == {
        "language": None,
        "vad_filter": True,
        "word_timestamps": True,
        "condition_on_previous_text": False,
    }
    assert whisper.loads == [(str(Path("/hub/base").absolute()), "cpu", "int8", 0)]
    asr.transcribe(video, "base", language="en")
    assert len(whisper.loads) == 1  # the model is loaded once per process


def test_failures_are_recorded_not_raised(
    whisper: type[FakeWhisper], clip: Clip, monkeypatch: pytest.MonkeyPatch
) -> None:
    whisper.fail = RuntimeError("model.bin is truncated")
    tr, status = asr.attempt(clip("h264_mp4"), "base")
    assert tr is None and status["status"] == "failed" and status["model"] == "base"
    assert "RuntimeError: model.bin is truncated" in status["error"]
    tr, status = asr.attempt(clip("h264_ts"), "base")  # no audio stream: nothing to try
    assert tr is None and status == {"model": "base", "status": "no audio"}
    monkeypatch.setattr(asr, "available", lambda: False)
    tr, status = asr.attempt(clip("h264_mp4"), "base")
    assert status["status"] == "unavailable" and "asr]" in status["hint"]


def test_subtitles_come_before_speech_recognition(
    whisper: type[FakeWhisper], clip: Clip, tmp_path: Path
) -> None:
    video = tmp_path / "subbed.mp4"
    shutil.copy(clip("h264_mp4"), video)
    (tmp_path / "subbed.srt").write_text(SRT)
    a = analyse(video, detail="fast", asr="base")
    assert a.transcript is not None and a.transcript.source == "sidecar"
    assert a.asr is None and whisper.calls == []


def test_index_transcribes_once_and_yields_to_later_subtitles(
    whisper: type[FakeWhisper], clip: Clip, tmp_path: Path
) -> None:
    video, cache = tmp_path / "talk.mp4", tmp_path / "cache"
    shutil.copy(clip("h264_mp4"), video)
    ix = index_video(video, cache=cache, asr="base")
    assert ix.transcript is not None and ix.transcript.origin == "whisper:base"
    assert ix.meta["asr"]["status"] == "ok" and ix.meta["asr"]["cues"] == 2
    assert "asr" in ix.meta["timings_s"] and len(whisper.calls) == 1
    facts = _index_facts(ix)["transcript"]
    assert facts == {
        "status": "ready",
        "source": "asr",
        "cues": 2,
        "language": "en",
        "model": "base",
    }

    assert index_video(video, cache=cache, asr="base").transcript == ix.transcript
    assert index_video(video, cache=cache).transcript == ix.transcript  # kept when not asked
    assert load_index(ix.video_id, cache).transcript == ix.transcript
    assert len(whisper.calls) == 1  # all from the cache

    small = index_video(video, cache=cache, asr="small")  # another model: transcribed again
    assert small.transcript is not None and small.transcript.origin == "whisper:small"
    assert len(whisper.calls) == 2
    full = index_video(video, cache=cache, detail="full", asr="small")
    assert full.detail == "full" and full.transcript == small.transcript
    assert full.meta["asr"]["model"] == "small" and len(whisper.calls) == 2  # kept, not redone

    (tmp_path / "talk.srt").write_text(SRT)
    subbed = index_video(video, cache=cache, asr="small")
    assert subbed.transcript is not None and subbed.transcript.source == "sidecar"
    assert len(whisper.calls) == 2


def test_index_records_why_there_is_no_transcript(
    whisper: type[FakeWhisper], clip: Clip, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    silent = index_video(clip("h264_ts"), cache=tmp_path / "a", asr="base")
    assert silent.transcript is None and silent.meta["asr"]["status"] == "no audio"
    assert "no audio track" in _index_facts(silent)["transcript"]["why"]
    plain = index_video(clip("h264_mp4"), cache=tmp_path / "b")
    assert plain.meta["asr"] is None
    assert "not asked for" in _index_facts(plain)["transcript"]["why"]
    monkeypatch.setattr(asr, "available", lambda: False)
    later = index_video(clip("h264_mp4"), cache=tmp_path / "b", asr="base")
    assert later.transcript is None and later.meta["asr"]["status"] == "unavailable"
    why = _index_facts(later)["transcript"]["why"]
    assert "not installed" in why and "[asr]" in why
    monkeypatch.setattr(asr, "available", lambda: True)  # installed since: tried again
    again = index_video(clip("h264_mp4"), cache=tmp_path / "b", asr="base")
    assert again.transcript is not None and again.meta["asr"]["status"] == "ok"


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z']+", text.lower()) if len(w) > 3}


@pytest.mark.skipif(importlib.util.find_spec("faster_whisper") is None, reason="asr extra absent")
def test_real_whisper_agrees_with_subtitles() -> None:
    from motus.transcript import read_subtitle_file

    model = REPO / "models" / "whisper-base"
    subs = {p.stem: p for p in (REPO / "data" / "videomme" / "subtitles").rglob("*.srt")}
    videos = sorted((REPO / "data" / "videomme" / "videos").glob("*.mp4"))
    pairs = [(v, subs[v.stem]) for v in videos if v.stem in subs]
    spoken = [  # some videos open with music, some speak another language
        (v, said)
        for v, srt in pairs
        if len(said := _words(read_subtitle_file(srt).text(0, 60))) >= 40
        and {"that", "this", "with", "have", "they"} & said
    ]
    if not (model / "model.bin").is_file() or not spoken:
        pytest.skip("needs models/whisper-base and a Video-MME video with English speech")
    video, said = spoken[0]
    tr = asr.transcribe(video, str(model), max_seconds=60)
    assert tr is not None and tr.cues and tr.language == "en"
    heard = _words(tr.text())
    assert len(said & heard) / len(said) >= 0.7  # most subtitle words are recognised
