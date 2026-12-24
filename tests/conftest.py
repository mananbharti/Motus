from __future__ import annotations

import importlib.machinery
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import av
import pytest

from tests import synth
from tests.fakes import FakeWhisper, script


def _available(codec: str) -> bool:
    try:
        av.Codec(codec, "w")
    except Exception:
        return False
    return True


@pytest.fixture(scope="session")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Path]:
    """Encode (once per session) and return the synthetic clip for a ``synth.SPECS`` key."""
    root = tmp_path_factory.mktemp("clips")
    made: dict[str, Path] = {}

    def get(key: str) -> Path:
        spec = synth.SPECS[key]
        if not _available(spec.codec):
            pytest.skip(f"encoder {spec.codec} not available in this PyAV build")
        if key not in made:
            made[key] = synth.encode(root / f"{key}{spec.suffix}", spec)
        return made[key]

    return get


@pytest.fixture(autouse=True)
def _no_whisper_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never fetch Whisper weights: once the asr extra is installed, a model name that is
    not already cached fails at once instead of downloading."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("MOTUS_WHISPER_DIR", "")  # empty means unset, and is restored after


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[FakeWhisper]]:
    """faster-whisper replaced by :class:`tests.fakes.FakeWhisper` for one test."""
    from motus import asr

    mod = types.ModuleType("faster_whisper")
    mod.__spec__ = importlib.machinery.ModuleSpec("faster_whisper", None)
    mod.WhisperModel = FakeWhisper  # type: ignore[attr-defined]
    mod.available_models = lambda: ["tiny", "base", "small"]  # type: ignore[attr-defined]
    mod.download_model = "/hub/{}".format  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    FakeWhisper.loads, FakeWhisper.calls, FakeWhisper.fail = [], [], None
    FakeWhisper.script = script()
    asr._load.cache_clear()
    yield FakeWhisper
    asr._load.cache_clear()
