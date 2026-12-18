from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import av
import pytest

from tests import synth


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
