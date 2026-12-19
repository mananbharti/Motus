"""A stand-in for faster-whisper: records how it is built and called, replays a script."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np


@dataclass
class Word:
    start: float
    end: float
    word: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Info:
    language: str = "en"
    language_probability: float = 0.97


class FakeWhisper:
    """Records how it was built and called; replays ``script``."""

    loads: ClassVar[list[tuple[Any, ...]]] = []
    calls: ClassVar[list[tuple[np.ndarray, dict[str, Any]]]] = []
    script: ClassVar[list[Segment]] = []
    fail: ClassVar[Exception | None] = None

    def __init__(self, path: str, device: str, compute_type: str, cpu_threads: int) -> None:
        FakeWhisper.loads.append((path, device, compute_type, cpu_threads))
        if FakeWhisper.fail is not None:
            raise FakeWhisper.fail

    def transcribe(self, audio: np.ndarray, **kw: Any) -> tuple[Iterator[Segment], Info]:
        FakeWhisper.calls.append((audio, kw))
        return iter(FakeWhisper.script), Info()


def script() -> list[Segment]:
    return [
        Segment(
            0.0,
            3.0,
            " Pour the water slowly.",
            [Word(0.4, 0.8, " Pour"), Word(2.0, 2.6, " slowly.")],
        ),
        Segment(3.0, 4.0, "  ", []),  # nothing said: dropped
        Segment(5.0, 6.5, " Then wait.", []),  # no word times: the segment's own
    ]
