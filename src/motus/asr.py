"""Speech recognition: the transcript of last resort.

Subtitles win when they exist (:mod:`motus.transcript`). Otherwise faster-whisper (Whisper
converted to CTranslate2) transcribes the soundtrack on the CPU with int8 weights. The audio goes
through the same PyAV decoding as the change-point signals (16 kHz mono, the container's start as
time zero), so cue times line up with frame times. Silero VAD, bundled with faster-whisper, skips
stretches without speech, where Whisper tends to invent text, and word timestamps tighten each
cue to the words actually spoken. Each cue is conditioned only on its own audio, not on the text
before it, so one misheard line cannot loop through the rest of the video.

faster-whisper comes with the ``asr`` extra. A model is one of its names ("tiny", "base", "small",
...), whose weights download into the Hugging Face cache on first use, or the path of a folder
holding a converted model (config.json, model.bin, tokenizer.json, vocabulary.txt), as in
``./mine``: a mere name never means a folder that happens to be there. With
``$MOTUS_WHISPER_DIR`` set, ``<dir>/whisper-<name>`` or ``<dir>/<name>`` is used instead of a
download when it exists.

An hour of sound is recognised at a time, so that a long video does not fill the memory.

Indexing never fails because of speech recognition: :func:`attempt` records what happened.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import av
import numpy as np
import numpy.typing as npt

from motus import errors
from motus.audio import SR, _decoded
from motus.media import check_codec, open_media
from motus.transcript import Cue, Transcript

F32 = npt.NDArray[np.float32]

DEFAULT_MODEL = "base"
OFF = frozenset({"", "none", "off"})
PIECE_S = 3600.0  # recognised at a time, up to
QUIET_S = 300.0  # the quietest second in the last this many


def wanted(model: str | None) -> bool:
    """Whether ``model`` asks for speech recognition ("none", "off" and "" do not)."""
    return model is not None and model.strip().lower() not in OFF


def available() -> bool:
    """Whether faster-whisper is installed."""
    return importlib.util.find_spec("faster_whisper") is not None


def is_path(model: str) -> bool:
    return "/" in model or os.sep in model


def local_model(model: str) -> Path | None:
    """The folder that holds ``model``, or None if there is none on this computer yet."""
    given = Path(model).expanduser().absolute()
    folders = [given] if is_path(model) else []
    if not folders and (root := os.environ.get("MOTUS_WHISPER_DIR")):
        home = Path(root).expanduser().absolute()
        folders = [home / f"whisper-{model}", home / model]
    return next((f for f in folders if (f / "model.bin").is_file()), None)


def _model(model: str) -> Path:
    """The folder that holds ``model``, after a download if need be."""
    if (found := local_model(model)) is not None:
        return found
    if is_path(model):
        raise errors.asr_failed(model, "there is no model.bin in that folder")
    from faster_whisper import available_models, download_model

    if model not in available_models():
        raise errors.asr_failed(model, "there is no Whisper model of that name")
    return Path(download_model(model)).absolute()


@functools.lru_cache(maxsize=2)
def _load(path: str, threads: int) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=threads)


def samples(path: str | Path, max_seconds: float | None = None) -> Iterator[tuple[float, F32]]:
    """(start time, 16 kHz mono float32 samples) of the first audio stream, in pieces of up to
    ``PIECE_S`` that end where it is quiet; nothing without one."""
    most = float("inf") if max_seconds is None else round(max_seconds * SR)
    size = round(PIECE_S * SR)
    with open_media(path) as container:
        if not container.streams.audio:
            return
        stream = container.streams.audio[0]
        check_codec(stream, path)
        origin = container.start_time / 1e6 if container.start_time is not None else 0.0
        blocks = _decoded(container, stream, origin, max_seconds)
        start, done, held = 0.0, 0, np.zeros(0, dtype=np.float32)
        more = True
        while more:
            parts, n = [held], held.size
            try:
                while n < size and (block := next(blocks, None)) is not None:
                    if done + n == 0:
                        start = block[0]
                    parts.append(block[1])
                    n += block[1].size
                more = n >= size
            except av.FFmpegError as e:
                if done + n == 0:
                    raise errors.unreadable(str(path), str(e)) from e
                more = False  # damaged from here on
            x = np.concatenate(parts)[: int(min(most - done, n))]
            cut = _pause(x) if more and x.size == n else x.size
            if cut:
                yield start + done / SR, x[:cut]
            done, held = done + cut, x[cut:].copy()
            more = more and done + held.size < most


def _pause(x: F32) -> int:
    """The middle of the quietest second towards the end of ``x``, as a place in it."""
    seconds = min(round(QUIET_S), x.size // SR)
    tail = x[x.size - seconds * SR :].reshape(seconds, SR)
    loud = np.array([np.dot(s, s) for s in tail])
    return x.size - tail.size + int(np.argmin(loud)) * SR + SR // 2


def transcribe(
    path: str | Path,
    model: str = DEFAULT_MODEL,
    *,
    language: str | None = None,
    threads: int = 0,
    max_seconds: float | None = None,
) -> Transcript | None:
    """Transcribe the first audio stream of ``path``; None when it has no audio stream.

    ``language`` (an ISO code such as "en") skips detection. ``threads`` = 0 keeps
    CTranslate2's default. Raises :class:`~motus.errors.MotusError` when faster-whisper is
    missing or fails.
    """
    if not available():
        raise errors.asr_unavailable()
    cues: list[Cue] = []
    first: Any = None  # what the first piece says of the language
    folder = ""
    try:
        for t0, x in samples(path, max_seconds):
            folder = folder or str(_model(model))
            segments, info = _load(folder, threads).transcribe(
                x,
                language=language if first is None else first.language,
                vad_filter=True,
                word_timestamps=True,
                condition_on_previous_text=False,
            )
            first = first or info
            cues += _cues(segments, t0)
    except errors.MotusError:
        raise
    except Exception as e:  # CTranslate2, ONNX Runtime and the Hub raise many kinds
        raise errors.asr_failed(model, f"{type(e).__name__}: {e}") from e
    if first is None:
        return None
    notes: tuple[str, ...] = ()
    if language is None:
        notes = (f"language detected: {first.language} (p={first.language_probability:.2f})",)
    return Transcript(tuple(cues), "asr", f"whisper:{model}", str(first.language), notes)


def _cues(segments: Iterable[Any], t0: float) -> Iterator[Cue]:
    for s in segments:  # a generator: the decoding happens here
        text = str(s.text).strip()
        if not text:
            continue
        words = [w for w in (s.words or []) if str(w.word).strip()]
        a, b = (words[0].start, words[-1].end) if words else (s.start, s.end)
        yield Cue(round(t0 + float(a), 3), round(t0 + max(float(a), float(b)), 3), text)


def attempt(path: str | Path, model: str) -> tuple[Transcript | None, dict[str, Any]]:
    """:func:`transcribe`, with the outcome recorded instead of raised: indexing goes on without
    a transcript when speech recognition is missing or fails."""
    start = time.perf_counter()
    try:
        tr = transcribe(path, model)
    except errors.MotusError as e:
        status = "unavailable" if e.code == "asr_unavailable" else "failed"
        return None, {"model": model, "status": status, "error": e.message, "hint": e.hint}
    seconds = round(time.perf_counter() - start, 3)
    if tr is None:
        return None, {"model": model, "status": "no audio"}
    return tr, {"model": model, "status": "ok", "cues": len(tr.cues), "seconds": seconds}
