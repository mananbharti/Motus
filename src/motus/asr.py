"""Speech recognition: the transcript of last resort (master doc 5.4).

Subtitles win when they exist (:mod:`motus.transcript`). Otherwise faster-whisper (Whisper
converted to CTranslate2) transcribes the soundtrack on the CPU with int8 weights. The audio goes
through the same PyAV decoding as the change-point signals (16 kHz mono, the container's start as
time zero), so cue times line up with frame times. Silero VAD, bundled with faster-whisper, skips
stretches without speech, where Whisper tends to invent text, and word timestamps tighten each
cue to the words actually spoken. Each cue is conditioned only on its own audio, not on the text
before it, so one misheard line cannot loop through the rest of the video.

faster-whisper comes with the ``asr`` extra. A model is a name ("tiny", "base", "small", ...),
whose weights download into the Hugging Face cache on first use, or a folder holding a converted
model (config.json, model.bin, tokenizer.json, vocabulary.txt). With ``$MOTUS_WHISPER_DIR`` set,
``<dir>/whisper-<name>`` or ``<dir>/<name>`` is used instead of a download when it exists.

Indexing never fails because of speech recognition: :func:`attempt` records what happened.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import time
from pathlib import Path
from typing import Any

import av
import numpy as np
import numpy.typing as npt

from motus import errors
from motus.audio import SR, _decoded
from motus.transcript import Cue, Transcript

DEFAULT_MODEL = "base"
OFF = frozenset({"", "none", "off"})


def wanted(model: str | None) -> bool:
    """Whether ``model`` asks for speech recognition ("none", "off" and "" do not)."""
    return model is not None and model.strip().lower() not in OFF


def available() -> bool:
    """Whether faster-whisper is installed."""
    return importlib.util.find_spec("faster_whisper") is not None


def model_path(model: str) -> str:
    """A local folder for ``model`` when there is one, else the name (downloaded on first use)."""
    p = Path(model).expanduser()
    if p.is_dir():
        return str(p)
    root = os.environ.get("MOTUS_WHISPER_DIR")
    if root:
        for cand in (Path(root).expanduser() / f"whisper-{model}", Path(root).expanduser() / model):
            if (cand / "model.bin").is_file():
                return str(cand)
    return model


@functools.lru_cache(maxsize=2)
def _load(path: str, threads: int) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=threads)


def samples(
    path: str | Path, max_seconds: float | None = None
) -> tuple[float, npt.NDArray[np.float32]] | None:
    """(start time, 16 kHz mono float32 samples) of the first audio stream; None without one."""
    p = Path(path)
    if not p.is_file():
        raise errors.input_not_found(str(p))
    try:
        container = av.open(str(p))
    except av.FFmpegError as e:
        raise errors.unreadable(str(p), str(e)) from e
    with container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        origin = container.start_time / 1e6 if container.start_time is not None else 0.0
        t0: float | None = None
        parts: list[npt.NDArray[np.float32]] = []
        try:
            for t, x in _decoded(container, stream, origin, max_seconds):
                if t0 is None:
                    t0 = t
                parts.append(x)
        except av.FFmpegError as e:
            if not parts:
                raise errors.unreadable(str(p), str(e)) from e
    x = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    if max_seconds is not None:
        x = x[: round(max_seconds * SR)]
    return (t0 or 0.0), x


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
    got = samples(path, max_seconds)
    if got is None:
        return None
    t0, x = got
    try:
        whisper = _load(model_path(model), threads)
        segments, info = whisper.transcribe(
            x,
            language=language,
            vad_filter=True,
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        cues: list[Cue] = []
        for s in segments:  # a generator: the decoding happens here
            text = str(s.text).strip()
            if not text:
                continue
            words = [w for w in (s.words or []) if str(w.word).strip()]
            a, b = (words[0].start, words[-1].end) if words else (s.start, s.end)
            cues.append(Cue(round(t0 + float(a), 3), round(t0 + max(float(a), float(b)), 3), text))
    except Exception as e:  # CTranslate2, ONNX Runtime and the Hub raise many kinds
        raise errors.asr_failed(model, f"{type(e).__name__}: {e}") from e
    notes: tuple[str, ...] = ()
    if language is None:
        notes = (f"language detected: {info.language} (p={info.language_probability:.2f})",)
    return Transcript(tuple(cues), "asr", f"whisper:{model}", str(info.language), notes)


def attempt(path: str | Path, model: str) -> tuple[Transcript | None, dict[str, Any]]:
    """:func:`transcribe`, with the outcome recorded instead of raised: indexing goes on without
    a transcript when speech recognition is missing or fails (master doc 5.4)."""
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
