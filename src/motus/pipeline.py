"""From a video file to chosen frames: picture signals, sound and transcript, then allocation.

``detail="fast"`` stays on packet statistics (no video decoding); ``"full"`` adds motion vectors
for codecs whose decoder exports them (H.264, MPEG-4 Part 2) and falls back to packets
elsewhere, saying so in ``notes``. Audio is decoded in a thread alongside motion decoding.

Fusion (master doc 5.5): audio change points and, when a transcript exists, semantic shifts
become extra segment boundaries, each with the audio-boundary bonus. A query multiplies novelty
mass by ``1 + query_weight * relevance``, where relevance is the BM25 match of the transcript
around each frame, scaled so the best window is 1.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

from motus import codecs, errors
from motus.allocator import Allocation, AllocatorConfig, allocate
from motus.audio import AudioConfig, AudioSignals, ChangePoint, dedupe, read_audio
from motus.frames import ExtractedFrame, extract
from motus.motion import MotionStats, align, read_tier1
from motus.novelty import BytesMode, NoveltyWeights, tier0_novelty, tier1_novelty
from motus.packets import VideoPackets, read_tier0
from motus.probe import probe
from motus.transcript import Transcript, load_transcript, relevance, semantic_shifts

Detail = Literal["fast", "full"]


@dataclass(frozen=True)
class Selection:
    path: Path
    width: int
    height: int
    packets: VideoPackets
    motion: MotionStats | None
    audio: AudioSignals | None
    transcript: Transcript | None
    change_points: list[ChangePoint]  # audio and semantic, deduplicated: the extra boundaries
    novelty: npt.NDArray[np.float64]
    allocation: Allocation
    query: str | None = None
    timings_s: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def tier(self) -> int:
        return 1 if self.motion is not None and self.motion.has_motion_vectors else 0


def select(
    path: str | Path,
    budget: int,
    *,
    detail: Detail = "full",
    mode: BytesMode = "raw",
    workers: int = 4,
    weights: NoveltyWeights = NoveltyWeights(),
    config: AllocatorConfig = AllocatorConfig(),
    audio: bool = True,
    audio_config: AudioConfig = AudioConfig(),
    subtitles: str | Path | None = None,
    query: str | None = None,
    query_weight: float = 1.0,
) -> Selection:
    p = Path(path)
    timings: dict[str, float] = {}
    notes: list[str] = []
    t = time.perf_counter()
    info = probe(p).video
    packets = read_tier0(p, audio=False).video
    timings["tier0"] = time.perf_counter() - t

    with ThreadPoolExecutor(max_workers=1) as pool:
        sound = pool.submit(read_audio, p, config=audio_config) if audio else None

        motion = None
        if detail == "full" and codecs.static(packets.codec).motion_vectors:
            t = time.perf_counter()
            motion = read_tier1(p, packets=packets, workers=workers)
            timings["tier1"] = time.perf_counter() - t
            if motion.fallback:
                notes.append(f"chunked decoding abandoned ({motion.fallback}); one pass used")
            if motion.error:
                notes.append(motion.error)
            if not motion.has_motion_vectors:
                notes.append(f"{packets.codec}: no motion vectors exported; packet statistics")
        elif detail == "full":
            notes.append(
                f"{packets.codec}: no motion vectors from this decoder; packet statistics only"
            )

        signals: AudioSignals | None = None
        if sound is not None:
            try:
                signals = sound.result()
            except errors.MotusError as e:  # the picture is still usable
                notes.append(f"audio skipped: {e.message}")
            if signals is not None:
                timings["audio"] = signals.elapsed_s
                notes.extend(signals.notes)

    t = time.perf_counter()
    transcript = load_transcript(p, subtitles)
    shifts = semantic_shifts(transcript) if transcript is not None else []
    timings["transcript"] = time.perf_counter() - t
    points = dedupe((signals.change_points if signals is not None else []) + shifts, config.merge_s)

    t = time.perf_counter()
    if motion is not None:
        novelty = tier1_novelty(packets, align(packets, motion), mode=mode, weights=weights)
    else:
        novelty = tier0_novelty(packets, mode=mode, weights=weights)
    weight = None
    if query:
        if transcript is None:
            notes.append("query given but there is no transcript: query reweighting skipped")
        else:
            weight = 1.0 + query_weight * relevance(transcript, query, packets.t)
    allocation = allocate(
        packets.t,
        novelty,
        budget,
        keyframe=packets.key,
        eligible=~packets.hidden,
        extra_boundaries_s=np.asarray([c.t for c in points], dtype=np.float64),
        segment_weight=weight,
        source_long_side=max(info.width, info.height) or None,
        config=config,
    )
    timings["allocate"] = time.perf_counter() - t
    return Selection(
        p,
        info.width,
        info.height,
        packets,
        motion,
        signals,
        transcript,
        points,
        novelty,
        allocation,
        query,
        timings,
        notes,
    )


def frames_for(selection: Selection, workers: int = 4) -> list[ExtractedFrame]:
    reqs = [(f.t, f.tier) for f in selection.allocation.frames]
    t = time.perf_counter()
    out = extract(selection.path, reqs, workers=workers)
    selection.timings_s["extract"] = time.perf_counter() - t
    return out
