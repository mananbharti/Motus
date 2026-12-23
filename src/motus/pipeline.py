"""From a video file to chosen frames: picture signals, sound and transcript, then allocation.

``analyse`` reads the signals once (what the index caches); ``choose`` allocates a budget from
them (per question, in milliseconds); ``select`` does both.

``detail="fast"`` stays on packet statistics (no video decoding); ``"full"`` adds motion vectors
for codecs whose decoder exports them (H.264, MPEG-4 Part 2) and falls back to packets
elsewhere, saying so in ``notes``. Audio is decoded in a thread alongside motion decoding, and so
is speech recognition when it is asked for and the video has no subtitles (:mod:`motus.asr`).

Fusion in the segment allocator: audio change points and, when a transcript exists, semantic shifts
become extra segment boundaries, each with the audio-boundary bonus. A query multiplies novelty
mass by ``1 + query_weight * relevance``, where relevance is the BM25 match of the transcript
around each frame, scaled so the best window is 1.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from motus import asr as speech
from motus import codecs, errors
from motus.allocator import Allocation, AllocatorConfig, allocate
from motus.audio import AudioConfig, AudioSignals, ChangePoint, dedupe, read_audio
from motus.frames import WORKERS, ExtractedFrame, extract
from motus.motion import MotionStats, align, read_tier1
from motus.novelty import (
    BytesMode,
    NoveltyWeights,
    spatial_detail,
    tier0_novelty,
    tier1_novelty,
)
from motus.packets import VideoPackets, read_tier0
from motus.probe import MediaInfo, probe
from motus.scout import SIDE as LOOK_SIDE
from motus.scout import Look, Scout, allocate_scout, around
from motus.shares import Shares, allocate_shares
from motus.transcript import Transcript, load_transcript, relevance, search, semantic_shifts

Detail = Literal["fast", "full"]
F64 = npt.NDArray[np.float64]
BOOL = npt.NDArray[np.bool_]


@dataclass(frozen=True, kw_only=True)
class Analysis:
    path: Path
    media: MediaInfo
    width: int
    height: int
    detail: Detail
    packets: VideoPackets
    motion: MotionStats | None
    audio: AudioSignals | None
    transcript: Transcript | None
    change_points: list[ChangePoint]  # audio and semantic, deduplicated: the extra boundaries
    novelty: F64
    spatial: F64  # intra-coding cost of each frame's shot (motus.novelty.spatial_detail)
    asr: dict[str, Any] | None = None  # what speech recognition did, when it was asked for
    timings_s: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def tier(self) -> int:
        return 1 if self.motion is not None and self.motion.has_motion_vectors else 0


@dataclass(frozen=True, kw_only=True)
class Selection(Analysis):
    allocation: Allocation
    query: str | None = None


def analyse(
    path: str | Path,
    *,
    detail: Detail = "full",
    mode: BytesMode = "raw",
    workers: int = 4,
    weights: NoveltyWeights = NoveltyWeights(),
    audio: bool = True,
    audio_config: AudioConfig = AudioConfig(),
    subtitles: str | Path | None = None,
    asr: str | None = None,
    merge_s: float = AllocatorConfig().merge_s,
    meanwhile: Callable[[VideoPackets], None] | None = None,
) -> Analysis:
    """Read every signal of ``path`` once. ``asr`` names a Whisper model (or folder) to
    transcribe the speech with when no subtitles exist; None (the default) skips it.
    ``meanwhile`` is called with the packets while the sound is being read, if there is any."""
    p = Path(path)
    timings: dict[str, float] = {}
    notes: list[str] = []
    t = time.perf_counter()
    media = probe(p)
    info = media.video
    packets = read_tier0(p, audio=False).video
    timings["tier0"] = time.perf_counter() - t

    t = time.perf_counter()
    transcript = load_transcript(p, subtitles)
    timings["transcript"] = time.perf_counter() - t
    listen = asr if transcript is None and speech.wanted(asr) else None

    with ThreadPoolExecutor(max_workers=3) as pool:
        if meanwhile is not None and media.audio is not None:
            pool.submit(meanwhile, packets)  # leaving the pool waits for it
        sound = pool.submit(read_audio, p, config=audio_config, workers=workers) if audio else None
        heard = pool.submit(speech.attempt, p, listen) if listen is not None else None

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

        asr_status: dict[str, Any] | None = None
        if heard is not None:
            transcript, asr_status = heard.result()
            if "seconds" in asr_status:
                timings["asr"] = float(asr_status["seconds"])
            if asr_status["status"] in ("unavailable", "failed"):
                notes.append(f"speech recognition skipped: {asr_status['error']}")

    t = time.perf_counter()
    shifts = semantic_shifts(transcript) if transcript is not None else []
    timings["semantic"] = time.perf_counter() - t
    points = dedupe((signals.change_points if signals is not None else []) + shifts, merge_s)

    t = time.perf_counter()
    if motion is not None:
        aligned = align(packets, motion)
        novelty = tier1_novelty(packets, aligned, mode=mode, weights=weights)
        spatial = spatial_detail(packets, aligned.qp)
    else:
        novelty = tier0_novelty(packets, mode=mode, weights=weights)
        spatial = spatial_detail(packets)
    timings["novelty"] = time.perf_counter() - t
    return Analysis(
        path=p,
        media=media,
        width=info.width,
        height=info.height,
        detail=detail,
        packets=packets,
        motion=motion,
        audio=signals,
        transcript=transcript,
        change_points=points,
        novelty=novelty,
        spatial=spatial,
        asr=asr_status,
        timings_s=timings,
        notes=notes,
    )


def choose(
    t: F64,
    novelty: F64,
    budget: int,
    *,
    keyframe: BOOL,
    hidden: BOOL,
    change_points: list[ChangePoint],
    transcript: Transcript | None,
    source_long_side: int | None,
    spatial: F64 | None = None,
    query: str | None = None,
    query_weight: float = 1.0,
    t0: float | None = None,
    t1: float | None = None,
    config: AllocatorConfig = AllocatorConfig(),
    shares: Shares | None = None,
    common: F64 | None = None,
    scout: Scout | None = None,
    size: F64 | None = None,
    look: Look | None = None,
    seen: Sequence[float] = (),
    notes: list[str] | None = None,
) -> Allocation:
    """Allocate ``budget`` frames within ``[t0, t1]`` from cached signals, by the segments
    of :mod:`motus.allocator` or by what may stand in for them: :mod:`motus.shares` when
    ``shares`` are given, :mod:`motus.scout` when ``scout`` is (which also needs the packets'
    ``size`` and a ``look`` at frames). Only these two know what to do with frames ``seen``
    before."""
    eligible = ~hidden
    if t0 is not None:
        eligible &= t >= t0
    if t1 is not None:
        eligible &= t <= t1
    weight = match = None
    points = [c.t for c in change_points]
    if query:
        if transcript is None:
            if notes is not None:
                notes.append("query given but there is no transcript: query reweighting skipped")
        else:
            match = relevance(transcript, query, t)
            weight = 1.0 + query_weight * match
            if scout is not None and scout.spoken:
                said = search(transcript, query, scout.spoken)
                best = [m for m in said if m.score >= 0.6 * said[0].score]
                points += [x for m in best for x in around(m.t0, m.t1)]
    if scout is not None:
        if size is None or look is None:
            raise ValueError("scouting needs packet sizes and a way to look at frames")
        return allocate_scout(
            t,
            novelty,
            size,
            keyframe,
            budget,
            look,
            eligible=eligible,
            relevance=match,
            question=query,
            points=points,
            source_long_side=source_long_side,
            spatial=spatial,
            config=config,
            scout=scout,
            seen=seen,
        )
    if shares is not None:
        return allocate_shares(
            t,
            novelty,
            budget,
            keyframe=keyframe,
            eligible=eligible,
            relevance=match,
            common=common,
            question=query,
            source_long_side=source_long_side,
            spatial=spatial,
            config=config,
            shares=shares,
            seen=seen,
        )
    return allocate(
        t,
        novelty,
        budget,
        keyframe=keyframe,
        eligible=eligible,
        extra_boundaries_s=np.asarray([c.t for c in change_points], dtype=np.float64),
        segment_weight=weight,
        source_long_side=source_long_side,
        spatial=spatial,
        config=config,
    )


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
    asr: str | None = None,
    query: str | None = None,
    query_weight: float = 1.0,
    scout: Scout | None = None,
) -> Selection:
    a = analyse(
        path,
        detail=detail,
        mode=mode,
        workers=workers,
        weights=weights,
        audio=audio,
        audio_config=audio_config,
        subtitles=subtitles,
        asr=asr,
        merge_s=config.merge_s,
    )
    notes = list(a.notes)
    t = time.perf_counter()

    def look(frames: npt.NDArray[np.int64]) -> npt.NDArray[np.uint8]:
        asked = [(float(a.packets.t[k]), LOOK_SIDE) for k in frames]
        return np.stack([np.asarray(g.image) for g in extract(a.path, asked)])

    allocation = choose(
        a.packets.t,
        a.novelty,
        budget,
        keyframe=a.packets.key,
        hidden=a.packets.hidden,
        change_points=a.change_points,
        transcript=a.transcript,
        source_long_side=max(a.width, a.height) or None,
        spatial=a.spatial,
        query=query,
        query_weight=query_weight,
        config=config,
        scout=scout,
        size=a.packets.size.astype(np.float64),
        look=look,
        notes=notes,
    )
    timings = {**a.timings_s, "allocate": time.perf_counter() - t}
    return Selection(
        path=a.path,
        media=a.media,
        width=a.width,
        height=a.height,
        detail=a.detail,
        packets=a.packets,
        motion=a.motion,
        audio=a.audio,
        transcript=a.transcript,
        change_points=a.change_points,
        novelty=a.novelty,
        spatial=a.spatial,
        asr=a.asr,
        timings_s=timings,
        notes=notes,
        allocation=allocation,
        query=query,
    )


def frames_for(selection: Selection, workers: int = WORKERS) -> list[ExtractedFrame]:
    reqs = [(f.t, f.tier) for f in selection.allocation.frames]
    t = time.perf_counter()
    out = extract(selection.path, reqs, workers=workers)
    selection.timings_s["extract"] = time.perf_counter() - t
    return out
