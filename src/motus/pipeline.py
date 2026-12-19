"""From a video file to chosen frames: Tier 0, Tier 1 where the codec allows, novelty, allocation.

``detail="fast"`` stays on packet statistics (no decoding); ``"full"`` adds motion vectors for
codecs whose decoder exports them (H.264, MPEG-4 Part 2) and falls back to packets elsewhere,
saying so in ``notes``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

from motus import codecs
from motus.allocator import Allocation, AllocatorConfig, allocate
from motus.frames import ExtractedFrame, extract
from motus.motion import MotionStats, align, read_tier1
from motus.novelty import BytesMode, NoveltyWeights, tier0_novelty, tier1_novelty
from motus.packets import VideoPackets, read_tier0
from motus.probe import probe

Detail = Literal["fast", "full"]


@dataclass(frozen=True)
class Selection:
    path: Path
    width: int
    height: int
    packets: VideoPackets
    motion: MotionStats | None
    novelty: npt.NDArray[np.float64]
    allocation: Allocation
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
) -> Selection:
    p = Path(path)
    timings: dict[str, float] = {}
    notes: list[str] = []
    t = time.perf_counter()
    info = probe(p).video
    packets = read_tier0(p, audio=False).video
    timings["tier0"] = time.perf_counter() - t

    motion = None
    caps = codecs.static(packets.codec)
    if detail == "full" and caps.motion_vectors:
        t = time.perf_counter()
        motion = read_tier1(p, packets=packets, workers=workers)
        timings["tier1"] = time.perf_counter() - t
        if motion.fallback:
            notes.append(f"chunked decoding abandoned ({motion.fallback}); decoded in one pass")
        if motion.error:
            notes.append(motion.error)
        if not motion.has_motion_vectors:
            notes.append(f"{packets.codec}: no motion vectors exported; using packet statistics")
    elif detail == "full":
        notes.append(
            f"{packets.codec}: no motion vectors from this decoder; packet statistics only"
        )

    t = time.perf_counter()
    if motion is not None:
        novelty = tier1_novelty(packets, align(packets, motion), mode=mode, weights=weights)
    else:
        novelty = tier0_novelty(packets, mode=mode, weights=weights)
    allocation = allocate(
        packets.t,
        novelty,
        budget,
        keyframe=packets.key,
        eligible=~packets.hidden,
        source_long_side=max(info.width, info.height) or None,
        config=config,
    )
    timings["allocate"] = time.perf_counter() - t
    return Selection(
        p, info.width, info.height, packets, motion, novelty, allocation, timings, notes
    )


def frames_for(selection: Selection, workers: int = 4) -> list[ExtractedFrame]:
    reqs = [(f.t, f.tier) for f in selection.allocation.frames]
    t = time.perf_counter()
    out = extract(selection.path, reqs, workers=workers)
    selection.timings_s["extract"] = time.perf_counter() - t
    return out
