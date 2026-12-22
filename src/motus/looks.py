"""Looks: what a video looks like over time, from thumbnails of its keyframes alone.

Packet sizes say when the picture changes, not whether it has been seen before. In an interview
that cuts back and forth, every return of the same face is a change, and frames spread evenly
show that face again and again. A keyframe decodes on its own, so a tiny thumbnail of each costs
a small part of a full decode: about 0.3 s for five minutes of 720p H.264, 3 s for 42 minutes.

``commonness`` turns them into the share of the video that looks like each moment: 0.7 for the
talking head of a talk, 0.01 for a slide shown once. Rare looks deserve more frames per second
than common ones (:mod:`motus.shares` uses its inverse).

Not in the master doc. These are the only pixels MOTUS decodes to choose frames.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from motus.frames import WORKERS, extract

F64 = npt.NDArray[np.float64]
BOOL = npt.NDArray[np.bool_]
U8 = npt.NDArray[np.uint8]

SIDE = 32  # longer side of a thumbnail: layout and colour, no detail
MOST = 600  # keyframes looked at; of more, an even selection
ALIKE = 18.0  # RMS difference (0-255) at which two thumbnails count as half alike


@dataclass(frozen=True)
class Looks:
    t: F64  # when each keyframe is shown, ascending
    thumbs: U8  # (keyframes, height, width, 3), RGB
    elapsed_s: float = 0.0


def read_looks(
    path: str | Path, keyframes_s: F64, *, workers: int = WORKERS, most: int = MOST
) -> Looks:
    """Thumbnails of the keyframes shown at ``keyframes_s`` (ascending, on the frame grid)."""
    start = time.perf_counter()
    if keyframes_s.size > most:
        keyframes_s = keyframes_s[np.linspace(0, keyframes_s.size - 1, most).round().astype(int)]
    got = extract(path, [(float(t), SIDE) for t in keyframes_s], workers=workers)
    thumbs = np.stack([np.asarray(f.image) for f in got]) if got else np.zeros((0, 1, 1, 3), "u1")
    return Looks(keyframes_s.astype(np.float64), thumbs, time.perf_counter() - start)


def commonness(looks: Looks, duration: float, alike: float = ALIKE) -> F64:
    """For each keyframe, the share of the video's time that looks like it (above 0, at most 1).

    Every keyframe stands for the time until the next one; two thumbnails are alike to the
    degree ``2 ** -(difference / alike) ** 2``.
    """
    n = looks.t.size
    if n == 0:
        return np.zeros(0)
    held = np.diff(looks.t, append=max(duration, float(looks.t[-1]) + 1e-3))
    held[0] += looks.t[0]  # the first keyframe also stands for anything before it
    x = looks.thumbs.reshape(n, -1).astype(np.float64)
    square = (x * x).sum(axis=1)
    apart = np.maximum(square[:, None] + square[None, :] - 2 * x @ x.T, 0) / x.shape[1]
    out: F64 = 2.0 ** (-apart / alike**2) @ held / held.sum()
    return out


def at(looks: Looks, values: F64, t: F64) -> F64:
    """``values`` per keyframe, carried over to times ``t``: each from the keyframe before it."""
    where = np.clip(np.searchsorted(looks.t, t + 1e-6, side="right") - 1, 0, looks.t.size - 1)
    out: F64 = values[where]
    return out
