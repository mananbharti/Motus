"""How often a method sends a frame from the middle of a change: a fade, a zoom blur, a black gap.

    python -m bench.smeared bench/results/test-2b-videomme --split test

Sharpness is the variance of the Laplacian of the grey picture, at the size that was sent. A
frame counts as smeared when it is less than half as sharp as the video both half a second
before and half a second after it. A plain cut does not count: one of its sides looks like the
frame. For every video the frames of its first question are measured, because most methods show
all questions the same ones.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from bench.report import EVEN, NAMES, OURS, markdown, tex
from bench.tasks import TASKS, load
from motus.frames import extract

BESIDE_S = 0.5
Frames = dict[str, list[tuple[float, int]]]  # by method: time and longer side


def sharpness(image: Image.Image) -> float:
    g = np.asarray(image.convert("L"), dtype=np.float32)
    edges = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(edges.var())


def smeared(path: Path, frames: Sequence[tuple[float, int]]) -> list[bool]:
    """For each frame, whether the video is at least twice as sharp on both sides of it."""
    beside = [(max(t + d, 0.0), side) for t, side in frames for d in (-BESIDE_S, 0.0, BESIDE_S)]
    found = [sharpness(f.image) + 1 for f in extract(path, beside)]  # 1: all blank is not a dip
    sides = zip(found[::3], found[1::3], found[2::3], strict=True)
    return [sent < min(before, after) / 2 for before, sent, after in sides]


def first_frames(
    rows: Iterable[dict[str, Any]], methods: Sequence[str], budget: int
) -> dict[str, Frames]:
    """By video, what each method sent for the first question it was asked."""
    out: dict[str, Frames] = {}
    for r in rows:
        if r["method"] in methods and r["budget"] == budget and r.get("frames"):
            shown = [(float(t), int(side)) for t, side in r["frames"]]
            out.setdefault(r["video"], {}).setdefault(r["method"], shown)
    return out


def _measure(job: tuple[Path, Frames]) -> dict[str, list[bool]]:
    path, frames = job
    return {m: smeared(path, shown) for m, shown in frames.items()}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.smeared")
    p.add_argument("run", type=Path)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--methods", type=partial(str.split, sep=","), default=[OURS, EVEN])
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--videos", type=int, help="only so many, evenly from the list")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--tex", type=Path, help="also write the numbers for the paper to this file")
    p.add_argument("--prefix", default="", help="goes before the numbers' names")
    a = p.parse_args(argv)
    rows = [json.loads(line) for line in (a.run / "rows.jsonl").open()]
    (task,) = {r["task"] for r in rows}
    assert task in TASKS
    paths = {q.video: q.path for q in load(task, a.split, a.data).questions}
    sent = first_frames(rows, a.methods, a.budget)
    videos = sorted(v for v, by in sent.items() if len(by) == len(a.methods))
    if not videos:
        raise SystemExit(f"{a.run}: no video was shown by all of {', '.join(a.methods)}")
    if a.videos:
        videos = videos[:: max(1, len(videos) // a.videos)][: a.videos]
    with ProcessPoolExecutor(a.jobs) as pool:
        found = list(pool.map(_measure, [(paths[v], sent[v]) for v in videos]))
    body, named = [], {f"{a.prefix}smeared/{task}/videos": str(len(videos))}
    for m in a.methods:
        all_ = [x for by in found for x in by[m]]
        share = f"{100 * sum(all_) / max(len(all_), 1):.1f}"
        body.append([NAMES.get(m, m), str(len(all_)), share])
        named[f"{a.prefix}smeared/{task}/{m}/{a.budget}"] = share
    print(f"{task} {a.split}, {len(videos)} videos, N = {a.budget}\n")
    print(markdown(["Method", "Frames", "Smeared, %"], body))
    if a.tex is not None:
        a.tex.write_text(tex(named))


if __name__ == "__main__":
    main()
