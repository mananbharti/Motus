"""Gate P1 (master doc 7.1): Tier 1 motion-vector decoding at >= 3x realtime on 4 cores,
1080p H.264.

    python scripts/gate_p1.py VIDEO [VIDEO ...] [--workers 4] [--out results.json]

For each file: the full Tier 1 pass (motion vectors, QP, per-frame statistics) with ``workers``
single-threaded decoders over keyframe-aligned chunks, three times, median reported. Each file is
also decoded once in a single sequential pass and the two results must match exactly, so a fast
number can never come from a wrong one. Files that are not 1080p are reported but cannot pass.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from motus.motion import MotionStats, read_tier1
from motus.packets import read_tier0

THRESHOLD_X_REALTIME = 3.0
FIELDS = ("t", "pts", "ftype", "mv_mean", "mv_p95", "mv_zero", "mv_spread", "qp")


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def identical(a: MotionStats, b: MotionStats) -> bool:
    return all(np.array_equal(getattr(a, f), getattr(b, f), equal_nan=True) for f in FIELDS)


def measure(path: Path, workers: int, repeats: int = 3) -> dict[str, object]:
    packets = read_tier0(path, audio=False).video
    runs, m = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        m = read_tier1(path, packets=packets, workers=workers)
        runs.append(time.perf_counter() - t0)
    assert m is not None
    sequential = read_tier1(path, packets=packets, workers=1)
    elapsed = statistics.median(runs)
    x = m.duration_s / elapsed
    is_1080 = min(m.width, m.height) >= 1080
    exact = identical(m, sequential)
    return {
        "file": path.name,
        "codec": m.codec,
        "resolution": f"{m.width}x{m.height}",
        "duration_s": round(m.duration_s, 2),
        "frames": m.n,
        "workers": workers,
        "chunks": m.chunks,
        "fallback": m.fallback,
        "median_elapsed_s": round(elapsed, 3),
        "x_realtime": round(x, 1),
        "sequential_x_realtime": round(sequential.x_realtime, 1),
        "matches_sequential": exact,
        "is_1080p": is_1080,
        "pass": bool(exact and is_1080 and x >= THRESHOLD_X_REALTIME),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    result = {
        "gate": "P1 Tier 1 >= 3x realtime, 4 cores, 1080p H.264",
        "cpu": cpu_name(),
        "python": platform.python_version(),
        "date": time.strftime("%Y-%m-%d"),
        "runs": [measure(p, a.workers) for p in a.videos],
    }
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
