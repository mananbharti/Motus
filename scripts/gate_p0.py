"""Gate P0 (master doc 7.1): Tier 0 must run faster than 100x realtime.

    python scripts/gate_p0.py VIDEO [VIDEO ...] [--out results.json]

Runs the full Tier 0 pass (demux, frame-type parsing, audio packets, novelty) on each file,
three times, and reports the median throughput. The hardware line is recorded with the result.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

from motus.novelty import tier0_novelty
from motus.packets import read_tier0
from motus.probe import probe

THRESHOLD_X_REALTIME = 100.0


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def measure(path: Path, repeats: int = 3) -> dict[str, object]:
    info = probe(path)
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        r = read_tier0(path)
        tier0_novelty(r.video, mode="per_type")
        runs.append(time.perf_counter() - t0)
    elapsed = statistics.median(runs)
    x = r.video.duration_s / elapsed
    return {
        "file": path.name,
        "codec": info.video.codec,
        "resolution": f"{info.video.width}x{info.video.height}",
        "duration_s": round(r.video.duration_s, 2),
        "frames": r.video.n,
        "median_elapsed_s": round(elapsed, 4),
        "x_realtime": round(x, 1),
        "pass": x > THRESHOLD_X_REALTIME,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    result = {
        "gate": "P0 Tier 0 > 100x realtime",
        "cpu": cpu_name(),
        "python": platform.python_version(),
        "date": time.strftime("%Y-%m-%d"),
        "runs": [measure(p) for p in a.videos],
    }
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
