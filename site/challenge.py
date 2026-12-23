"""Writes what the page's challenge for developers runs on: site/public/film/challenge.json

    python -m bench.screens --split dev && python site/challenge.py

The 24 recordings of the development set: the size of every frame, when each of the 72 events is
on the screen, and the eight frames that MOTUS picks, with its thumbnails and without. They come
from the benchmark's own methods, so the page counts what the benchmark counted.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.methods import Request, methods  # noqa: E402
from bench.tasks import load  # noqa: E402
from motus.packets import read_tier0  # noqa: E402

OUT = ROOT / "site" / "public" / "film" / "challenge.json"
FRAMES, STEPS = 8, 2.5  # looks, and how many even steps may go by without one, as in motus.scout
MOTUS = {"motus": "scout", "sizes": "motus-fast"}  # by the name the benchmark gives them
PICKERS = ("best", "even")  # in site/public/pickers


def write(films: list[dict]) -> None:
    OUT.write_text(json.dumps({"n": FRAMES, "steps": STEPS, "films": films}, separators=(",", ":")))


def main() -> None:
    asked = load("screens", "dev", ROOT / "data").questions
    known = {r["video"]: r for r in json.loads((ROOT / "data/screens/dev.json").read_text())}
    made = {k: methods(ROOT / "bench" / "cache")[name]() for k, name in MOTUS.items()}
    films = []
    for video in sorted(known, key=lambda v: (known[v]["minutes"], known[v]["kind"])):
        first, facts = next(q for q in asked if q.video == video), known[video]
        v = read_tier0(first.path, audio=False).video
        # every packet: those of VP9 that MOTUS takes for hidden show a frame as well
        t, size, key = v.t, v.size, v.key
        regular = np.arange(facts["minutes"] * 60 * facts["fps"]) / facts["fps"]
        assert np.allclose(t, regular, atol=1e-3), video
        film = {
            "kind": facts["kind"],
            "minutes": facts["minutes"],
            "fps": facts["fps"],
            "bytes": size.tolist(),
            "keys": np.nonzero(key)[0].tolist(),
            "events": [[q["t0"], q["t1"]] for q in facts["questions"]],
        }
        for name, method in made.items():
            plan = method.plan(first, Request(budget=FRAMES, subtitles=False))
            film[name] = [round(at, 3) for at, _ in plan.frames]
        films.append(film)
    write(films)
    for name in PICKERS:
        run = ["node", "site/judge.mjs", f"site/public/pickers/{name}.js", "--picks"]
        said = subprocess.run(run, cwd=ROOT, check=True, capture_output=True, text=True).stdout
        for film, times in zip(films, json.loads(said), strict=True):
            film[name] = [round(at, 3) for at in times]
    write(films)
    shown = {
        name: sum(any(a <= x <= b for x in f[name]) for f in films for a, b in f["events"])
        for name in made
    }
    events = sum(len(f["events"]) for f in films)
    print(f"{len(films)} recordings, {sum(len(f['bytes']) for f in films):,} frames, {shown}")
    print(f"of {events} events; {OUT.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
