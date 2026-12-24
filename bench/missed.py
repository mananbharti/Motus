"""Why MOTUS misses events of screen recordings: was the moment looked at at all?

    python -m bench.missed bench/results/test-2b-screens --split test
    python -m bench.missed bench/results/test-2b-sites --split test --task sites

An event counts as shown when a frame falls within the time it is in view. If none does, either
the shortlist had no moment of it, so no thumbnail was taken, or one was and other moments were
preferred. The shortlist is computed again here; it needs the videos but decodes nothing.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from bench.report import OURS, markdown, tex
from bench.tasks import load
from motus.packets import read_tier0
from motus.scout import bursts, shortlist

SHOWN, PASSED, UNSEEN = "shown", "looked at, not sent", "never looked at"


def fates(
    rows: Iterable[dict[str, Any]], paths: dict[str, Path]
) -> dict[tuple[int, str], Counter[str]]:
    """What became of each event, by budget and kind of recording (``all`` for every kind)."""
    known: dict[str, tuple[Any, Any, Any]] = {}
    out: dict[tuple[int, str], Counter[str]] = defaultdict(Counter)
    for r in rows:
        if r["video"] not in known:
            v = read_tier0(paths[r["video"]], audio=False).video
            t, key = v.t[~v.hidden], v.key[~v.hidden]
            size = v.size[~v.hidden].astype(np.float64)
            known[r["video"]] = t, key, bursts(t, size, key)
        t, key, found = known[r["video"]]
        start, end = float(r["meta"]["t0"]), float(r["meta"]["t1"])
        looked = t[shortlist(t, key, found, len(r["frames"]))]
        if any(start <= f[0] <= end for f in r["frames"]):
            fate = SHOWN
        else:
            fate = PASSED if bool(np.any((looked >= start) & (looked <= end))) else UNSEEN
        for kind in (r["meta"]["kind"], "all"):
            out[r["budget"], kind][fate] += 1
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.missed")
    p.add_argument("run", type=Path)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--task", choices=["screens", "sites"], default="screens")
    p.add_argument("--method", default=OURS, help="MOTUS, or MOTUS at another frame size")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--tex", type=Path, help="also write the numbers to this file, for LaTeX")
    p.add_argument("--prefix", default="", help="goes before the numbers' names")
    a = p.parse_args(argv)
    rows = [json.loads(line) for line in (a.run / "rows.jsonl").open()]
    ours = [r for r in rows if r["method"] == a.method and r["budget"] in (8, 16)]
    ours = [r for r in ours if r["task"] == a.task and "frames" in r]
    paths = {q.video: q.path for q in load(a.task, a.split, a.data).questions}
    found = fates(ours, paths)
    body, named = [], {}
    for (budget, kind), c in sorted(found.items()):
        body.append([f"{kind}, N = {budget}", *(str(c[k]) for k in (SHOWN, PASSED, UNSEEN))])
        for k, name in ((SHOWN, "shown"), (PASSED, "passed"), (UNSEEN, "unseen")):
            named[f"{a.prefix}fate/{kind}/{budget}/{name}"] = str(c[k])
    print(markdown(["Events", SHOWN, PASSED, UNSEEN], body))
    if a.tex is not None:
        a.tex.write_text(tex(named))


if __name__ == "__main__":
    main()
