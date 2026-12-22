"""The answers to ``bench/PROTOCOL.md``, and the paper's tables, from run logs alone.

    python -m bench.report bench/results/test-2b-*                        # prints the answers
    python -m bench.report bench/results/test-2b-* --tex paper/test.tex   # for the paper

The paper names its numbers (``\\n{acc/screens/scout-320/8}``) and this writes what they are, so
none is typed by hand. Differences are paired by question, intervals resample whole videos
(``bench.score``), and the exact McNemar tests are corrected by Holm's method within each
question of the protocol.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bench.score import cluster_ci, mcnemar, read

Rows = dict[tuple[str, str, int], dict[str, dict[str, Any]]]  # (task, method, N) -> qid -> row

OURS, EVEN, NO_LOOKS = "scout-320", "uniform-320", "motus-fast-320"
TOOLS = ("videoctx-320", "claude-real-video-320")
MARGIN = 0.03  # question 3: how much worse still counts as no price
NAMES = {
    "scout-320": "MOTUS",
    "motus-fast-320": "MOTUS, packets only",
    "uniform-320": "Even sampling",
    "fps1-320": "One frame a second, thinned",
    "keyframe-320": "Keyframes",
    "scene-320": "Scene score (FFmpeg)",
    "mpdecimate-320": "mpdecimate (FFmpeg)",
    "videoctx-320": "videoctx",
    "claude-real-video-320": "claude-real-video",
    "scout": "MOTUS, 448 px",
    "uniform": "Even sampling, 448 px",
    "motus": "First allocator, with motion vectors",
    "motus-fast": "First allocator, packets only",
}
TASKS = {"screens": "Screens (synthetic)", "videomme": "Video-MME", "egoschema": "EgoSchema"}


def table(rows: Iterable[dict[str, Any]]) -> Rows:
    """Rows by task, method and budget; only those of the protocol's condition."""
    out: Rows = defaultdict(dict)
    for r in rows:
        if "correct" in r and r["subtitles"] == "none" and r["match"] == "tokens":
            out[r["task"], r["method"], r["budget"]][r["qid"]] = r
    return out


@dataclass(frozen=True)
class Versus:
    """One method against another on the questions both answered."""

    task: str
    a: str
    b: str
    budget: int
    n: int
    acc_a: float
    acc_b: float
    delta: float
    low: float
    high: float
    wins: int
    losses: int
    p: float


def versus(t: Rows, task: str, a: str, b: str, budget: int) -> Versus | None:
    mine, theirs = t.get((task, a, budget), {}), t.get((task, b, budget), {})
    shared = sorted(set(mine) & set(theirs))
    if not shared:
        return None
    x = [bool(mine[q]["correct"]) for q in shared]
    y = [bool(theirs[q]["correct"]) for q in shared]
    by_video: dict[str, list[float]] = defaultdict(list)
    for q, i, j in zip(shared, x, y, strict=True):
        by_video[mine[q]["video"]].append(float(i) - float(j))
    wins = sum(i and not j for i, j in zip(x, y, strict=True))
    losses = sum(j and not i for i, j in zip(x, y, strict=True))
    low, high = cluster_ci(by_video)
    acc_a, acc_b = float(np.mean(x)), float(np.mean(y))
    return Versus(
        task=task,
        a=a,
        b=b,
        budget=budget,
        n=len(shared),
        acc_a=acc_a,
        acc_b=acc_b,
        delta=acc_a - acc_b,
        low=low,
        high=high,
        wins=wins,
        losses=losses,
        p=mcnemar(wins, losses),
    )


def holm(ps: Sequence[float]) -> list[float]:
    """Holm's step-down adjustment, in the order given."""
    out, worst = [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=lambda k: ps[k])):
        worst = max(worst, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = worst
    return out


@dataclass(frozen=True)
class Pooled:
    n: int
    videos: int
    delta: float
    low: float
    high: float


def pooled(t: Rows, tasks: Sequence[str], a: str, b: str, budgets: Sequence[int]) -> Pooled | None:
    """The difference averaged over budgets and pooled over the questions of several tasks."""
    by_video: dict[str, list[float]] = defaultdict(list)
    for task in tasks:
        cells = [t.get((task, m, n), {}) for m in (a, b) for n in budgets]
        for q in set.intersection(*(set(c) for c in cells)):
            right = [float(bool(c[q]["correct"])) for c in cells]
            half = len(budgets)
            diff = float(np.mean(right[:half]) - np.mean(right[half:]))
            by_video[f"{task}/{cells[0][q]['video']}"].append(diff)
    if not by_video:
        return None
    low, high = cluster_ci(by_video)
    diffs = [d for v in by_video.values() for d in v]
    return Pooled(len(diffs), len(by_video), float(np.mean(diffs)), low, high)


def points(x: float, sign: bool = False) -> str:
    return f"{100 * x:+.1f}" if sign else f"{100 * x:.1f}"


def _line(v: Versus, adjusted: float) -> str:
    verdict = "yes" if v.delta > 0 and adjusted < 0.05 else "not shown"
    if v.delta < 0 and adjusted < 0.05:
        verdict = "no, it is worse"
    return (
        f"| {TASKS[v.task]} | {v.a} | {v.b} | {v.budget} | {v.n} | {points(v.acc_a)} | "
        f"{points(v.acc_b)} | {points(v.delta, True)} [{points(v.low, True)}, "
        f"{points(v.high, True)}] | {v.wins}/{v.losses} | {v.p:.2g} | {adjusted:.2g} | {verdict} |"
    )


HEAD = (
    "| set | method | against | N | questions | % | % | points [95% CI] | wins/losses | "
    "McNemar p | Holm | more accurate? |\n|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|"
)


def families(t: Rows) -> dict[str, list[Versus]]:
    """The comparisons of the protocol's questions 1, 2, 4 and 5."""

    def all_of(task: str, a: str, others: Sequence[str]) -> list[Versus]:
        found = [versus(t, task, a, b, n) for b in others for n in (8, 16)]
        return [v for v in found if v is not None]

    return {
        "1. Brief events": all_of("screens", OURS, [EVEN]),
        "2. Published tools": all_of("screens", OURS, TOOLS),
        "4. What looking is worth": all_of("screens", OURS, [NO_LOOKS]),
        "5. The master doc's allocator (gate P2)": all_of("videomme", "motus", ["uniform"]),
    }


def answers(t: Rows) -> str:
    lines = []
    for title, found in families(t).items():
        if found:
            fixed = holm([v.p for v in found])
            lines += [f"### {title}", "", HEAD]
            lines += [_line(v, p) for v, p in zip(found, fixed, strict=True)] + [""]
    price = pooled(t, ("videomme", "egoschema"), OURS, EVEN, (8, 16))
    if price is not None:
        ok = "yes" if price.low > -MARGIN else "not shown"
        lines += [
            "### 3. No price elsewhere",
            "",
            f"Video-MME and EgoSchema together, {price.n} questions on {price.videos} videos, "
            f"averaged over N = 8 and 16: {OURS} minus {EVEN} is {points(price.delta, True)} "
            f"points [{points(price.low, True)}, {points(price.high, True)}]. At most "
            f"{100 * MARGIN:.0f} points worse? {ok}.",
            "",
        ]
    return "\n".join(lines)


def accuracy(cell: dict[str, dict[str, Any]]) -> tuple[float, float, float]:
    by_video: dict[str, list[float]] = defaultdict(list)
    for r in cell.values():
        by_video[r["video"]].append(float(bool(r["correct"])))
    low, high = cluster_ci(by_video)
    return float(np.mean([x for v in by_video.values() for x in v])), low, high


def caught(cell: dict[str, dict[str, Any]], seconds: float | None = None) -> float | None:
    """The share of the recordings' events that had at least one frame in them."""
    hits = [
        any(float(r["meta"]["t0"]) <= x < float(r["meta"]["t1"]) for x, _ in r["frames"])
        for r in cell.values()
        if "frames" in r and seconds in (None, float(r["meta"]["seconds"]))
    ]
    return float(np.mean(hits)) if hits else None


def main_table(t: Rows, budgets: Sequence[int] = (8, 16)) -> tuple[list[str], list[list[str]]]:
    """Every method's accuracy on every set, with the difference to even sampling."""
    tasks = [k for k in TASKS if any(key[0] == k for key in t)]
    head = ["Method", *(f"{TASKS[k]}, N = {n}" for k in tasks for n in budgets)]
    body = []
    for method, name in NAMES.items():
        cells = []
        for task in tasks:
            for n in budgets:
                cell = t.get((task, method, n))
                cells.append(points(accuracy(cell)[0]) if cell else "--")
        if any(c != "--" for c in cells):
            body.append([name, *cells])
    return head, body


def numbers(t: Rows) -> dict[str, str]:
    """Everything the paper may name, as it should be printed."""
    out: dict[str, str] = {}
    for (task, m, n), cell in t.items():
        at = f"{task}/{m}/{n}"
        acc, low, high = accuracy(cell)
        out[f"acc/{at}"], out[f"ci/{at}"] = points(acc), f"[{points(low)}, {points(high)}]"
        out[f"questions/{at}"] = f"{len(cell):,}"
        out[f"videos/{at}"] = f"{len({r['video'] for r in cell.values()}):,}"
        if all("prompt_tokens" in r for r in cell.values()):
            out[f"tokens/{at}"] = f"{np.mean([r['prompt_tokens'] for r in cell.values()]):,.0f}"
        if all("frames" in r for r in cell.values()):
            out[f"frames/{at}"] = f"{np.mean([len(r['frames']) for r in cell.values()]):.0f}"
        if task in ("screens", "talks"):
            for seconds in (None, *sorted({float(r["meta"]["seconds"]) for r in cell.values()})):
                share = caught(cell, seconds)
                where = at if seconds is None else f"{at}/{seconds:g}"
                if share is not None:
                    out[f"caught/{where}"] = f"{100 * share:.0f}"
    pairs = {(OURS, m) for _, m, _ in t} | {("motus", "uniform"), ("scout", "uniform")}
    for task, n in sorted({(k, n) for k, _, n in t}):
        for a, b in sorted(pairs):
            v = versus(t, task, a, b, n) if a != b else None
            if v is not None:
                out |= _printed(v, f"{task}/{a}/{b}/{n}")
    for found in families(t).values():
        for v, p in zip(found, holm([v.p for v in found]), strict=True):
            out[f"holm/{v.task}/{v.a}/{v.b}/{v.budget}"] = _p(p)
    price = pooled(t, ("videomme", "egoschema"), OURS, EVEN, (8, 16))
    if price is not None:
        out["pooled/diff"] = points(price.delta, True)
        out["pooled/ci"] = f"[{points(price.low, True)}, {points(price.high, True)}]"
        out["pooled/questions"], out["pooled/videos"] = f"{price.n:,}", f"{price.videos:,}"
    return out


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def _printed(v: Versus, at: str) -> dict[str, str]:
    return {
        f"diff/{at}": points(v.delta, True),
        f"diffci/{at}": f"[{points(v.low, True)}, {points(v.high, True)}]",
        f"p/{at}": _p(v.p),
        f"wins/{at}": f"{v.wins}/{v.losses}",
    }


def tex(found: dict[str, str]) -> str:
    """Definitions for ``\\n{key}``; signs are set as minus signs, not hyphens."""

    def printed(s: str) -> str:
        s = s.replace("<", "$<$").replace("+", "$+$")
        return re.sub(r"(?<![\w$])-(?=\d)", "$-$", s)

    head = "% Written by bench/report.py from the run logs; do not edit.\n"
    lines = (
        f"\\expandafter\\def\\csname n@{k}\\endcsname{{{printed(v)}}}\n" for k, v in found.items()
    )
    return head + "".join(lines)


def curves(t: Rows, task: str, methods: Sequence[str]) -> dict[str, list[tuple[float, float]]]:
    """Accuracy against the mean number of prompt tokens, a point for every budget."""
    out: dict[str, list[tuple[float, float]]] = {}
    for m in methods:
        found = sorted((n, cell) for (k, name, n), cell in t.items() if (k, name) == (task, m))
        out[m] = [
            (float(np.mean([r["prompt_tokens"] for r in c.values()])), accuracy(c)[0])
            for _, c in found
            if all("prompt_tokens" in r for r in c.values())
        ]
    return {m: v for m, v in out.items() if v}


def markdown(head: Sequence[str], body: Iterable[Sequence[str]]) -> str:
    rows = ["| " + " | ".join(r) + " |" for r in (head, *body)]
    return "\n".join([rows[0], "|---|" + "---:|" * (len(head) - 1), *rows[1:]]) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.report")
    p.add_argument("runs", type=Path, nargs="+", help="run folders")
    p.add_argument("--tex", type=Path, help="also write every number for the paper to this file")
    a = p.parse_args(argv)
    files = [r / "rows.jsonl" for r in a.runs if (r / "rows.jsonl").is_file()]
    if not files:
        raise SystemExit("no rows.jsonl found")
    t = table(read(files))
    print(answers(t))
    head, body = main_table(t)
    print("### Accuracy, %\n\n" + markdown(head, body))
    if a.tex is not None:
        a.tex.write_text(tex(dict(sorted(numbers(t).items()))))


if __name__ == "__main__":
    main()
