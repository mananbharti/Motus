"""The answers to ``bench/PROTOCOL.md``, and all tables, from run logs alone.

    python -m bench.report bench/results/test-2b-*                   # prints the answers
    python -m bench.report bench/results/test-2b-* --tex test.tex    # every number, for LaTeX

A text names its numbers (``\\n{acc/screens/scout-320/8}``) and this writes what they are, so
none is typed by hand. Differences are paired by question, intervals resample whole videos
(``bench.score``), and the exact McNemar tests are corrected by Holm's method within each
question of the protocol.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from bench.data import datasets
from bench.methods import CONTEXT, SPEECH
from bench.score import cluster_ci, mcnemar, read
from bench.tasks import MADE

Rows = dict[tuple[str, str, int], dict[str, dict[str, Any]]]  # (task, method, N) -> qid -> row

OURS, EVEN, NO_LOOKS = "scout-320", "uniform-320", "motus-fast-320"
TOOLS = ("videoctx-320", "claude-real-video-320")
HEARD = CONTEXT  # how MOTUS prints speech; the others are judged by the better of
LAYOUTS = (SPEECH, CONTEXT)  # these two, in question 6
MARGIN = 0.03  # question 3: how much worse still counts as no price
ELSEWHERE = ("videomme", "egoschema")  # its tasks
CURVES = (OURS, EVEN, "claude-real-video-320", "videoctx-320", NO_LOOKS)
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
    "blind": "No frames, the question alone",
}
TASKS = {
    "screens": "Screens (synthetic)",
    "sites": "Real websites",
    "videomme": "Video-MME",
    "egoschema": "EgoSchema",
    "talks": "Talks (synthetic)",
}
KINDS = {
    "screens": "Screens",
    "egoschema": "EgoSchema",
    "short": "Video-MME, short",
    "medium": "Video-MME, medium",
    "long": "Video-MME, long",
}
PARTS = {"seconds": "seconds in front", "kind": "what the person does", "codec": "format"}
SURE = 0.8  # belief in an answer at which nobody asks again; set on the dev split


def table(rows: Iterable[dict[str, Any]], subtitles: str = "none") -> Rows:
    """Rows by task, method and budget; only those of one condition."""
    out: Rows = defaultdict(dict)
    for r in rows:
        if "correct" in r and r["subtitles"] == subtitles and r["match"] == "tokens":
            out[r["task"], r["method"], r["budget"]][r["qid"]] = r
    return out


def ceilings(rows: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Accuracy of the ``oracle`` methods, which are given the right moment: by frame size, and
    by that and what is on the screen."""
    found: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        if "correct" in r and r["method"].startswith("oracle"):
            found[r["method"]].append(bool(r["correct"]))
            if "kind" in r["meta"]:
                found[f"{r['method']}/{r['meta']['kind']}"].append(bool(r["correct"]))
    return {m: float(np.mean(right)) for m, right in found.items()}


def doubled(t: Rows) -> bool:
    """Whether these are answers on EgoSchema's test videos, some of which are there twice."""
    cells = (c for (task, *_), c in t.items() if task == "egoschema")
    return any(r["split"] == "test" for c in cells for r in c.values())


def once(t: Rows, task: str = "egoschema") -> Rows:
    """The same without the ``task``'s test videos that are among the development videos too, under
    another name, and with files of the same content counted as one video."""

    def content(video: str) -> str:
        return datasets.checksum(f"{task}/videos/{video}.mp4")

    split = json.loads((datasets.SPLITS_DIR / f"{task}_v1.json").read_text(encoding="utf-8"))
    known = {content(v) for v in split["dev"]}
    out: Rows = {}
    for key, cell in t.items():
        if key[0] == task:
            named = {q: r | {"video": content(r["video"])} for q, r in cell.items()}
            cell = {q: r for q, r in named.items() if r["video"] not in known}
        out[key] = cell
    return out


def in_all(cells: Sequence[dict[str, Any]]) -> list[str]:
    """The questions that every cell has, in one order: the draws for an interval follow it, and
    a set has another one in every run of Python."""
    return sorted(set.intersection(*(set(c) for c in cells)))


def ask_again(t: Rows, task: str, method: str, start: int = 8, most: int = 32) -> None:
    """Add what an agent gets that asks once more, for twice the frames, for as long as the
    model's belief in its answer is below ``SURE``: ``<method>-asks`` at budget ``most``.

    Its rows are put together from runs whose larger budgets keep the frames of the smaller ones
    (``<method>-again``). ``prompt_tokens`` counts every call in full, ``new_tokens`` only what
    was not in an earlier call: the new frames, and the question again.
    """
    budgets = [n for n in (4, 8, 16, 32, 64) if start <= n <= most]
    cells = [t.get((task, f"{method}-again", n), {}) for n in budgets]
    for q in in_all(cells):
        asked = [c[q] for c in cells]
        if any("p" not in r for r in asked):
            continue
        a, b = asked[0], asked[-1]
        more = len(b["frames"]) - len(a["frames"])
        each = (b["prompt_tokens"] - a["prompt_tokens"]) / more if more else 0.0
        question = a["prompt_tokens"] - each * len(a["frames"])
        paid = fresh = 0.0
        for calls, r in enumerate(asked, 1):
            paid += r["prompt_tokens"]
            fresh += r["prompt_tokens"] if calls == 1 else question
            if calls > 1:
                fresh += r["prompt_tokens"] - asked[calls - 2]["prompt_tokens"]
            if max(r["p"].values()) >= SURE or calls == len(asked):
                t[task, f"{method}-asks", most][q] = {
                    **{k: r[k] for k in ("video", "correct", "meta", "frames")},
                    **{"prompt_tokens": paid, "new_tokens": fresh, "calls": calls},
                }
                break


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
        for q in in_all(cells):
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
    """The comparisons of the protocol's questions, all but the third."""

    def all_of(task: str, a: str, others: Sequence[str]) -> list[Versus]:
        found = [versus(t, task, a, b, n) for b in others for n in (8, 16)]
        return [v for v in found if v is not None]

    def heard(b: str, n: int) -> Versus | None:
        """Against ``b`` with the layout of speech that does better for it on this very set."""
        cells = {k: t[k] for x in LAYOUTS if t.get(k := ("talks", f"{b}{x}", n))}
        if not cells:
            return None
        better = max(cells, key=lambda k: accuracy(cells[k])[0])
        return versus(t, "talks", f"{OURS}{HEARD}", better[1], n)

    said = [heard(b, n) for b in (EVEN, *TOOLS) for n in (8, 16)]
    return {
        "1. Brief events": all_of("screens", OURS, [EVEN]),
        "2. Published tools": all_of("screens", OURS, TOOLS),
        "4. What looking is worth": all_of("screens", OURS, [NO_LOOKS]),
        "5. The first allocator": all_of("videomme", "motus", ["uniform"]),
        "6. What is said": [v for v in said if v is not None],
        "7. Real websites": all_of("sites", OURS, [EVEN, *TOOLS]),
    }


def answers(t: Rows) -> str:
    lines = []
    for title, found in families(t).items():
        if found:
            fixed = holm([v.p for v in found])
            lines += [f"### {title}", "", HEAD]
            lines += [_line(v, p) for v, p in zip(found, fixed, strict=True)] + [""]
    price = pooled(t, ELSEWHERE, OURS, EVEN, (8, 16))
    if price is not None:
        lines += [
            "### 3. No price elsewhere",
            "",
            f"Video-MME and EgoSchema together, averaged over N = 8 and 16: {_price(price)}",
            "",
        ]
        again = pooled(once(t), ELSEWHERE, OURS, EVEN, (8, 16)) if doubled(t) else None
        if again is not None:
            lines += [
                "Without EgoSchema's test videos that are among the development videos too, and "
                f"with two files of the same content counted as one video: {_price(again)}",
                "",
            ]
    return "\n".join(lines)


def _price(p: Pooled) -> str:
    ok = "yes" if p.low > -MARGIN else "not shown"
    return (
        f"{p.n} questions on {p.videos} videos, {OURS} minus {EVEN} is {points(p.delta, True)} "
        f"points [{points(p.low, True)}, {points(p.high, True)}]. At most {100 * MARGIN:.0f} "
        f"points worse? {ok}."
    )


def accuracy(cell: dict[str, dict[str, Any]]) -> tuple[float, float, float]:
    by_video: dict[str, list[float]] = defaultdict(list)
    for r in cell.values():
        by_video[r["video"]].append(float(bool(r["correct"])))
    low, high = cluster_ci(by_video)
    return float(np.mean([x for v in by_video.values() for x in v])), low, high


def _seen(r: dict[str, Any]) -> bool:
    """Whether one of the frames falls within the event asked about."""
    return any(float(r["meta"]["t0"]) <= x < float(r["meta"]["t1"]) for x, _ in r["frames"])


def caught(cell: dict[str, dict[str, Any]], seconds: float | None = None) -> float | None:
    """The share of the recordings' events that had at least one frame in them."""
    hits = [
        _seen(r)
        for r in cell.values()
        if "frames" in r and seconds in (None, float(r["meta"]["seconds"]))
    ]
    return float(np.mean(hits)) if hits else None


def by_sight(cell: dict[str, dict[str, Any]]) -> dict[tuple[bool, str], list[bool]]:
    """The answers by whether a frame showed the event, and by kind (``all`` for every kind)."""
    out: dict[tuple[bool, str], list[bool]] = defaultdict(list)
    for r in cell.values():
        if "frames" in r:
            for kind in ("all", str(r["meta"].get("kind"))):
                out[_seen(r), kind].append(bool(r["correct"]))
    return out


def main_table(
    t: Rows, budgets: Sequence[int] = (8, 16), speech: str = "", only: Collection[str] = NAMES
) -> tuple[list[str], list[list[str]]]:
    """Every method's accuracy on every set, or those of ``only`` some; ``speech`` is the ending of
    those shown it."""
    tasks = [k for k in TASKS if any(key[0] == k for key in t)]
    head = ["Method", *(f"{TASKS[k]}, N = {n}" for k in tasks for n in budgets)]
    body = []
    for method, name in ((f"{m}{speech}", name) for m, name in NAMES.items() if m in only):
        cells = []
        for task in tasks:
            for n in budgets:
                cell = t.get((task, method, n))
                cells.append(points(accuracy(cell)[0]) if cell else "--")
        if any(c != "--" for c in cells):
            body.append([name, *cells])
    return head, body


def by_part(
    t: Rows,
    task: str,
    part: str,
    budgets: Sequence[int] = (8, 16),
    only: Collection[str] = NAMES,
) -> tuple[list[str], list[list[str]]]:
    """For recordings: right answers in %, and in brackets the % of events with a frame in them, by
    how long the event was there, what the person does, or the format of the recording."""
    of = {(m, n): t[task, m, n] for m in NAMES for n in budgets if t.get((task, m, n))}
    known = {str(r["meta"][part]) for cell in of.values() for r in cell.values()}
    values = sorted(known, key=float if part == "seconds" else str)
    body = []
    for (method, n), cell in of.items():
        if method not in only:
            continue
        cells = []
        for value in ("all", *values):
            some = {q: r for q, r in cell.items() if value in ("all", str(r["meta"][part]))}
            share = caught(some)
            seen = "" if share is None else f" ({100 * share:.0f})"
            cells.append(f"{100 * accuracy(some)[0]:.0f}{seen}" if some else "--")
        body.append([NAMES[method], str(n), *cells])
    names = {"h264": "H.264", "vp8": "VP8"}
    ending = " s" if part == "seconds" else ""
    return ["Method", "N", "All", *(names.get(v, v + ending) for v in values)], body


def numbers(t: Rows) -> dict[str, str]:
    """Everything a text may name, as it should be printed."""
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
        if all("calls" in r for r in cell.values()):
            out[f"new/{at}"] = f"{np.mean([r['new_tokens'] for r in cell.values()]):,.0f}"
            out[f"calls/{at}"] = f"{np.mean([r['calls'] for r in cell.values()]):.1f}"
        kinds: dict[str, list[bool]] = defaultdict(list)
        for r in cell.values():  # long, medium or short, or what is on the screen
            kinds[str(r["meta"].get("duration") or r["meta"].get("kind"))].append(r["correct"])
        if len(kinds) > 1:
            out |= {f"acc/{at}/{k}": points(float(np.mean(v))) for k, v in kinds.items()}
        if task in MADE:
            for seconds in (None, *sorted({float(r["meta"]["seconds"]) for r in cell.values()})):
                share = caught(cell, seconds)
                where = at if seconds is None else f"{at}/{seconds:g}"
                if share is not None:
                    out[f"caught/{where}"] = f"{100 * share:.0f}"
            for (seen, kind), right in by_sight(cell).items():
                name = f"{'read' if seen else 'guessed'}/{at}" + (
                    "" if kind == "all" else f"/{kind}"
                )
                out[name], out[f"{name}/of"] = f"{100 * np.mean(right):.0f}", f"{len(right):,}"
    pairs = {(OURS, m) for _, m, _ in t} | {("motus", "uniform"), ("scout", "uniform")}
    pairs |= {(f"{OURS}{HEARD}", m) for _, m, _ in t} | {(f"{OURS}-asks", m) for _, m, _ in t}
    for task, n in sorted({(k, n) for k, _, n in t}):
        for a, b in sorted(pairs):
            v = versus(t, task, a, b, n) if a != b else None
            if v is not None:
                out |= _printed(v, f"{task}/{a}/{b}/{n}")
    for title, found in families(t).items():
        for v, p in zip(found, holm([v.p for v in found]), strict=True):
            out[f"holm/{v.task}/{v.a}/{v.b}/{v.budget}"] = _p(p)
            if title.startswith("6"):  # whichever layout of speech it was shown
                method, layout = v.b.split("+")
                at = f"six/{method}/{v.budget}"
                out[f"{at}/theirs"], out[f"{at}/layout"] = points(v.acc_b), layout
                out[f"{at}/diff"] = points(v.delta, True)
                out[f"{at}/ci"] = f"[{points(v.low, True)}, {points(v.high, True)}]"
                out[f"{at}/wins"] = f"{v.wins}/{v.losses}"
                out[f"{at}/p"], out[f"{at}/holm"] = _p(v.p), _p(p)
    for at, rows in [("", t), *([("once/", once(t))] if doubled(t) else [])]:
        price = pooled(rows, ELSEWHERE, OURS, EVEN, (8, 16))
        if price is not None:
            out[f"{at}pooled/diff"] = points(price.delta, True)
            out[f"{at}pooled/ci"] = f"[{points(price.low, True)}, {points(price.high, True)}]"
            out[f"{at}pooled/questions"] = f"{price.n:,}"
            out[f"{at}pooled/videos"] = f"{price.videos:,}"
        for (task, m, n), cell in rows.items():
            if at and task == "egoschema":
                out[f"{at}acc/{task}/{m}/{n}"] = points(accuracy(cell)[0])
                out[f"{at}questions/{task}/{m}/{n}"] = f"{len(cell):,}"
                out[f"{at}videos/{task}/{m}/{n}"] = f"{len({r['video'] for r in cell.values()}):,}"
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

    for k in found:  # names of methods, tasks and kinds come from files
        if not re.fullmatch(r"[\w/.,+ @-]+", k, re.ASCII):
            raise ValueError(f"not a name for LaTeX: {k!r}")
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


def seconds(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, str], dict[str, float]]:
    """By kind of video and method, from a ``--plan-only`` run on an idle machine with an empty
    cache: the median seconds before the model gets its frames, for the ``first`` question about
    a video and for one ``later``, and of the first the part that is ``analysis``."""
    by_video: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(dict)
    for r in rows:
        if r.get("prep_s") is not None and "extract_s" in r:
            kind = r["meta"].get("duration", r["task"])
            later = r["select_s"] + r["extract_s"]
            by_video[kind, r["method"]].setdefault(r["video"], [r["prep_s"], later])
    out = {}
    for key, videos in by_video.items():
        prep, later = (np.array(x) for x in zip(*videos.values(), strict=True))
        out[key] = {
            "first": float(np.median(prep + later)),
            "later": float(np.median(later)),
            "analysis": float(np.median(prep)),
            "videos": len(videos),
        }
    return out


def times_table(
    found: dict[tuple[str, str], dict[str, float]], only: Collection[str] = NAMES
) -> tuple[list[str], list[list[str]]]:
    """Seconds before the first answer about a video can start."""
    kinds = [k for k in KINDS if any(key[0] == k for key in found)]
    head = ["Method", *(KINDS[k] for k in kinds)]
    body = []
    for method, name in ((m, name) for m, name in NAMES.items() if m in only):
        cells = [found.get((k, method)) for k in kinds]
        if any(cells):
            body.append([name, *(f"{c['first']:.1f}" if c else "--" for c in cells)])
    return head, body


def answering(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, str, int], float]:
    """Median seconds that the model took for an answer, by set, method and budget."""
    took = defaultdict(list)
    for r in rows:
        if r.get("vlm_s") is not None:
            took[r["task"], r["method"], r["budget"]].append(r["vlm_s"])
    return {k: float(np.median(v)) for k, v in took.items()}


def plot(t: Rows, task: str) -> str:
    """The ``CURVES`` as pgfplots lines, for the inside of an axis; each has its own style."""
    found = curves(t, task, CURVES)
    lines = ["% Written by bench/report.py from the run logs; do not edit."]
    for i, m in enumerate(CURVES, 1):
        if m in found:
            at = " ".join(f"({tokens:.0f},{100 * acc:.1f})" for tokens, acc in found[m])
            line = rf"\addplot[series {i}] coordinates {{{at}}};"
            lines.append(rf"{line} \addlegendentry{{{NAMES[m]}}}")
    return "\n".join(lines) + "\n"


def markdown(head: Sequence[str], body: Iterable[Sequence[str]]) -> str:
    rows = ["| " + " | ".join(r) + " |" for r in (head, *body)]
    return "\n".join([rows[0], "|---|" + "---:|" * (len(head) - 1), *rows[1:]]) + "\n"


def between(page: str, mark: str, table: Callable[..., tuple[list[str], list[list[str]]]]) -> str:
    """The Markdown ``page`` with the table between its two marks, ``<!-- results:start -->`` and
    ``<!-- results:end -->``. The first may name the methods to show:
    ``<!-- results:start scout-320 uniform-320 -->``."""
    first, last = f"<!-- {mark}:start", f"<!-- {mark}:end -->"
    places = re.findall(rf"{re.escape(first)}([^>]*)-->\n.*?{re.escape(last)}", page, re.S)
    if len(places) != 1:
        raise ValueError(f"no place for {mark}")
    only = places[0].split()
    if unknown := set(only) - set(NAMES):
        raise ValueError(f"unknown methods: {', '.join(sorted(unknown))}")
    start = page.index("-->\n", page.index(first)) + len("-->\n")
    return f"{page[:start]}\n{markdown(*table(only=only or NAMES))}\n{page[page.index(last) :]}"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.report")
    p.add_argument("runs", type=Path, nargs="+", help="run folders, all of one model")
    p.add_argument(
        "--timed",
        type=Path,
        action="append",
        default=[],
        metavar="RUN",
        help="a run on an idle machine, read for its times only; may be given again",
    )
    p.add_argument("--tex", type=Path, help="also write every number to this file, for LaTeX")
    p.add_argument("--plot", type=Path, help="and accuracy on screens against tokens to this one")
    p.add_argument("--prefix", default="", help="goes before the names and marks, e.g. 8b/")
    p.add_argument(
        "--into",
        type=Path,
        action="append",
        default=[],
        metavar="PAGE",
        help="also put the tables into this Markdown file; may be given again",
    )
    a = p.parse_args(argv)
    files = [r / "rows.jsonl" for r in a.runs if (r / "rows.jsonl").is_file()]
    if not files:
        raise SystemExit("no rows.jsonl found")
    plans = [r / "plans.jsonl" for r in (*a.runs, *a.timed) if (r / "plans.jsonl").is_file()]
    timed = seconds(read(plans))
    answered = answering(read(r / "rows.jsonl" for r in a.timed if (r / "rows.jsonl").is_file()))
    t, heard = table(read(files)), table(read(files), "budgeted")
    for method in (OURS, EVEN):
        ask_again(t, "screens", method)
    print(answers(t))
    print("### Accuracy, %\n\n" + markdown(*main_table(t)))
    if any(task == "sites" for task, *_ in t):
        for part, name in PARTS.items():
            print(f"### Real websites by {name}: % right (% of events on a frame)\n")
            print(markdown(*by_part(t, "sites", part)))
    if heard:
        print("## With matching speech, from the same tokens\n\n" + answers(heard))
        for layout in LAYOUTS:
            head, body = main_table(heard, speech=layout)
            if body:
                print(f"### Accuracy, % ({layout})\n\n" + markdown(head, body))
        print("### Without it in the prompt, %\n\n" + markdown(*main_table(heard)))
    if timed:
        print("### Seconds before the first answer, median\n\n" + markdown(*times_table(timed)))
    if answered:
        head = ["Set", "Method", "N", "Seconds"]
        body = [[task, m, str(n), f"{s:.2f}"] for (task, m, n), s in sorted(answered.items())]
        print("### Seconds the model takes to answer, median\n\n" + markdown(head, body))
    if a.tex is not None:
        found = numbers(t) | {f"heard/{k}": v for k, v in numbers(heard).items()}
        found |= {f"ceiling/{m}": points(v) for m, v in ceilings(read(files)).items()}
        for (kind, m), took in timed.items():
            found[f"videos/{kind}/{m}"] = f"{took['videos']:.0f}"
            for part in ("first", "later", "analysis"):
                found[f"{part}/{kind}/{m}"] = f"{took[part]:.1f}"
        found |= {f"answer/{task}/{m}/{n}": f"{s:.1f}" for (task, m, n), s in answered.items()}
        a.tex.write_text(tex({a.prefix + k: v for k, v in sorted(found.items())}))
    if a.plot is not None:
        a.plot.write_text(plot(t, "screens"))
    for path in a.into:
        page = path.read_text(encoding="utf-8")
        try:  # the marks for a second model have its prefix: <!-- 8b/results:start -->
            page = between(page, f"{a.prefix}results", partial(main_table, t))
            for part in PARTS:
                if f"<!-- {a.prefix}{part}:start" in page:
                    table_of = partial(by_part, t, "sites", part)
                    page = between(page, f"{a.prefix}{part}", table_of)
            if timed and "<!-- times:start" in page:
                page = between(page, "times", partial(times_table, timed))
        except ValueError as e:
            raise SystemExit(f"{path}: {e}") from None
        path.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
