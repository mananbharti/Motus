"""Read a ``bench.moments`` run: which frame of a stretch to show, and what finds the stretches.

    python -m bench.moments_score bench/results/<run>

Two tables, both in points of p(gold), the probability the model gives the right option:

- Frame of a stretch: each way of picking one frame per slice, against the slice's middle frame.
- Signals: for each signal, the slices are ranked by it within each video. ``lift`` is how much
  more a frame from the top quarter of slices helps than one from an average slice; ``rank
  corr.`` is Spearman's correlation between signal and p(gold) over the slices. A signal that
  says nothing about a question (no transcript, no match, all slices equal) skips it.

Intervals are 95% cluster bootstraps over videos, as in ``bench.score``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from bench.methods import Motus
from bench.score import cluster_ci, read
from bench.tasks import Question, load
from motus.allocator import softplus
from motus.index import VideoIndex
from motus.shares import place_density
from motus.transcript import Transcript, read_subtitle_file, relevance

F64 = npt.NDArray[np.float64]


def _per_slice(t: F64, x: F64, edges: F64, how: str = "mean") -> F64:
    out = np.zeros(edges.size - 1)
    for k in range(out.size):
        v = x[(t >= edges[k]) & (t < edges[k + 1])]
        v = v[np.isfinite(v)]
        if v.size:
            out[k] = v.max() if how == "max" else v.sum() if how == "sum" else v.mean()
    return out


def _rarity(ix: VideoIndex) -> F64:
    common = ix.commonness()
    out: F64 = np.zeros(ix.t.size) if common is None else common**-0.5
    return out


def signals(
    q: Question, fast: VideoIndex, full: VideoIndex | None, tr: Transcript | None, slices: int
) -> dict[str, F64]:
    """What each signal says about every slice of ``q``'s video."""
    edges = np.linspace(0.0, fast.duration_s, slices + 1)
    seen = ~fast.hidden
    t, novelty = fast.t[seen], np.nan_to_num(fast.novelty[seen])
    out = {
        "novelty (packets)": _per_slice(t, softplus(novelty), edges),
        "highest peak": _per_slice(t, novelty, edges, "max"),
        "keyframes": _per_slice(t, fast.key[seen].astype(np.float64), edges, "sum"),
        "spatial detail": _per_slice(t, fast.spatial[seen], edges),
        "rare picture": _per_slice(t, _rarity(fast)[seen], edges),
        "nearer the middle": -np.abs(np.arange(slices) - (slices - 1) / 2),
        "later": np.arange(slices, dtype=np.float64),
    }
    if full is not None:
        shown = ~full.hidden
        with_motion = softplus(np.nan_to_num(full.novelty[shown]))
        out["novelty (with motion)"] = _per_slice(full.t[shown], with_motion, edges)
    points = fast.audio_points
    at = np.array([p.t for p in points], dtype=np.float64)
    out["audio changes"] = _per_slice(at, np.ones(at.size), edges, "sum")
    place = place_density(t, q.question, fast.duration_s)
    if place is not None:
        out["place named in question"] = _per_slice(t, place, edges)
    if tr is not None:
        starts = np.array([c.t0 for c in tr.cues], dtype=np.float64)
        length = np.array([len(c.text) for c in tr.cues], dtype=np.float64)
        out["amount of speech"] = _per_slice(starts, length, edges, "sum")
        query = q.question + "\n" + "\n".join(q.options)
        out["speech matches question"] = _per_slice(t, relevance(tr, query, t), edges)
    return out


def ranks(x: F64) -> F64:
    """Ranks from 0, ties sharing their mean rank."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    out: F64 = ((ends - counts + ends - 1) / 2)[inverse]
    return out


def agreement(x: F64, y: F64) -> tuple[float, float] | None:
    """(lift, rank correlation) of signal ``x`` with usefulness ``y`` over slices; None when
    either is flat. Slices tied at the edge of the top quarter share its last places."""
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    r = ranks(x)
    places = x.size / 4
    weight = np.zeros(x.size)
    for v in np.unique(x)[::-1]:
        tied = x == v
        weight[tied] = min(1.0, places / tied.sum())
        places -= weight[tied].sum()
        if places <= 1e-9:
            break
    lift = float((weight * y).sum() / weight.sum() - y.mean())
    return lift, float(np.corrcoef(r, ranks(y))[0, 1])


def _grouped(pairs: list[tuple[str, float]]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for video, x in pairs:
        out[video].append(x)
    return out


def by_kind(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each way of picking a slice's frame against its middle frame, paired by slice."""
    cell = {(r["qid"], r["slice"], r["kind"]): r for r in rows if r["slice"] is not None}
    out = []
    for kind in sorted({k for _, _, k in cell}, key=lambda k: (k != "middle", k)):
        mine = [r for (_, _, k), r in cell.items() if k == kind and r["p_gold"] is not None]
        diffs = []
        for r in mine:
            base = cell.get((r["qid"], r["slice"], "middle"))
            if base is not None and base["p_gold"] is not None:
                diffs.append((r["video"], r["p_gold"] - base["p_gold"]))
        out.append(
            {
                "kind": kind,
                "n": len(mine),
                "p_gold": float(np.mean([r["p_gold"] for r in mine])),
                "vs_middle": float(np.mean([d for _, d in diffs])),
                "ci": cluster_ci(_grouped(diffs)),
            }
        )
    return out


def by_signal(
    rows: list[dict[str, Any]], said: dict[str, dict[str, F64]], slices: int
) -> list[dict[str, Any]]:
    """Every signal's lift and rank correlation; ``said`` maps question -> signal -> slices."""
    seen: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    video = {}
    for r in rows:
        if r["slice"] is not None and r["p_gold"] is not None:
            seen[r["qid"]][r["slice"]].append(r["p_gold"])
            video[r["qid"]] = r["video"]
    lifts: dict[str, list[tuple[str, float]]] = defaultdict(list)
    corrs: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for qid, found in seen.items():
        if len(found) < slices or qid not in said:
            continue  # a slice without frames: leave the question out rather than guess
        y = np.array([np.mean(found[k]) for k in range(slices)])
        for name, x in said[qid].items():
            if (got := agreement(x, y)) is not None:
                lifts[name].append((video[qid], got[0]))
                corrs[name].append((video[qid], got[1]))
    out = []
    for name, pairs in lifts.items():
        out.append(
            {
                "signal": name,
                "questions": len(pairs),
                "lift": float(np.mean([x for _, x in pairs])),
                "lift_ci": cluster_ci(_grouped(pairs)),
                "corr": float(np.mean([x for _, x in corrs[name]])),
                "corr_ci": cluster_ci(_grouped(corrs[name])),
            }
        )
    return sorted(out, key=lambda e: -e["lift"])


def table(kinds: list[dict[str, Any]], found: list[dict[str, Any]], blind: float) -> str:
    def points(x: float) -> str:
        return f"{100 * x:+.1f}"

    lines = [
        f"p(gold) with no frame at all: {100 * blind:.1f}",
        "",
        "| frame of the slice | n | p(gold) % | vs middle, points [95% CI] |",
        "|---|---:|---:|---|",
    ]
    for e in kinds:
        lo, hi = e["ci"]
        versus = "-" if e["kind"] == "middle" else f"{points(e['vs_middle'])} [{points(lo)}, "
        versus += "" if e["kind"] == "middle" else f"{points(hi)}]"
        lines.append(f"| {e['kind']} | {e['n']} | {100 * e['p_gold']:.1f} | {versus} |")
    lines += [
        "",
        "| signal | questions | lift of its top quarter, points [95% CI] | rank corr. [95% CI] |",
        "|---|---:|---|---|",
    ]
    for e in found:
        (a, b), (c, d) = e["lift_ci"], e["corr_ci"]
        lines.append(
            f"| {e['signal']} | {e['questions']} | {points(e['lift'])} [{points(a)}, {points(b)}] "
            f"| {e['corr']:+.3f} [{c:+.3f}, {d:+.3f}] |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.moments_score")
    p.add_argument("run", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--cache", type=Path, default=Path("bench/cache"))
    a = p.parse_args(argv)
    args = json.loads((a.run / "run.json").read_text())["args"]
    rows = [r for r in read([a.run / "rows.jsonl"]) if r["kind"] != "finished"]
    asked = {r["qid"] for r in rows}
    questions = load(args["task"], args["split"], a.data, args["durations"]).questions
    fast = Motus("motus-fast", a.cache, detail="fast")
    full = Motus("motus", a.cache)
    said: dict[str, dict[str, F64]] = {}
    for q in questions:
        if q.qid in asked:
            tr = read_subtitle_file(q.subtitles, source="dataset") if q.subtitles else None
            said[q.qid] = signals(q, fast.index(q), full.index(q), tr, args["slices"])
    blind = [r["p_gold"] for r in rows if r["kind"] == "blind" and r["p_gold"] is not None]
    kinds, found = by_kind(rows), by_signal(rows, said, args["slices"])
    text = table(kinds, found, float(np.mean(blind)))
    print(text)
    (a.run / "summary.md").write_text(text + "\n")
    body = {"blind": float(np.mean(blind)), "kinds": kinds, "signals": found}
    (a.run / "summary.json").write_text(json.dumps(body, indent=1) + "\n")


if __name__ == "__main__":
    main()
