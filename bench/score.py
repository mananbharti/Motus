"""Tables from run logs: accuracy with 95% CIs, paired tests, tokens and latency.

    python -m bench.score bench/results/<run> [--baseline uniform] [--by duration,task_type]

Confidence intervals resample videos, not questions (a video's questions are correlated):
10,000 cluster-bootstrap draws, seed 0. Each method is compared with the baseline on the same
questions: the accuracy difference with a paired cluster-bootstrap CI, and McNemar's exact
two-sided test on the discordant pairs. Failed rows (a method erroring on a video) count as
wrong and are listed. ``p(gold)``, the probability the model gives the right option, moves with
smaller changes than right or wrong does, so tuning on the dev split looks at it as well; the
headline number is always accuracy. Under each table stands how often methods that are all the
same would spread at least as far apart (``spread``): with many methods, the best of them looks
good by luck alone. Writes summary.md and summary.json next to the logs.
``--by`` also prints accuracy within each value of a question's metadata (video length,
question type, domain).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

DRAWS = 10_000


def read(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows = []
    for p in paths:
        for line in p.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def cluster_ci(groups: dict[str, list[float]], seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of the pooled mean, resampling whole groups (videos)."""
    if not groups:
        return (math.nan, math.nan)
    sums = np.array([sum(v) for v in groups.values()], dtype=np.float64)
    counts = np.array([len(v) for v in groups.values()], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(DRAWS, len(sums)))
    stats = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for ``b`` and ``c`` discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _mean(xs: Iterable[Any]) -> float | None:
    vals = [float(x) for x in xs if x is not None]
    return float(np.mean(vals)) if vals else None


def summarize(rows: list[dict[str, Any]], baseline: str = "uniform") -> list[dict[str, Any]]:
    cells: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        cells[(r["task"], r["split"], r["subtitles"], r["match"], r["method"], r["budget"])].append(
            r
        )
    out = []
    for key, rs in sorted(cells.items(), key=lambda kv: (kv[0][:4], kv[0][5], kv[0][4])):
        task, split, subs, match, method, budget = key
        by_video: dict[str, list[float]] = defaultdict(list)
        for r in rs:
            if "correct" in r:  # plan-only rows carry costs, not answers
                by_video[r["video"]].append(float(bool(r["correct"])))
        n = len(rs)
        answered = sum(len(v) for v in by_video.values())
        acc = sum(sum(v) for v in by_video.values()) / answered if answered else None
        first: dict[str, dict[str, Any]] = {}
        for r in rs:
            first.setdefault(r["video"], r)
        entry: dict[str, Any] = {
            "task": task,
            "split": split,
            "subtitles": subs,
            "match": match,
            "method": method,
            "budget": budget,
            "n": n,
            "videos": len(by_video),
            "accuracy": acc,
            "p_gold": _mean([r.get("p_gold") for r in rs]),
            "ci": cluster_ci(by_video),
            "errors": sum(1 for r in rs if "error" in r),
            "unparsed": sum(1 for r in rs if "reply" in r and r.get("pred") is None),
            "frames": _mean([len(r.get("frames", [])) for r in rs if "frames" in r]),
            "visual_tokens": _mean([r.get("visual_tokens") for r in rs]),
            "prompt_tokens": _mean([r.get("prompt_tokens") for r in rs]),
            "prep_s_per_video": _mean([r.get("prep_s") for r in first.values()]),
            "select_s": _mean([r.get("select_s") for r in rs]),
            "extract_s": _mean([r.get("extract_s") for r in rs]),
            "vlm_s": _mean([r.get("vlm_s") for r in rs]),
        }
        base = cells.get((task, split, subs, match, baseline, budget))
        if base is not None and method != baseline:
            mine = {r["qid"]: r for r in rs}
            theirs = {r["qid"]: r for r in base}
            shared = sorted(set(mine) & set(theirs))
            diff: dict[str, list[float]] = defaultdict(list)
            belief: dict[str, list[float]] = defaultdict(list)
            b = c = 0
            for qid in shared:
                p, p0 = mine[qid].get("p_gold"), theirs[qid].get("p_gold")
                if p is not None and p0 is not None:
                    belief[mine[qid]["video"]].append(p - p0)
                x, y = bool(mine[qid].get("correct")), bool(theirs[qid].get("correct"))
                diff[mine[qid]["video"]].append(float(x) - float(y))
                b += x and not y
                c += y and not x
            if shared:
                entry["vs_baseline"] = {
                    "baseline": baseline,
                    "n": len(shared),
                    "delta": sum(sum(v) for v in diff.values()) / len(shared),
                    "ci": cluster_ci(diff),
                    "wins": b,
                    "losses": c,
                    "p": mcnemar(b, c),
                    "p_gold": _mean([d for v in belief.values() for d in v]),
                    "p_gold_ci": cluster_ci(belief),
                }
        out.append(entry)
    return out


def spread(rows: list[dict[str, Any]], seed: int = 0, draws: int = 5000) -> list[dict[str, Any]]:
    """Could the methods all be the same? Per condition and budget, the gap between the best and
    the worst accuracy, and how often it is at least that wide when each video's results are
    dealt out to the methods at random. Whole videos are dealt, because a method shows most of
    a video's questions the same frames, so their answers go right and wrong together."""
    cells: dict[tuple[Any, ...], dict[str, dict[str, dict[str, Any]]]] = defaultdict(dict)
    for r in rows:
        if "correct" in r:
            key = (r["task"], r["split"], r["subtitles"], r["match"], r["budget"])
            cells[key].setdefault(r["method"], {})[r["qid"]] = r
    out = []
    for key, by_method in sorted(cells.items()):
        shared = sorted(set.intersection(*(set(v) for v in by_method.values())))
        if len(by_method) < 3 or not shared:
            continue
        names = sorted(by_method)
        videos = sorted({by_method[names[0]][q]["video"] for q in shared})
        of = np.array([videos.index(by_method[names[0]][q]["video"]) for q in shared])
        right = np.array([[bool(by_method[m][q]["correct"]) for q in shared] for m in names])
        per_video = np.stack([right[:, of == v].sum(1) for v in range(len(videos))], axis=1)
        gap = np.ptp(per_video.sum(1))
        rng = np.random.default_rng(seed)
        wide = sum(np.ptp(rng.permuted(per_video, axis=0).sum(1)) >= gap for _ in range(draws))
        entry = dict(zip(("task", "split", "subtitles", "match", "budget"), key, strict=True))
        low, high = per_video.sum(1).min() / len(shared), per_video.sum(1).max() / len(shared)
        entry |= {"methods": len(names), "n": len(shared), "lowest": float(low)}
        out.append(entry | {"highest": float(high), "p": float((wide + 1) / (draws + 1))})
    return out


def spread_text(found: list[dict[str, Any]]) -> str:
    lines = ["", "Could the methods all be the same?", ""]
    for e in found:
        lines.append(
            f"- N = {e['budget']} ({e['subtitles']}, {e['match']}): {e['methods']} methods from "
            f"{100 * e['lowest']:.1f} to {100 * e['highest']:.1f}% on {e['n']} questions. Methods "
            f"that are all the same spread this far or further {100 * e['p']:.0f}% of the time."
        )
    return "\n".join(lines) + "\n" if found else ""


def _f(x: float | None, fmt: str) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, fmt)


def markdown(summary: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    cond = None
    for e in summary:
        c = (e["task"], e["split"], e["subtitles"], e["match"])
        if c != cond:
            cond = c
            lines += [
                "",
                f"### {e['task']} {e['split']}, subtitles: {e['subtitles']}, matched {e['match']}",
                "",
                "| method | N | questions | accuracy % [95% CI] | vs baseline, points [95% CI] | "
                "wins/losses | McNemar p | p(gold) % | vs baseline [95% CI] | visual tok/q | "
                "prompt tok/q | prep s/video | select s/q | extract s/q | VLM s/q |",
                "|---|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        lo, hi = e["ci"]
        acc = "-"
        if e["accuracy"] is not None:
            acc = f"{100 * e['accuracy']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
        vs = e.get("vs_baseline")
        if vs:
            dlo, dhi = vs["ci"]
            delta = f"{100 * vs['delta']:+.1f} [{100 * dlo:+.1f}, {100 * dhi:+.1f}]"
            wl, p = f"{vs['wins']}/{vs['losses']}", f"{vs['p']:.3f}"
        else:
            delta, wl, p = "-", "-", "-"
        belief = "-"
        if vs and vs["p_gold"] is not None:
            plo, phi = vs["p_gold_ci"]
            belief = f"{100 * vs['p_gold']:+.1f} [{100 * plo:+.1f}, {100 * phi:+.1f}]"
        gold = "-" if e["p_gold"] is None else f"{100 * e['p_gold']:.1f}"
        flags = ""
        if e["errors"]:
            flags += f" ({e['errors']} failed)"
        if e["unparsed"]:
            flags += f" ({e['unparsed']} unparsed)"
        lines.append(
            f"| {e['method']}{flags} | {e['budget']} | {e['n']} | {acc} | {delta} | {wl} | {p} | "
            f"{gold} | {belief} | "
            f"{_f(e['visual_tokens'], '.0f')} | {_f(e['prompt_tokens'], '.0f')} | "
            f"{_f(e['prep_s_per_video'], '.2f')} | {_f(e['select_s'], '.3f')} | "
            f"{_f(e['extract_s'], '.2f')} | {_f(e['vlm_s'], '.2f')} |"
        )
    return "\n".join(lines).strip() + "\n"


def breakdown(rows: list[dict[str, Any]], field: str) -> str:
    """Accuracy per method and budget within each value of the metadata ``field``."""
    cells: dict[tuple[Any, ...], dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    sizes: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if "correct" not in r:
            continue
        value = str(r["meta"].get(field, "-"))
        cell = (r["task"], r["split"], r["subtitles"], r["match"], r["budget"], r["method"])
        cells[cell][value].append(bool(r["correct"]))
        sizes[value].add(r["qid"])
    values = sorted(sizes, key=lambda v: (-len(sizes[v]), v))
    lines: list[str] = []
    seen = None
    for key in sorted(cells):
        task, split, subs, match, budget, method = key
        if key[:4] != seen:
            seen = key[:4]
            lines += [
                "",
                f"### {task} {split}, subtitles: {subs}, matched {match}: accuracy % by {field}",
                "",
                "| N | method | " + " | ".join(f"{v} ({len(sizes[v])})" for v in values) + " |",
                "|---:|---|" + "---:|" * len(values),
            ]
        got = cells[key]
        shown = (f"{100 * float(np.mean(got[v])):.0f}" if v in got else "-" for v in values)
        lines.append(f"| {budget} | {method} | " + " | ".join(shown) + " |")
    return "\n".join(lines).strip() + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.score")
    p.add_argument("runs", type=Path, nargs="+", help="run folders (or .jsonl files)")
    p.add_argument("--baseline", default="uniform")
    p.add_argument("--by", type=lambda s: s.split(","), default=[], metavar="FIELD[,FIELD]")
    a = p.parse_args(argv)
    files = []
    for r in a.runs:
        if r.is_file():
            files.append(r)
        elif (r / "rows.jsonl").is_file():
            files.append(r / "rows.jsonl")
        elif (r / "plans.jsonl").is_file():
            files.append(r / "plans.jsonl")
    if not files:
        raise SystemExit("no .jsonl logs found")
    rows = read(files)
    summary = summarize(rows, a.baseline)
    md = markdown(summary) + spread_text(spread(rows))
    if len(a.runs) == 1 and a.runs[0].is_dir():
        (a.runs[0] / "summary.md").write_text(md)
        (a.runs[0] / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(md)
    for field in a.by:
        print(breakdown(rows, field))


if __name__ == "__main__":
    main()
