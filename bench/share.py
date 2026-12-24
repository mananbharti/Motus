"""Get finished runs ready to be passed on: read the answers again, cut what belongs to a dataset.

    python -m bench.share bench/results/test-2b-*

Models like to repeat the option they choose, and the terms of Video-MME forbid passing on any part
of it, its right answers included. Which letter a model chose gives those away as soon as one
knows that it was right. So for questions that aren't ours, what stays of an answer is whether it
was right, and how much of the model's belief lay on the right letter. The full rows go to
``bench/cache/full``, which git ignores, and are taken from there when this runs again. Reading
them again matters after the reader in ``bench.prompt`` was corrected: how many answers that
changes is printed, but not in whose favour.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

from bench.prompt import parse_answer
from bench.run import KEY
from bench.tasks import MADE, Question, load

CUT = "…"  # stands for what was left out


def is_cut(row: dict[str, Any]) -> bool:
    """Whether the words are gone; "B …" is how they were cut at first."""
    return row.get("reply", "")[-1:] == CUT and len(row["reply"]) <= 3


def reading(row: dict[str, Any], cut: bool) -> tuple[Any, ...]:
    """How an answer was read, as far as a row still tells that was ``cut``."""
    pred = row.get("pred")
    return pred is None if cut else pred, row.get("correct")


def read_again(row: dict[str, Any], q: Question) -> dict[str, Any]:
    """The row with its reply read by today's rules."""
    if "reply" not in row:
        return row
    pred = parse_answer(row["reply"], q.options)
    return {**row, "pred": pred, "correct": pred == q.answer}


def cut(row: dict[str, Any]) -> dict[str, Any]:
    """The row without the dataset's words, and without a letter to tell the right one by."""
    if "reply" not in row or row["task"] in MADE:
        return row
    out = {k: v for k, v in row.items() if k not in ("gold", "p")}
    return out | {"reply": CUT, "pred": row["pred"] and CUT}


def share(run: Path, data: Path, full: Path) -> Counter[str]:
    """Rewrites a run's rows. What it replaces is kept in ``full``."""

    @cache
    def questions(task: str, split: str) -> dict[str, Question]:
        return {q.qid: q for q in load(task, split, data).questions}

    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(row[k] for k in KEY)

    rows = [json.loads(x) for x in (run / "rows.jsonl").read_text().splitlines()]
    kept = full / run.name / "rows.jsonl"
    whole = {}
    if kept.exists():
        whole = {key(r): r for r in map(json.loads, kept.read_text().splitlines())}
    whole |= {key(r): r for r in rows if not is_cut(r)}
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text("".join(json.dumps(r) + "\n" for r in whole.values()))

    count: Counter[str] = Counter(rows=len(rows))
    out = []
    for old in rows:
        row = whole.get(key(old), old)
        if not is_cut(row):
            row = read_again(row, questions(old["task"], old["split"])[old["qid"]])
        new = cut(row)
        count["read differently"] += reading(row, is_cut(old)) != reading(old, is_cut(old))
        count["not read"] += "reply" in new and new["pred"] is None
        count["cut"] += is_cut(new)
        out.append(json.dumps(new) + "\n")
    (run / "rows.jsonl").write_text("".join(out))
    return count


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.share")
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--full", type=Path, default=Path("bench/cache/full"))
    a = p.parse_args(argv)
    for run in a.runs:
        print(run.name, dict(share(run, a.data, a.full)))


if __name__ == "__main__":
    main()
