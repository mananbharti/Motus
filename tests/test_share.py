"""What is passed on of a run: today's reading of the answers, nothing of the datasets' own."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench import share
from bench.tasks import Loaded, Question

OPTIONS = ("A. C is cooking a meal.", "B. C is doing the laundry.", "C. C cleans.", "D. C sleeps.")


def _question(task: str) -> Question:
    return Question(task, "q1", "v1", Path("v1.mp4"), "What does C do?", OPTIONS, "B")


def _row(task: str, budget: int, reply: str | None, pred: str | None = None) -> dict:
    row = {"qid": "q1", "method": "m", "budget": budget, "match": "tokens", "subtitles": "none"}
    row |= {"task": task, "split": "test", "gold": "B"}
    if reply is None:
        return row
    belief = {"p": {"A": 0.1, "B": 0.6}, "p_gold": 0.6}
    return row | belief | {"reply": reply, "pred": pred, "correct": pred == "B"}


@pytest.mark.parametrize("task", ["videomme", "egoschema", "screens"])
def test_answers_are_read_again_and_words_cut(
    task: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(share, "load", lambda *_: Loaded([_question(task)], [], 1))
    run, full = tmp_path / "run", tmp_path / "full"
    run.mkdir()
    before = [
        _row(task, 4, "B. C is doing the"),  # was not understood
        _row(task, 8, "A", "A"),
        _row(task, 16, "C sleeps or C cleans"),
        _row(task, 32, None),  # a plan without an answer
    ]
    (run / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in before))
    first = share.share(run, tmp_path, full)
    text = (run / "rows.jsonl").read_text()
    after = [json.loads(x) for x in text.splitlines()]
    assert [r.get("correct") for r in after] == [True, False, False, None]
    assert [r.get("p_gold") for r in after] == [0.6, 0.6, 0.6, None] and "reply" not in after[3]
    assert (first["rows"], first["read differently"]) == (4, 2)
    if task == "screens":
        assert after[0]["reply"] == "B. C is doing the" and after[0]["gold"] == "B"
        assert [r.get("pred") for r in after] == ["B", "A", "C", None]
    else:  # nothing that tells which letter is the right one
        assert all(r["reply"] == "…" == r["pred"] and not {"gold", "p"} & set(r) for r in after[:3])

    again = share.share(run, tmp_path, full)  # nothing is lost the second time
    assert (run / "rows.jsonl").read_text() == text and again["read differently"] == 0
    whole = [json.loads(x) for x in (full / "run" / "rows.jsonl").read_text().splitlines()]
    assert [r.get("reply") for r in whole] == [r.get("reply") for r in before]


def test_rows_cut_the_old_way(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(share, "load", lambda *_: Loaded([_question("videomme")], [], 1))
    run, full = tmp_path / "run", tmp_path / "full"
    run.mkdir()
    (full / "run").mkdir(parents=True)
    whole = json.dumps(_row("videomme", 4, "B. C is doing the laundry.", "B")) + "\n"
    (full / "run" / "rows.jsonl").write_text(whole)
    old = [_row("videomme", 4, "B …", "B"), _row("videomme", 8, "A …", "A")]  # one without a copy
    (run / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in old))
    assert share.share(run, tmp_path, full)["read differently"] == 0
    after = [json.loads(x) for x in (run / "rows.jsonl").read_text().splitlines()]
    assert [(r["reply"], r["pred"], r["correct"]) for r in after] == [
        ("…", "…", True),
        ("…", "…", False),
    ]
    assert (full / "run" / "rows.jsonl").read_text() == whole
