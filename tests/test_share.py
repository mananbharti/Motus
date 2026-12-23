"""What is passed on of a run: today's reading of the answers, none of the datasets' words."""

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
    return row if reply is None else row | {"reply": reply, "pred": pred, "correct": pred == "B"}


@pytest.mark.parametrize(
    ("task", "gold", "kept"),
    [
        ("videomme", False, "B …"),
        ("egoschema", True, "B …"),
        ("screens", True, "B. C is doing the"),
    ],
)
def test_answers_are_read_again_and_words_cut(
    task: str, gold: bool, kept: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    assert [r.get("pred") for r in after] == ["B", "A", "C", None]
    assert [r.get("correct") for r in after] == [True, False, False, None]
    assert after[0]["reply"] == kept and after[1]["reply"] == "A" and "reply" not in after[3]
    assert all(("gold" in r) == gold for r in after[:3])
    assert (first["rows"], first["read differently"]) == (4, 2)
    if task != "screens":
        assert "doing" not in text and "sleeps" not in text

    again = share.share(run, tmp_path, full)  # nothing is lost the second time
    assert (run / "rows.jsonl").read_text() == text and again["read differently"] == 0
    whole = [json.loads(x) for x in (full / "run" / "rows.jsonl").read_text().splitlines()]
    assert [r.get("reply") for r in whole] == [r.get("reply") for r in before]
