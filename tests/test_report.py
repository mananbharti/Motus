"""The protocol's answers from made-up rows whose right result is known."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bench import report


def row(task: str, method: str, budget: int, i: int, right: bool, **more: Any) -> dict[str, Any]:
    return {
        "qid": f"{task}-{i}",
        "video": f"{task}-v{i // 3}",
        "task": task,
        "method": method,
        "budget": budget,
        "split": "test",
        "subtitles": "none",
        "match": "tokens",
        "correct": right,
        "prompt_tokens": 100 * budget,
        "frames": [[float(i), 320]],
        "meta": {"t0": "0", "t1": "30", "seconds": "2"},
        **more,
    }


def rows() -> list[dict[str, Any]]:
    out = []
    for n in (8, 16):
        for i in range(60):
            out += [
                row("screens", "scout-320", n, i, i % 3 > 0),
                row("screens", "uniform-320", n, i, i % 3 > 1),
                row("screens", "motus-fast-320", n, i, i % 3 > 0),
                row("videomme", "scout-320", n, i, i % 2 > 0),
                row("videomme", "uniform-320", n, i, i % 2 > 0),
            ]
    return out


def test_versus_pairs_the_same_questions() -> None:
    t = report.table(rows())
    v = report.versus(t, "screens", "scout-320", "uniform-320", 8)
    assert v is not None and v.n == 60 and (v.wins, v.losses) == (20, 0)
    assert v.acc_a == pytest.approx(2 / 3) and v.delta == pytest.approx(1 / 3)
    assert v.low == v.high == pytest.approx(1 / 3)  # every video differs by one of three
    assert v.p < 1e-5
    assert report.versus(t, "screens", "scout-320", "videoctx-320", 8) is None


def test_other_conditions_are_left_out() -> None:
    odd = [row("screens", "scout-320", 8, 0, True, subtitles="full"), row("a", "b", 8, 0, True)]
    assert set(report.table(odd)) == {("a", "b", 8)}


def test_holm_keeps_the_order_and_never_decreases() -> None:
    assert report.holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])
    assert report.holm([0.9, 0.8]) == [1.0, 1.0] and report.holm([]) == []


def test_pooled_averages_budgets_and_joins_tasks() -> None:
    t = report.table(rows())
    p = report.pooled(t, ("videomme", "egoschema"), "scout-320", "uniform-320", (8, 16))
    assert p is not None and (p.n, p.videos) == (60, 20)
    assert (p.delta, p.low, p.high) == (0, 0, 0)
    both = report.pooled(t, ("screens", "videomme"), "scout-320", "uniform-320", (8, 16))
    assert both is not None and both.n == 120 and both.delta == pytest.approx(1 / 6)


def test_report_prints_answers_and_writes_numbers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows()))
    report.main([str(tmp_path), "--tex", str(tmp_path / "numbers.tex")])
    said = capsys.readouterr().out
    assert "| +33.3 [+33.3, +33.3] | 20/0 |" in said and "| yes |" in said
    assert "is +0.0 points [+0.0, +0.0]. At most 3 points worse? yes." in said
    assert "| MOTUS | 66.7 | 66.7 | 50.0 | 50.0 |" in said
    written = (tmp_path / "numbers.tex").read_text()
    assert r"\csname n@acc/screens/scout-320/8\endcsname{66.7}" in written
    assert r"n@diffci/screens/scout-320/uniform-320/16\endcsname{[$+$33.3, $+$33.3]}" in written
    assert r"n@holm/screens/scout-320/uniform-320/8\endcsname{$<$0.001}" in written
    assert r"n@caught/screens/scout-320/8\endcsname{50}" in written  # t0 = 0 to 30 of 60 frames
    assert r"n@pooled/diff\endcsname{$+$0.0}" in written
    with pytest.raises(SystemExit, match="no rows"):
        report.main([str(tmp_path / "nothing")])


def test_curves_have_a_point_for_every_budget() -> None:
    got = report.curves(report.table(rows()), "screens", ["scout-320", "nobody"])
    assert got == {"scout-320": [(800.0, pytest.approx(2 / 3)), (1600.0, pytest.approx(2 / 3))]}
