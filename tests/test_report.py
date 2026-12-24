"""The protocol's answers from made-up rows whose right result is known."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from PIL import Image

from bench import missed, report, smeared
from bench.data import datasets
from tests.synth import CUTS_S

ROOT = Path(__file__).resolve().parent.parent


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


def test_videos_that_are_there_twice_count_once() -> None:
    split = json.loads((datasets.SPLITS_DIR / "egoschema_v1.json").read_text())
    names: dict[str, list[str]] = {}
    for part in ("test", "dev"):
        for v in split[part]:
            names.setdefault(datasets.checksum(f"egoschema/videos/{v}.mp4"), []).append(v)
    test = set(split["test"])
    alone = next(v[0] for v in names.values() if len(v) == 1 and v[0] in test)
    pair = next(v for v in names.values() if len(v) == 2 and test >= set(v))
    known = next(v for v in names.values() if len(v) == 2 and len(test & set(v)) == 1)
    videos = [alone, *pair, *known[:1]]
    cells = [
        {**row("egoschema", m, n, i, m == "scout-320"), "qid": v, "video": v}
        for m in ("scout-320", "uniform-320")
        for n in (8, 16)
        for i, v in enumerate(videos)
    ]
    t = report.table(cells)
    assert report.doubled(t) and not report.doubled(report.table(rows()))
    both = [
        report.pooled(x, ("egoschema",), "scout-320", "uniform-320", (8, 16))
        for x in (t, report.once(t))
    ]
    assert [(p.n, p.videos) for p in both if p is not None] == [(4, 4), (3, 2)]
    assert "same content counted as one" in report.answers(t)
    found = report.numbers(t)
    assert found["once/pooled/videos"] == found["once/videos/egoschema/scout-320/8"] == "2"


def test_every_run_draws_the_same_intervals() -> None:
    """Python gives sets of strings another order in every process."""
    program = (
        "import tests.test_report as x; from bench import report; rows = x.rows();"
        "[r.update(correct=i * i % 7 > 2) for i, r in enumerate(rows)];"
        "t = report.table(rows);"
        "print(report.pooled(t, ('screens', 'videomme'), 'scout-320', 'uniform-320', (8, 16)))"
    )
    said = {
        subprocess.run(
            [sys.executable, "-c", program],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in (1, 2)
    }
    assert len(said) == 1 and "low=" in said.pop()


def test_report_prints_answers_and_writes_numbers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    given = [row("screens", "oracle-320", 4, i, i > 0, match="frames") for i in range(8)]
    for r in given[:2]:
        r["meta"] = r["meta"] | {"kind": "terminal"}
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows() + given))
    report.main([str(tmp_path), "--tex", str(tmp_path / "numbers.tex")])
    said = capsys.readouterr().out
    assert "oracle" not in said  # told the right moment: a ceiling, not a method
    assert "| +33.3 [+33.3, +33.3] | 20/0 |" in said and "| yes |" in said
    assert "is +0.0 points [+0.0, +0.0]. At most 3 points worse? yes." in said
    assert "| MOTUS | 66.7 | 66.7 | 50.0 | 50.0 |" in said
    written = (tmp_path / "numbers.tex").read_text()
    assert r"\csname n@acc/screens/scout-320/8\endcsname{66.7}" in written
    assert r"n@diffci/screens/scout-320/uniform-320/16\endcsname{[$+$33.3, $+$33.3]}" in written
    assert r"n@holm/screens/scout-320/uniform-320/8\endcsname{$<$0.001}" in written
    assert r"n@caught/screens/scout-320/8\endcsname{50}" in written  # t0 = 0 to 30 of 60 frames
    assert r"n@pooled/diff\endcsname{$+$0.0}" in written
    assert r"n@ceiling/oracle-320\endcsname{87.5}" in written
    assert r"n@ceiling/oracle-320/terminal\endcsname{50.0}" in written
    with pytest.raises(SystemExit, match="no rows"):
        report.main([str(tmp_path / "nothing")])


def test_answers_are_counted_by_whether_a_frame_showed_the_event() -> None:
    def one(i: int, x: float, right: bool, kind: str) -> dict[str, Any]:
        meta = {"t0": "10", "t1": "12", "seconds": "2", "kind": kind}
        return row("screens", "scout-320", 8, i, right, frames=[[3.0, 320], [x, 320]], meta=meta)

    given = [one(0, 10.0, True, "slides"), one(1, 11.9, False, "slides")]
    given += [one(2, 11.0, True, "editor"), one(3, 12.0, False, "editor")]  # over at 12
    found = report.numbers(report.table(given))
    at = "screens/scout-320/8"
    assert (found[f"read/{at}"], found[f"read/{at}/of"]) == ("67", "3")
    assert (found[f"guessed/{at}"], found[f"guessed/{at}/of"]) == ("0", "1")
    assert found[f"read/{at}/slides"] == "50" and found[f"read/{at}/editor"] == "100"
    assert f"guessed/{at}/slides" not in found and found[f"caught/{at}"] == "75"


def test_real_websites_are_a_question_of_their_own(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    given = []
    for i in range(24):
        meta = {"t0": "10", "t1": "12", "seconds": ("16", "2")[i % 2]}
        meta |= {"kind": ("map", "shop")[i % 2], "codec": ("h264", "vp8")[i // 12]}
        for method, right, x in (("scout", i < 18, 11.0), ("uniform", i < 6, 5.0 + i % 2 * 6)):
            shown = [[x, 320]]
            given.append(row("sites", f"{method}-320", 8, i, right, frames=shown, meta=meta))
    given.append(row("sites", "claude-real-video-320", 16, 0, False, meta=given[0]["meta"]))
    t = report.table(given)
    ((title, (v,)),) = [(k, v) for k, v in report.families(t).items() if v]
    assert title == "7. Real websites" and (v.wins, v.losses, v.delta) == (12, 0, 0.5)

    head, body = report.by_part(t, "sites", "seconds")
    assert head == ["Method", "N", "All", "2 s", "16 s"]  # as numbers, not as words
    assert body[0] == ["MOTUS", "8", "75 (100)", "75 (100)", "75 (100)"]
    assert body[1] == ["Even sampling", "8", "25 (50)", "25 (100)", "25 (0)"]
    assert body[2] == ["claude-real-video", "16", "0 (0)", "--", "0 (0)"]
    head, body = report.by_part(t, "sites", "codec", only=["scout-320"])
    assert head[3:] == ["H.264", "VP8"]
    assert body == [["MOTUS", "8", "75 (100)", "100 (100)", "50 (100)"]]

    (tmp_path / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in given))
    page = tmp_path / "page.md"
    marks = ("results", "seconds")
    page.write_text("".join(f"<!-- s/{m}:start -->\n\n<!-- s/{m}:end -->\n" for m in marks))
    report.main([str(tmp_path), "--prefix", "s/", "--into", str(page)])
    assert "| Method | N | All | 2 s | 16 s |" in page.read_text(encoding="utf-8")
    out = capsys.readouterr().out
    assert "| Real websites | scout-320 | uniform-320 | 8 | 24 | 75.0 | 25.0 | +50.0 [" in out
    assert "### Real websites by what the person does: % right (% of events on a frame)" in out
    assert "| MOTUS | 8 | 75 (100) | 75 (100) | 75 (100) |" in out


def test_accuracy_by_kind_of_video() -> None:
    kinds = [{"duration": k} for k in ("long", "short")]
    given = [
        row("videomme", "scout-320", 8, i, i in (0, 2, 3), meta=kinds[i % 2]) for i in range(8)
    ]
    got = report.numbers(report.table(given))
    assert got["acc/videomme/scout-320/8"] == "37.5"
    assert got["acc/videomme/scout-320/8/long"] == "50.0"  # 0 and 2 of 0, 2, 4, 6
    assert got["acc/videomme/scout-320/8/short"] == "25.0"
    one = report.numbers(report.table(rows()))
    assert not [k for k in one if k.startswith("acc/screens/scout-320/8/")]


def test_times_are_medians_over_videos(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plans = []
    for v, prep in enumerate((1.0, 2.0, 60.0)):
        for i in range(3):  # each question repeats what its video cost
            took = {"prep_s": prep, "select_s": 0.1, "extract_s": 0.3}
            r = row("videomme", "scout-320", 16, 3 * v + i, True, **took)
            del r["correct"]
            r["meta"] = {"duration": "long"}
            plans.append(r)
    untimed = row("screens", "scout-320", 16, 0, True, prep_s=None, select_s=0.1, extract_s=0.2)
    got = report.seconds([*plans, untimed, row("screens", "scout-320", 16, 1, True)])
    assert set(got) == {("long", "scout-320")}
    want = {"first": 2.4, "later": 0.4, "analysis": 2.0, "videos": 3}
    assert got["long", "scout-320"] == pytest.approx(want)
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows()))
    (tmp_path / "plans.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plans))
    page = tmp_path / "page.md"
    marks = "<!-- results:start -->\n<!-- results:end -->\n<!-- times:start scout-320 -->\nold\n"
    page.write_text(marks + "<!-- times:end -->\nrest\n")
    quiet = tmp_path / "quiet"
    quiet.mkdir()
    (tmp_path / "plans.jsonl").rename(quiet / "plans.jsonl")
    answers = [row("screens", "scout-320", 8, i, False, vlm_s=s) for i, s in enumerate((1, 2, 9))]
    (quiet / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in answers))
    into = ["--tex", str(tmp_path / "n.tex"), "--into", str(page)]
    report.main([str(tmp_path), "--timed", str(quiet), *into])
    out, tex = capsys.readouterr().out, (tmp_path / "n.tex").read_text()
    assert "| MOTUS | 2.4 |" in out and "| screens | scout-320 | 8 | 2.00 |" in out
    assert r"n@first/long/scout-320\endcsname{2.4}" in tex
    assert r"n@answer/screens/scout-320/8\endcsname{2.0}" in tex
    assert r"n@acc/screens/scout-320/8\endcsname{66.7}" in tex  # not from the timed answers
    written = page.read_text()
    assert written.endswith("| MOTUS | 2.4 |\n\n<!-- times:end -->\nrest\n")
    assert "old" not in written and "| MOTUS | 66.7 |" in written


def test_names_from_files_do_not_reach_latex_as_commands() -> None:
    fine = {"2b/score/scout-320+context/screens/16": "70.8", "fate/web page/8/shown": "-3.1"}
    assert "{$-$3.1}" in report.tex(fine) and "\\csname n@fate/web page/8/shown" in report.tex(fine)
    for name in ("a}\\input{/etc/passwd", "a\\", "a%", "a\nb", "é", ""):
        with pytest.raises(ValueError, match="not a name"):
            report.tex({name: "1"})


def test_curves_have_a_point_for_every_budget() -> None:
    got = report.curves(report.table(rows()), "screens", ["scout-320", "nobody"])
    assert got == {"scout-320": [(800.0, pytest.approx(2 / 3)), (1600.0, pytest.approx(2 / 3))]}
    drawn = report.plot(report.table(rows()), "screens")
    line = r"\addplot[series 1] coordinates {(800,66.7) (1600,66.7)}; \addlegendentry{MOTUS}"
    assert line in drawn and "[series 5]" in drawn and "[series 3]" not in drawn


def test_asking_again_pays_for_what_is_new() -> None:
    sure, unsure = {"A": 0.9, "B": 0.1}, {"A": 0.6, "B": 0.4}

    def asked(i: int, *beliefs: dict[str, float]) -> list[dict[str, Any]]:
        out = []
        for n, p in zip((8, 16, 32), beliefs, strict=True):
            shown = {"frames": [[0.0, 320]] * n, "prompt_tokens": 80 + 70 * n, "p": p}
            out.append(row("screens", "scout-320-again", n, i, n > 8, **shown))
        return out

    t = report.table([*asked(0, sure, sure, sure), *asked(3, unsure, unsure, unsure)])
    report.ask_again(t, "screens", "scout-320")
    cell = t["screens", "scout-320-asks", 32]
    first, second = cell["screens-0"], cell["screens-3"]
    assert (first["calls"], first["correct"], first["prompt_tokens"]) == (1, False, 640)
    assert first["new_tokens"] == 640
    assert (second["calls"], second["correct"]) == (3, True)
    assert second["prompt_tokens"] == 640 + 1200 + 2320
    assert second["new_tokens"] == pytest.approx(80 + 70 * 32 + 2 * 80)
    found = report.numbers(t)
    assert found["calls/screens/scout-320-asks/32"] == "2.0"
    assert found["tokens/screens/scout-320-asks/32"] == "2,400"

    untold = report.table([row("screens", "scout-320-again", n, 0, True) for n in (8, 16, 32)])
    report.ask_again(untold, "screens", "scout-320")  # an old run, without beliefs
    assert ("screens", "scout-320-asks", 32) not in untold


def test_runs_with_speech_are_kept_apart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    said = []
    for i in range(30):
        said += [
            row("talks", "scout-320+context", 8, i, i % 3 > 0, subtitles="budgeted"),
            row("talks", "uniform-320+context", 8, i, False, subtitles="budgeted"),
            row("talks", "uniform-320+speech", 8, i, i % 3 == 1, subtitles="budgeted"),
            row("talks", "uniform-320", 8, i, False, subtitles="budgeted"),
        ]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows() + said))
    readme = tmp_path / "README.md"
    first = "# T\n<!-- results:start -->\nfirst\n<!-- results:end -->\n"
    readme.write_text(f"{first}<!-- 8b/results:start -->\nold\n<!-- 8b/results:end -->\nrest\n")
    tex = tmp_path / "numbers.tex"
    report.main([str(tmp_path), "--tex", str(tex), "--prefix", "8b/", "--into", str(readme)])
    out = capsys.readouterr().out
    # even sampling does better with speech listed after the frames, so that is what counts
    question = out[out.index("### 6. What is said") :]
    assert "| uniform-320+speech | 8 |" in question and "| 10/0 |" in question
    assert "| uniform-320+context | 8 |" not in question
    assert "### Accuracy, % (+speech)" in out and "### Accuracy, % (+context)" in out
    written = tex.read_text()
    assert r"n@8b/heard/acc/talks/scout-320+context/8\endcsname{66.7}" in written
    assert r"n@8b/heard/six/uniform-320/8/layout\endcsname{speech}" in written
    assert r"n@8b/heard/six/uniform-320/8/theirs\endcsname{33.3}" in written
    assert r"n@8b/acc/screens/scout-320/8\endcsname{66.7}" in written
    page = readme.read_text()
    assert page.startswith(first) and page.endswith("<!-- 8b/results:end -->\nrest\n")
    assert "old" not in page and "| MOTUS | 66.7 |" in page and "Talks" not in page
    assert "| Even sampling |" in page
    short = tmp_path / "short.md"
    short.write_text("<!-- results:start scout-320 -->\n<!-- results:end -->\n")
    report.main([str(tmp_path), "--prefix", "8b/", "--into", str(readme)])
    assert readme.read_text() == page  # written again, nothing changes
    report.main([str(tmp_path), "--into", str(readme), "--into", str(short)])
    assert readme.read_text().count("| MOTUS | 66.7 |") == 2  # now the other model's place, too
    assert "| MOTUS | 66.7 |" in short.read_text() and "Even" not in short.read_text()
    short.write_text("<!-- results:start scuot -->\n<!-- results:end -->\n")
    with pytest.raises(SystemExit, match=r"short.md: unknown methods: scuot"):
        report.main([str(tmp_path), "--into", str(short)])
    readme.write_text("# nowhere\n")
    with pytest.raises(SystemExit, match="no place"):
        report.main([str(tmp_path), "--into", str(readme)])


def test_a_frame_from_the_middle_of_a_change_is_smeared(tmp_path: Path) -> None:
    """Black from 2 to 2.4 s, and another picture from 4 s on."""
    noise = np.random.default_rng(0)
    one, two = (noise.integers(0, 255, (12, 20, 3), dtype=np.uint8) for _ in range(2))
    path = tmp_path / "data" / "clip.mp4"
    path.parent.mkdir()
    with av.open(str(path), "w") as out:
        s = out.add_stream("libx264", rate=25)
        s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = 320, 192, "yuv420p"
        for i in range(150):
            small = np.zeros_like(one) if 50 <= i < 60 else one if i < 100 else two
            large = Image.fromarray(small).resize((320, 192), Image.Resampling.NEAREST)
            frame = av.VideoFrame.from_image(large).reformat(format="yuv420p")
            frame.pts, frame.time_base = i, Fraction(1, 25)
            out.mux(s.encode(frame))
        out.mux(s.encode(None))
    times = [(0.0, 320), (1.0, 320), (2.2, 320), (3.9, 320), (4.0, 320), (5.96, 320)]
    assert smeared.smeared(path, times) == [False, False, True, False, False, False]
    asked = [row("a", "m", 8, i, True, video="v", frames=[[i, 320]]) for i in (1, 2)]
    assert smeared.first_frames(asked, ["m"], 8) == {"v": {"m": [(1.0, 320)]}}


def test_missed_events_were_looked_at_or_not(clip: Callable[[str], Path]) -> None:
    def asked(i: int, kind: str, t0: float, t1: float, *frames: float) -> dict[str, Any]:
        meta = {"t0": str(t0), "t1": str(t1), "kind": kind}
        shown = [[t, 320] for t in frames]
        return row("screens", "scout-320", 8, i, False, video="v", frames=shown, meta=meta)

    cut = CUTS_S[1]  # a keyframe or a burst shows what comes after it, so it is looked at
    given = [
        asked(0, "slides", cut, cut + 1, 0.5, cut + 0.5),
        asked(1, "slides", cut, cut + 1.5, 0.5, cut + 1.5),  # the first picture after it
        asked(2, "editor", 0.3, 0.35, 1.0, 2.0),
    ]
    got = missed.fates(given, {"v": clip("h264_mp4")})
    assert got[8, "slides"] == {missed.SHOWN: 1, missed.PASSED: 1}
    assert got[8, "editor"] == {missed.UNSEEN: 1}
    assert got[8, "all"] == {missed.SHOWN: 1, missed.PASSED: 1, missed.UNSEEN: 1}
