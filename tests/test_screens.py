"""The synthetic screen recordings: are the questions fair, and does the video show the answers?"""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from bench import screens
from bench.methods import Request, methods
from bench.screens import CODECS, EVENT_S, MINUTES, SCENES, Scene, Spec, hits, questions, specs
from bench.tasks import load
from motus.frames import extract


def scene(spec: Spec) -> Scene:
    return SCENES[spec.kind](random.Random(spec.name), spec.minutes * 60, spec.lengths)


def small(kind: str, codec: str = "h264") -> Spec:
    return Spec(f"unit-{kind}", kind, 0.5 if kind == "slides" else 0.35, codec, 10, (2.0, 1.0))


def test_the_set_is_dealt_out_evenly_and_the_splits_share_no_seed() -> None:
    dev, test = specs("dev"), specs("test")
    assert not {s.name for s in dev} & {s.name for s in test}
    for split in (dev, test):
        for field, values in (("kind", SCENES), ("minutes", MINUTES), ("codec", CODECS)):
            n = Counter(getattr(s, field) for s in split)
            assert set(n) == set(values) and len(set(n.values())) == 1
        lengths = Counter(x for s in split for x in s.lengths)
        assert set(lengths) == set(EVENT_S)
        assert max(lengths.values()) - min(lengths.values()) <= 1
        assert len({(s.kind, s.codec) for s in split}) == len(SCENES) * len(CODECS)


@pytest.mark.parametrize("spec", specs("dev"), ids=lambda s: s.name)
def test_every_question_has_one_right_answer_in_view_only_during_its_event(spec: Spec) -> None:
    s = scene(spec)
    events = [n for n in s.notices if n.ask]
    assert sorted(round(n.t1 - n.t0, 6) for n in events) == sorted(spec.lengths)
    assert len({n.number for n in s.notices}) == len(s.notices)  # no number means two things
    assert len({n.ask for n in events}) == len(events)
    for a, b in itertools.pairwise(s.notices):
        assert a.t1 <= b.t0 or spec.kind == "terminal"

    asked = questions(spec, s, random.Random(0))
    shown = {n.number for n in s.notices}
    for q, n in zip(asked, events, strict=True):
        options = [int(o.split(". ")[1]) for o in q["options"]]
        assert options["ABCD".index(q["answer"])] == n.number and len(set(options)) == 4
        assert 0 <= q["t0"] < q["t1"] <= spec.minutes * 60
        if len(shown) >= 4:
            assert set(options) <= shown  # the wrong ones are seen elsewhere in the video
    again = questions(spec, scene(spec), random.Random(0))
    assert again == asked  # the name is the seed


def test_events_that_cannot_fit_are_refused() -> None:
    for kind in ("slides", "editor"):
        with pytest.raises(ValueError, match="no room"):
            scene(Spec("unit-tight", kind, 0.3, "h264", 10, (8.0, 4.0)))


def test_answers_are_spread_over_the_letters() -> None:
    letters: Counter[str] = Counter()
    for spec in specs("test"):
        rng = random.Random(spec.name)
        s = SCENES[spec.kind](rng, spec.minutes * 60, spec.lengths)
        letters.update(q["answer"] for q in questions(spec, s, rng))
    assert sum(letters.values()) == 288 and all(50 <= letters[x] <= 95 for x in "ABCD")


def test_a_terminal_keeps_an_event_in_view_and_then_clears_it() -> None:
    for spec in (s for s in specs("dev") if s.kind == "terminal"):
        s = scene(spec)
        assert isinstance(s, screens.Terminal)
        for n in (x for x in s.notices if x.ask):
            line = next(i for i, (_, text, _) in enumerate(s.lines) if text == n.text)
            for t in np.linspace(n.t0, n.t1, 40, endpoint=False):
                first, last = s.state(float(t))  # type: ignore[misc]
                assert first <= line < last
            for t in (n.t0 - 0.01, n.t1, min(n.t1 + 30, s.seconds)):
                first, last = s.state(t)  # type: ignore[misc]
                assert not first <= line < last


@pytest.mark.parametrize(
    ("kind", "codec"), [*zip(SCENES, itertools.cycle(CODECS)), ("slides", "hevc")]
)
def test_the_video_shows_what_the_scene_says(kind: str, codec: str, tmp_path: Path) -> None:
    spec = small(kind, codec)
    entry = screens.make(spec, tmp_path)
    s = scene(spec)
    asked = entry["questions"]
    times = [t for q in asked for t in (q["t0"] + 0.11, (q["t0"] + q["t1"]) / 2, q["t1"] - 0.11)]
    shown = extract(tmp_path / spec.file, [(t, 1280) for t in times])
    for t, frame in zip(times, shown, strict=True):
        on_screen = np.floor(t * spec.fps + 1e-6) / spec.fps  # the frame shown then
        want = np.asarray(s.draw(s.state(on_screen)), dtype=np.float64)
        got = np.asarray(frame.image.convert("RGB"), dtype=np.float64)
        assert got.shape == want.shape
        assert np.abs(got - want).mean() < 4.5
    assert not list(tmp_path.glob(".*"))  # nothing half-written is left


def test_a_split_is_built_once_and_loads_as_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    few = [small("slides"), small("dashboard", "vp9")]
    monkeypatch.setattr(screens, "specs", lambda split: few)
    with pytest.raises(SystemExit, match=r"bench\.screens --split dev"):
        load("screens", "dev", tmp_path)
    listed = screens.build("dev", tmp_path, jobs=1)
    made = {p: p.stat().st_mtime_ns for p in (tmp_path / "screens/videos").iterdir()}
    assert len(made) == 2 and screens.build("dev", tmp_path, jobs=1) == listed
    assert {p: p.stat().st_mtime_ns for p in made} == made  # nothing was made twice

    got = load("screens", "dev", tmp_path)
    assert (len(got.questions), got.total_questions, got.missing_videos) == (4, 4, [])
    q = got.questions[0]
    assert q.meta["kind"] == "dashboard" and q.meta["codec"] == "vp9" and q.subtitles is None
    assert q.path.is_file() and q.letters == "ABCD" and q.answer in "ABCD"
    assert float(q.meta["t1"]) - float(q.meta["t0"]) == pytest.approx(float(q.meta["seconds"]))

    plan = methods(tmp_path / "cache")["oracle"]().plan(q, Request(4, False, None, None))
    assert len(plan.frames) == 4
    assert any(float(q.meta["t0"]) <= t < float(q.meta["t1"]) for t, _ in plan.frames)

    (tmp_path / "screens/videos" / few[0].file).unlink()
    assert load("screens", "dev", tmp_path).missing_videos == [few[0].name]
    assert json.loads(listed.read_text())[0]["video"] == few[0].name


def test_hits_count_events_that_got_a_frame() -> None:
    def row(method: str, frames: list[float], t0: float, t1: float) -> dict[str, object]:
        meta = {"t0": str(t0), "t1": str(t1), "seconds": f"{t1 - t0:g}"}
        listed = [[t, 448] for t in frames]
        return {"task": "screens", "budget": 8, "method": method, "frames": listed, "meta": meta}

    rows = [
        row("a", [1, 5.5], 5, 6),
        row("a", [1, 6.0], 5, 6),  # gone by then
        row("a", [1, 7], 5, 15),
        row("b", [1, 2], 5, 15),
        {"task": "videomme"},
    ]
    table = hits(rows).splitlines()
    assert table[0] == "| N | method | all | 1 s | 10 s |"
    assert table[2:] == ["| 8 | a | 67 | 50 | 100 |", "| 8 | b | 0 | - | 0 |"]
