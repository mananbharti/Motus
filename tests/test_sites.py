"""The recordings of real websites: what is dealt out, asked and measured. Filming itself needs a
GNOME desktop and the network and is not tested here; a made-up recording stands in for it."""

from __future__ import annotations

import ast
import json
import shutil
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

from bench import missed, sites
from bench.screens import EVENT_S, hits
from bench.sites import FORMATS, KINDS, MINUTES, POOLS, Spec, in_view, plan, questions, specs
from bench.tasks import load
from motus.packets import read_tier0


def test_the_set_is_dealt_out_evenly_and_the_splits_share_no_seed() -> None:
    dev, test = specs("dev"), specs("test")
    assert (len(dev), len(test)) == (12, 72) and specs("test") == test
    assert not {s.name for s in dev} & {s.name for s in test}
    for split, minutes in ((dev, MINUTES["dev"]), (test, MINUTES["test"])):
        for field, values in (("kind", KINDS), ("minutes", minutes), ("format", FORMATS)):
            n = Counter(getattr(s, field) for s in split)
            assert set(n) == set(values) and len(set(n.values())) == 1
        events = [(s, *e) for s in split for e in s.events]
        for part, values in ((1, POOLS), (3, EVENT_S)):
            n = Counter(e[part] for e in events)
            assert set(n) == set(values) and max(n.values()) - min(n.values()) <= 1
        for s, pool, thing, _ in events:
            assert thing in POOLS[pool].things and pool not in KINDS[s.kind].without
        assert all(len({pool for pool, _, _ in s.events}) == 3 for s in split)


@pytest.mark.parametrize("spec", specs("dev") + specs("test")[:12], ids=lambda s: s.name)
def test_the_plan_says_when_each_thing_opens(spec: Spec) -> None:
    p = plan(spec)
    assert json.loads(json.dumps(p)) and plan(spec) == p
    got = p["events"]
    assert {(e["pool"], e["label"], e["seconds"]) for e in got} == set(spec.events)
    assert all(("address" in e) != ("command" in e) for e in got)
    ends = [0.0, *(e["at"] + e["seconds"] for e in got)]
    starts = [*(e["at"] for e in got), spec.minutes * 60]
    assert all(b - a >= 8 for a, b in zip(ends, starts, strict=True))
    assert set(p["pages"]) == set(KINDS[spec.kind].pages)


def test_the_desk_knows_how_to_do_every_kind() -> None:
    tree = ast.parse(Path(sites.__file__).with_name("desk.py").read_text(encoding="utf-8"))
    person = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Person")
    can = {n.name for n in person.body if isinstance(n, ast.FunctionDef)}
    assert {k.does for k in KINDS.values()} <= can


def test_a_question_offers_things_of_the_same_sort() -> None:
    spec = specs("dev")[0]
    events = [
        {"pool": p, "label": x, "seconds": s, "t0": 10.0 * i, "t1": 10.0 * i + s}
        for i, (p, x, s) in enumerate(spec.events)
    ]
    asked = questions(spec, events)
    assert asked == questions(spec, events) and len({q["qid"] for q in asked}) == 3
    for q, e in zip(asked, events, strict=True):
        options = [o.split(". ", 1)[1] for o in q["options"]]
        assert options["ABCD".index(q["answer"])] == e["label"]
        assert len(set(options)) == 4 and set(options) <= set(POOLS[str(e["pool"])].things)
        assert (q["t0"], q["t1"], q["question"]) == (e["t0"], e["t1"], POOLS[str(e["pool"])].ask)


# a recording as GNOME writes them: a frame only when something changes, one keyframe

PAGE, TOP, FULL, OVER = "page", "top", "full", "over"
SHOWN = ((0.0, PAGE), (5.0, TOP), (5.3, TOP), (5.6, FULL), (6.6, FULL), (8.0, PAGE), (9.0, PAGE))


def picture(what: str) -> np.ndarray[Any, Any]:
    rng = np.random.default_rng(len(what))
    out = np.full((180, 320, 3), 255, np.uint8)
    words = rng.random((180, 320)) < 0.4
    if what == PAGE:
        out[60:170][words[60:170]] = 0
    else:  # a page of which the top comes first
        out[:20] = (20, 40, 120)
        out[4:16][words[4:16]] = 250
        if what != TOP:
            out[40:175, 20:200][words[40:175, 20:200]] = (10, 60, 10)
        if what == OVER:  # with a preview in front that hides much of it
            out[60:150, 30:190] = 230
    return out


def film(path: Path, shown: tuple[tuple[float, str], ...] = SHOWN, late: float = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        stream = c.add_stream("libvpx", rate=30, options={"g": "9999", "crf": "4", "b": "4M"})
        stream.width, stream.height, stream.pix_fmt = 320, 180, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for t, what in shown:
            frame = av.VideoFrame.from_ndarray(picture(what), format="rgb24")
            frame.pts, frame.time_base = round((t + late) * 1000), Fraction(1, 1000)
            c.mux(stream.encode(frame))
        c.mux(stream.encode(None))
    return path


LOG = {"began": 4.9, "shown": 5.5, "closed": 7.9, "label": "Harp", "pool": "instrument"}
LOG |= {"title": "Harp - Wikipedia", "said": ""}


@pytest.mark.parametrize("late", [0, 0.019])  # the first frame of some recordings isn't at zero
def test_an_event_is_in_view_from_the_first_whole_picture_of_it(
    tmp_path: Path, late: float
) -> None:
    path = film(tmp_path / "a.webm", late=late)
    ((e),) = in_view(path, [LOG])
    times = [float(t) for t in read_tier0(path, audio=False).video.t]  # as the methods see them
    there = [t for t in times if e["t0"] <= t < e["t1"]]
    assert there == pytest.approx([5.6, 6.6])  # not from 5.0, when only its top is there
    assert e["label"] == "Harp"
    with pytest.raises(ValueError, match=r"a\.webm: nothing to be seen of Harp"):
        in_view(path, [LOG | {"began": 8.3, "shown": 8.4, "closed": 8.9}])


def test_a_preview_in_front_does_not_end_an_event(tmp_path: Path) -> None:
    shown = (*SHOWN[:5], (6.8, OVER), (7.4, FULL), (7.6, OVER), *SHOWN[5:])
    path = film(tmp_path / "a.webm", shown)
    ((e),) = in_view(path, [LOG])
    assert (e["t0"], e["t1"]) == pytest.approx((5.6, 8.0), abs=0.001)


def test_a_picture_behind_the_log_does_not_make_an_empty_page_the_event(tmp_path: Path) -> None:
    path = film(tmp_path / "a.webm")
    early = LOG | {"began": 3.9, "shown": 4.2, "closed": 6.5}  # in its middle only the top is there
    ((e),) = in_view(path, [early])
    assert (e["t0"], e["t1"]) == pytest.approx((5.6, 8.0), abs=0.001)


def test_filming_is_tried_again_and_only_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    two = [
        Spec("dev-x-reading-02", "reading", 0.2, "vp8", (("instrument", "Harp", 2.0),)),
        Spec("dev-x-map-02", "map", 0.2, "vp8", (("fruit", "Grape", 2.0),)),
    ]
    tries: Counter[str] = Counter()

    def acted(spec: Spec, videos: Path) -> dict[str, Any]:
        tries[spec.name] += 1
        if spec.kind == "map" and tries[spec.name] < 3:
            what = "the browser" if tries[spec.name] == 1 else ""
            return {"events": [], "trouble": [what]}  # nothing opened
        film(videos / spec.file)
        ((pool, thing, _),) = spec.events
        opened = {"pool": pool, "label": thing, "title": f"{thing} - Wikipedia"}
        return {"events": [LOG | opened], "trouble": []}

    monkeypatch.setattr(sites, "specs", lambda split: two)
    monkeypatch.setattr(sites, "plan", lambda s: {"events": [{"label": s.events[0][1]} | S2]})
    monkeypatch.setattr(sites, "film", acted)
    with pytest.raises(SystemExit, match=r"bench\.sites --split dev"):
        load("sites", "dev", tmp_path)
    listed = sites.build("dev", tmp_path, jobs=1)
    assert tries == {"dev-x-reading-02": 1, "dev-x-map-02": 3}
    assert sites.build("dev", tmp_path, jobs=1) == listed and sum(tries.values()) == 4

    got = load("sites", "dev", tmp_path)
    assert [q.qid for q in got.questions] == ["dev-x-map-02-0", "dev-x-reading-02-0"]
    q = got.questions[1]
    assert (q.meta["kind"], q.meta["codec"], q.meta["seconds"]) == ("reading", "vp8", "2")
    t0, t1 = float(q.meta["t0"]), float(q.meta["t1"])
    assert t0 < 5.6 < t1 < 8.0 and t1 - t0 == pytest.approx(2.4)
    row = {"task": "sites", "budget": 8, "method": "a", "frames": [[7, 320]], "meta": q.meta}
    assert hits([row]).splitlines()[2] == "| 8 | a | 100 | 100 |"
    asked = [row | {"method": "b", "video": q.video, "meta": q.meta} for q in got.questions]
    asked[0] |= {"frames": [[1, 320]]}
    (tmp_path / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in asked))
    missed.main([str(tmp_path), "--task", "sites", "--method", "b", "--data", str(tmp_path)])
    out = capsys.readouterr().out
    assert "| reading, N = 8 | 1 | 0 | 0 |" in out and "| map, N = 8 | 0 | 1 | 0 |" in out

    sites.sheet("dev", tmp_path, tmp_path / "sheet.jpg")
    assert (tmp_path / "sheet.jpg").stat().st_size > 5000
    shutil.rmtree(tmp_path / "sites" / "parts")
    tries.clear()
    monkeypatch.setattr(sites, "film", lambda spec, videos: {"events": [], "trouble": []})
    with pytest.raises(RuntimeError, match="not everything happened"):
        sites.build("dev", tmp_path, jobs=1)


S2 = {"seconds": 2.0}


@pytest.mark.parametrize(
    ("pool", "label", "title", "said", "fine"),
    [
        ("animal", "Giraffe", "Giraffe - Wikipedia", "", True),
        ("animal", "Giraffe", "en.wikipedia.org", "No internet", False),
        ("photo", "An owl", "1280px-Bubo_bubo_sibiricus_-_01.JPG (1280\u00d71920)", "", True),
        ("photo", "A waterfall", "1280px-Cascada_Dynjandi,_Vestfir\u00f0ir,_Islandia", "", False),
        ("chart", "Literacy", "ourworldindata.org", "", False),
        ("chart", "Literacy", "Literacy rates among adults, 2024", "", True),
        ("own", "Downloads", "Download history", "", True),
        ("program", "Files", "org.gnome.Nautilus", "", True),
        ("program", "Files", "", "", False),
        ("error", "This page isn't working", "localhost", "This page isn\u2019t working", True),
        ("error", "This page isn't working", "localhost", "This site can\u2019t be reached", False),
    ],
)
def test_an_error_page_does_not_pass_for_what_was_to_open(
    pool: str, label: str, title: str, said: str, fine: bool
) -> None:
    event = {"pool": pool, "label": label, "title": title, "said": said}
    assert sites.as_asked(event) == fine


@pytest.mark.skipif(sys.platform != "linux", reason="the desktop is GNOME's")
def test_the_desktop_knows_nothing_of_the_real_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugins = tmp_path / "gst"
    plugins.mkdir()
    for name in ("libgstvpx.so", "libgstopenh264.so"):
        (plugins / name).touch()
    monkeypatch.setattr(sites, "PLUGINS", plugins)
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    for form in FORMATS:
        folder = tmp_path / form
        folder.mkdir()
        env = sites.surroundings(folder, form)
        assert not {"DBUS_SESSION_BUS_ADDRESS", "WAYLAND_DISPLAY", "DISPLAY"} & env.keys()
        assert Path(env["HOME"]).is_relative_to(folder) and env["USER"] == "desk"
        assert Path(env["XDG_RUNTIME_DIR"]).stat().st_mode & 0o777 == 0o700
        seen = env.get("GST_PLUGIN_SYSTEM_PATH_1_0")
        kept = [p.name for p in Path(seen).iterdir()] if seen else None
        assert kept == (["libgstvpx.so"] if form == "vp8" else None)
