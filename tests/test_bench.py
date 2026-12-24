"""Benchmark harness: baselines on clips with known structure, prompt, scoring, and a full run
against a stand-in OpenAI-compatible server (the CI smoke test for bench.run)."""

from __future__ import annotations

import itertools
import json
import math
import operator
import os
import shutil
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from bench import costs, moments, moments_score, prep, prompt, run, score, speech
from bench.methods import (
    DEFAULT_SIDE,
    Fps,
    Keyframes,
    Motus,
    Mpdecimate,
    Plan,
    Request,
    Scene,
    Sized,
    Uniform,
    WithSpeech,
    check_asr,
    halvings,
    methods,
    spread,
    widest_gaps,
)
from bench.tasks import Question, load
from bench.vlm import Client
from motus.allocator import Frame
from motus.tokens import GridCost, fit_tokens
from motus.transcript import Cue, Transcript
from tests.fakes import FakeWhisper
from tests.synth import BURST_S, CUTS_S

Clip = Callable[[str], Path]


def question(path: Path, subtitles: Path | None = None) -> Question:
    return Question(
        task="videomme",
        qid="v1-1",
        video="v1",
        path=path,
        question="What appears after the second cut?",
        options=("A. A square.", "B. A circle.", "C. Nothing.", "D. Text."),
        answer="A",
        subtitles=subtitles,
    )


def test_spread_thins_evenly_and_fills_the_widest_gaps() -> None:
    assert spread([0.0, 1.0, 2.0, 3.0, 4.0], 3, 5.0) == [0.0, 2.0, 4.0]
    assert spread([0.0, 1.0, 2.0, 3.0], 4, 4.0) == [0.0, 1.0, 2.0, 3.0]
    assert spread([0.0], 3, 8.0) == [0.0, 4.0, 6.0]  # gap 0-8 split at 4, then 4-8 at 6
    assert spread([], 2, 4.0) == [2.0, 3.0]


def test_baselines_on_a_clip_with_known_cuts(clip: Clip, tmp_path: Path) -> None:
    q = question(clip("h264_mp4"))
    req = Request(budget=4, subtitles=False)
    uni = Uniform().plan(q, req)
    cost = GridCost("m", cell=32, min_tokens=1, max_tokens=4096, extra=2)
    cap = 4 * cost.tokens(320, 180)  # the clip's own size: never enlarged
    for side, frames in ((224, cap // cost.tokens(224, 126)), (896, 4)):
        same = Uniform(side).plan(q, req)
        assert [s for _, s in same.frames] == [side] * req.budget  # as many frames, other tokens
        traded = Uniform(side).plan(q, Request(4, False, cap, cost))
        assert [s for _, s in traded.frames] == [side] * frames  # as many tokens, other frames
    assert [t for t, _ in uni.frames] == pytest.approx([1.0, 3.0, 5.0, 7.0])
    assert {side for _, side in uni.frames} == {DEFAULT_SIDE}
    assert len(Fps().plan(q, req).frames) == 4

    keys, _, _ = Keyframes(tmp_path).scanned(q)
    assert keys == pytest.approx([0.0, 2.0, 4.0, 6.0])  # fixed 2 s GOP

    cuts, seconds, duration = Scene(tmp_path).scanned(q)
    # FFmpeg's score is min(mafd, |mafd - previous mafd|): the cut out of the still shot counts,
    # the cut at the end of the pan does not (the pan's own frame differences mask it)
    assert cuts == pytest.approx([0.0, CUTS_S[0]], abs=0.05)
    assert seconds > 0 and duration == pytest.approx(8.0, abs=0.1)
    again = Scene(tmp_path).plan(q, req)  # cached: same answer, same measured cost
    assert again.prep_s == seconds and len(again.frames) == 4

    kept, _, _ = Mpdecimate(tmp_path).scanned(q)
    fps = 24
    static = [t for t in kept if 0.01 < t < CUTS_S[0] - 0.01 or CUTS_S[1] + 0.05 < t < BURST_S[0]]
    assert static == []  # still frames are near-duplicates of the last kept one
    panning = [t for t in kept if CUTS_S[0] <= t < CUTS_S[1]]
    assert len(panning) == int((CUTS_S[1] - CUTS_S[0]) * fps)  # every panned frame differs
    assert any(BURST_S[0] <= t < BURST_S[1] for t in kept)


@pytest.mark.parametrize("name", ["fps1", "keyframe", "scene", "mpdecimate", "videoctx"])
def test_baselines_may_use_small_frames_too(clip: Clip, tmp_path: Path, name: str) -> None:
    """The same choice of moments with a larger budget: as many small frames as the cap buys."""
    q, make = question(clip("h264_mp4")), methods(tmp_path)
    cost = GridCost("m", cell=8, min_tokens=1, max_tokens=4096, extra=2)
    small = Sized(make[name](), 160)
    each, cap = cost.tokens(160, 90), 3 * cost.tokens(320, 180)
    n = cap // each
    assert n > 6
    plan = small.plan(q, Request(3, False, cap, cost))
    assert {side for _, side in plan.frames} == {160} and len(plan.frames) * each <= cap
    assert [t for t, _ in plan.frames] == [
        t for t, _ in make[name]().plan(q, Request(n, False)).frames
    ]
    assert len(small.plan(q, Request(3, False)).frames) == 3  # with matched frames: as many
    assert make[f"{name}-320"]().name == f"{name}-320"
    assert make[f"{name}-320"]().cache == make[name]().cache  # one scan serves both


def test_motus_plans_and_fits_a_token_cap(clip: Clip, tmp_path: Path) -> None:
    q = question(clip("h264_mp4"))
    m = Motus("motus", tmp_path)
    plan = m.plan(q, Request(budget=6, subtitles=False))
    assert len(plan.frames) == 6 and plan.prep_s > 0
    model = GridCost("test", cell=32, min_tokens=4, max_tokens=4096, extra=2)
    one = model.tokens(320, 180)  # the clip is smaller than every tier above 320
    capped = m.plan(q, Request(budget=6, subtitles=False, token_cap=3 * one, model=model))
    assert sum(model.tokens(*_fit(side)) for _, side in capped.frames) <= 3 * one


def _fit(side: int) -> tuple[int, int]:
    from motus.frames import fit

    return fit(320, 180, side)


def test_grid_cost_and_fit_tokens() -> None:
    g = GridCost("g", cell=32, min_tokens=4, max_tokens=1024, extra=2)
    assert g.size(448, 252) == (448, 256) and g.tokens(448, 252) == 14 * 8 + 2
    assert g.size(64, 36) == (96, 64)  # scaled up to at least 4 cells
    w, h = g.size(4000, 4000)
    assert (w // 32) * (h // 32) <= 1024
    frames = [
        Frame(t=0.0, index=0, tier=896, novelty=3.0, segment=0),
        Frame(t=1.0, index=1, tier=896, novelty=1.0, segment=0),
        Frame(t=2.0, index=2, tier=448, novelty=0.5, segment=1),
    ]
    cost = g.tier_cost(1280, 720)
    total = sum(cost(f.tier) for f in frames)
    fitted = fit_tokens(frames, total - 1, cost, (224, 448, 896))
    assert [f.tier for f in fitted] == [896, 448, 448]  # the less novel 896 frame steps down
    tiny = fit_tokens(frames, cost(224) * 2, cost, (224, 448, 896))
    assert [f.t for f in tiny] == [0.0, 1.0] and {f.tier for f in tiny} == {224}


def test_fit_tokens_fill_spends_what_is_left_on_the_top_ranked() -> None:
    g = GridCost("g", cell=32, min_tokens=4, max_tokens=4096, extra=2)
    cost = g.tier_cost(1280, 720)
    ladder = (224, 448, 896)
    frames = [
        Frame(t=float(i), index=i, tier=tier, novelty=0.0, segment=0)
        for i, tier in enumerate([224, 448, 448, 448])
    ]
    rank = [0.1, 5.0, 1.0, 2.0]  # frame 1 is the most detailed
    cap = 4 * cost(448)  # matched tokens: four frames at the middle tier
    assert fit_tokens(frames, cap, cost, ladder, rank) == frames  # under the cap: unchanged
    filled = fit_tokens(frames, cap, cost, ladder, rank, fill=True)
    spent = sum(cost(f.tier) for f in filled)
    assert spent <= cap
    # what is left after any further step up would pass the cap
    for f in filled:
        up = [x for x in ladder if x > f.tier]
        assert not up or spent + cost(up[0]) - cost(f.tier) > cap
    assert filled[0].tier == 448  # the one step that fits: the flat frame back to the middle
    wide = fit_tokens(frames, 2 * cap, cost, ladder, rank, fill=True)
    assert wide[1].tier == 896  # given room, the most detailed frame gets the top rung


def test_fit_grid_recovers_a_known_model() -> None:
    truth = GridCost("q", cell=32, min_tokens=8, max_tokens=1024, extra=2)
    measured = [(w, h, truth.tokens(w, h)) for w, h in costs.SIZES]
    grid, err = costs.fit_grid("q", measured)
    assert err == 0 and all(grid.tokens(w, h) == n for w, h, n in measured)
    odd = GridCost("q", cell=32, min_tokens=8, max_tokens=2116, extra=2)  # llama.cpp's default
    grid, err = costs.fit_grid("q", [(w, h, odd.tokens(w, h)) for w, h in costs.SIZES])
    assert err == 0 and grid == odd


def test_prompt_layout_and_subtitles() -> None:
    q = question(Path("v.mp4"))
    tr = Transcript(
        (Cue(0.0, 2.0, "intro words"), Cue(2.0, 4.0, "middle words"), Cue(6.0, 8.0, "late words")),
        source="dataset",
        origin="v.srt",
    )
    sub = prompt.subtitle_text(tr, [1.0, 6.5], "sampled")
    assert sub == prompt.SUBTITLE_HEADER + "intro words\nlate words"
    assert prompt.subtitle_text(tr, [1.0], "full") == prompt.SUBTITLE_HEADER + (
        "intro words\nmiddle words\nlate words"
    )
    assert prompt.subtitle_text(None, [1.0], "sampled") == prompt.SUBTITLE_HEADER + (
        "No subtitles available"
    )
    assert prompt.subtitle_text(tr, [1.0], "none") is None
    parts = prompt.build(q, [(1.0, b"jpg1"), (6.5, b"jpg2")], sub)
    assert [p["type"] for p in parts] == ["text", "image_url", "text", "image_url", "text"]
    assert parts[0]["text"] == "<1.0 seconds>" and parts[2]["text"] == "<6.5 seconds>"
    tail = parts[-1]["text"]
    assert tail.startswith(prompt.SUBTITLE_HEADER) and tail.endswith(prompt.INSTRUCTION)
    assert "Question: What appears after the second cut?\nOptions:\nA. A square." in tail


@pytest.mark.parametrize(
    ("reply", "letter"),
    [
        ("A", "A"),
        ("B.", "B"),
        ("(C)", "C"),
        ("D. Text.", "D"),
        ("The answer is B", "B"),
        ("Answer: C", "C"),
        ("B. A circle.", "B"),  # its own option text, which starts with "A"
        ("A circle", "B"),  # only the option text
        ("I think it is A because the square appears", "A"),
        ("A or B", None),
        ("B. A square.", None),  # letter and text disagree
        ("none of them", None),
        ("E", None),  # only four options
    ],
)
def test_parse_answer(reply: str, letter: str | None) -> None:
    options = ("A. A square.", "B. A circle.", "C. Nothing.", "D. Text.")
    assert prompt.parse_answer(reply, options) == letter


def test_parse_answer_egoschema_names() -> None:
    options = ("A. C is cooking.", "B. C is doing laundry.", "C. C cleans.", "D. C sleeps.")
    assert prompt.parse_answer("C is cooking.", options) == "A"  # "C" is the camera wearer
    assert prompt.parse_answer("C", options) == "C"
    assert prompt.parse_answer("B. C is doing", options) == "B"  # cut after so many tokens
    assert prompt.parse_answer("B. C is cooking", options) is None  # the words of another one
    assert prompt.parse_answer("B. C", options) is None  # too little to tell
    assert prompt.parse_answer("B.", options) == "B"


def test_spread_tells_luck_from_a_real_difference() -> None:
    rng = np.random.default_rng(0)

    def rows(rates: list[float], together: bool = False) -> list[dict[str, Any]]:
        same = {"task": "t", "split": "dev", "subtitles": "none", "match": "tokens", "budget": 8}
        out = []
        for i, rate in enumerate(rates):
            for v in range(40):
                video_right = rng.random() < rate
                for q in range(3):
                    right = video_right if together else bool(rng.random() < rate)
                    row = {"method": f"m{i}", "video": str(v), "qid": f"{v}-{q}", "correct": right}
                    out.append(same | row)
        return out

    (luck,) = score.spread(rows([0.55] * 8), draws=1000)
    assert luck["methods"] == 8 and luck["n"] == 120 and luck["p"] > 0.05
    assert luck["lowest"] < 0.55 < luck["highest"]
    (real,) = score.spread(rows([0.55] * 7 + [0.85]), draws=1000)
    assert real["p"] < 0.01
    # A video's answers going right and wrong together spreads the methods out, which is no
    # evidence of a difference. (In 4,000 simulated cases p <= 0.1 came up 7.6% of the time.)
    ps = [score.spread(rows([0.55] * 8, together=True), draws=100)[0]["p"] for _ in range(60)]
    assert np.mean([p <= 0.1 for p in ps]) <= 0.25
    text = score.spread_text([luck])
    assert "8 methods from" in text and "120 questions" in text
    assert score.spread(rows([0.5, 0.6])) == [] and score.spread_text([]) == ""


def test_mcnemar_and_cluster_ci() -> None:
    assert score.mcnemar(0, 5) == pytest.approx(0.0625)
    assert score.mcnemar(3, 3) == 1.0
    assert score.mcnemar(0, 0) == 1.0
    assert score.cluster_ci({"a": [1.0, 1.0], "b": [1.0]}) == (1.0, 1.0)
    lo, hi = score.cluster_ci({str(i): [float(i % 2)] for i in range(40)})
    assert lo < 0.5 < hi


class FakeVLM(BaseHTTPRequestHandler):
    seen: ClassVar[list[dict[str, Any]]] = []

    def log_message(self, *args: Any) -> None:
        pass

    def _send(self, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        models = {"data": [{"id": "fake"}]}
        self._send(models if self.path == "/v1/models" else {"status": "ok"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self._send({"tokens": body["content"].split()})
            return
        FakeVLM.seen.append(body)
        parts = body["messages"][0]["content"]
        images = sum(p["type"] == "image_url" for p in parts)
        says, other = "AB" if images % 2 == 0 else "BA"
        top = {says: 0.6, f" {says}": 0.1, other: 0.2, "The": 0.05}
        first = {"top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in top.items()]}
        self._send(
            {
                "choices": [{"message": {"content": says}, "logprobs": {"content": [first]}}],
                "usage": {"prompt_tokens": 40 + 30 * images, "completion_tokens": 1},
                "timings": {"prompt_ms": 5.0, "predicted_ms": 1.0},
            }
        )


@pytest.fixture
def fake_vlm() -> Iterator[str]:
    FakeVLM.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeVLM)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


SRT = """1
00:00:00,000 --> 00:00:04,000
<font color="white" size=".72c">a texture on the left</font>

2
00:00:05,000 --> 00:00:08,000
<font color="white" size=".72c">now watch the square</font>
"""


@pytest.fixture
def go(
    clip: Clip, tmp_path: Path, fake_vlm: str, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., Path]:
    """Run ``bench.run`` on a tiny Video-MME (one clip, two questions) in ``tmp_path``."""
    pd = pytest.importorskip("pandas")
    data = tmp_path / "data"
    (data / "videomme" / "videos").mkdir(parents=True)
    (data / "videomme" / "subtitles" / "subtitle").mkdir(parents=True)
    shutil.copy(clip("h264_mp4"), data / "videomme" / "videos" / "v1.mp4")
    (data / "videomme" / "subtitles" / "subtitle" / "v1.srt").write_text(SRT)
    pd.DataFrame(
        {
            "video_id": ["001", "001"],
            "duration": ["short", "short"],
            "domain": ["Knowledge", "Knowledge"],
            "sub_category": ["x", "x"],
            "url": ["", ""],
            "videoID": ["v1", "v1"],
            "question_id": ["001-1", "001-2"],
            "task_type": ["Counting Problem", "Object Recognition"],
            "question": ["How many cuts?", "What moves?"],
            "options": [["A. 2.", "B. 3.", "C. 1.", "D. 0."]] * 2,
            "answer": ["A", "B"],
        }
    ).to_parquet(data / "videomme" / "annotations.parquet")
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "videomme_v1.json").write_text(json.dumps({"dev": ["v1", "absent"], "test": []}))
    frame = pd.read_parquet(data / "videomme" / "annotations.parquet")
    extra = frame.iloc[:1].assign(videoID="absent", question_id="002-1")
    pd.concat([frame, extra]).to_parquet(data / "videomme" / "annotations.parquet")
    monkeypatch.setattr("bench.data.datasets.SPLITS_DIR", splits)

    def start(*extra: str) -> Path:
        argv = [
            "--server-url", fake_vlm,
            "--methods", "uniform,keyframe,motus",
            "--budgets", "2,3",
            "--data", str(data),
            "--out", str(tmp_path / "results"),
            "--cache", str(tmp_path / "cache"),
            "--name", "smoke",
            *extra,
        ]  # fmt: skip
        run.main(argv)
        named = [b for a, b in pairwise(extra) if a == "--name"]
        return tmp_path / "results" / (named or ["smoke"])[-1]

    return start


def test_budgeted_run(go: Callable[..., Path], tmp_path: Path) -> None:
    budgeted = ("--name", "budgeted", "--subtitles", "budgeted", "--match", "tokens")
    both = ("--methods", "uniform-224,uniform-224+speech")
    out = go(*budgeted, *both)
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * 2 * 2 and not any("error" in r for r in rows)
    assert all(r["speech_chars"] > 0 and r["frames"] for r in rows)
    texts = [b["messages"][0]["content"][-1].get("text", "") for b in FakeVLM.seen]
    both_cues = "[0s] a texture on the left now watch the square"  # one window, with its time
    assert sum(both_cues in t for t in texts) == len(rows) / 2

    calls = len(FakeVLM.seen)
    out = go("--name", "woven", *budgeted[2:], "--methods", "uniform-224+woven", "--budgets", "3")
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(r["speech_chars"] > 0 and r["frames"] for r in rows)
    parts = [p.get("text", "") for p in FakeVLM.seen[-1]["messages"][0]["content"]]
    at = [i for i, text in enumerate(parts) if "speech:" in text]
    first = next(i for i, text in enumerate(parts) if text == "")  # an image
    assert len(FakeVLM.seen) > calls and at and at[-1] > first and at[-1] < len(parts) - 1
    assert prompt.SUBTITLE_HEADER not in "".join(parts)
    for wrong in (("--subtitles", "budgeted"), both):  # needs matched tokens; needs the budget
        with pytest.raises(SystemExit, match="budgeted"):
            go("--name", "wrong", *wrong)


def test_the_question_alone_is_a_floor(go: Callable[..., Path]) -> None:
    out = go("--name", "floor", "--methods", "blind", "--budgets", "8", "--untimed")
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(r["frames"] == [] and r["pred"] for r in rows)
    (part,) = FakeVLM.seen[-1]["messages"][0]["content"]
    assert part["text"].startswith("Question: ")


def test_frames_fetched_together_are_the_same(clip: Clip) -> None:
    path = clip("h264_mp4")
    plans = [
        Plan(((0.4, 320), (1.0, 320), (2.52, 320)), 0.0, 0.0),
        Plan(((1.0, 320), (1.0, 160), (3.0, 320)), 0.0, 0.0),
    ]
    together, apart = run.Frames(), run.Frames()
    together.fetch(path, plans, at_once=2)
    assert set(together.single) == {x for p in plans for x in p.frames}
    for p in plans:
        assert together.get(path, p)[0] == apart.get(path, p)[0]
    assert not apart.single
    together.get(clip("vp9_webm"), plans[0])
    assert not together.single  # another video: nothing of the last one is kept


def test_run_end_to_end(
    go: Callable[..., Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    out = go("--subtitles", "sampled")
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * 3 * 2  # questions x methods x budgets
    for r in rows:
        assert r["pred"] == ("A" if len(r["frames"]) % 2 == 0 else "B")
        assert r["correct"] == (r["pred"] == r["gold"])
        assert r["prompt_tokens"] == 40 + 30 * len(r["frames"]) and r["vlm_s"] > 0
        assert r["p_gold"] == (0.7 if r["correct"] else 0.2)  # "C" and "D" were not reported
        assert r["p"][r["gold"]] == r["p_gold"] and sum(r["p"].values()) == pytest.approx(1)
    texts = [
        p["text"]
        for body in FakeVLM.seen
        for p in body["messages"][0]["content"]
        if p["type"] == "text"
    ]
    assert any(t.startswith(prompt.SUBTITLE_HEADER) for t in texts)
    assert not any("<font" in t for t in texts)  # markup stripped
    meta = json.loads((out / "run.json").read_text())
    assert meta["missing_videos"] == ["absent"] and meta["questions"] == 2
    assert len(meta["warm_up_s"]) >= 2  # answered before the first timed question
    assert len(FakeVLM.seen) == len(rows) + len(meta["warm_up_s"])

    calls = len(FakeVLM.seen)
    go("--subtitles", "sampled")  # resume: nothing left to do, and the record stays as it was
    assert len(FakeVLM.seen) == calls and json.loads((out / "run.json").read_text()) == meta
    go("--subtitles", "sampled", "--budgets", "2,3,4")
    more = json.loads((out / "run.json").read_text())
    assert [m["started"] for m in more["earlier_runs"]] == [meta["started"]]
    assert len(FakeVLM.seen) == calls + 2 * 3 + len(more["warm_up_s"])

    (tmp_path / "cache" / prep.MARK).touch()  # as bench.prep leaves it
    go("--plan-only", "--name", "later")
    calls = len(FakeVLM.seen)
    assert not any(body["cache_prompt"] for body in FakeVLM.seen)
    go("--untimed", "--name", "busy")
    warm = len(json.loads((tmp_path / "results" / "busy" / "run.json").read_text())["warm_up_s"])
    sent = [(b["cache_prompt"], b["messages"][0]["content"]) for b in FakeVLM.seen[calls:]][warm:]
    assert len(sent) == 2 * len(rows)  # the frames alone, then the frames and the question
    known: list[object] = []
    for (cached, frames), (again, full) in zip(sent[::2], sent[1::2], strict=True):
        assert again and full[:-1] == frames and "Question: " in full[-1]["text"]
        assert cached == (frames == known)  # new frames always start from scratch
        known = frames
    assert sum(cached for cached, _ in sent[::2]) >= 4  # uniform and keyframe repeat theirs
    busy = (tmp_path / "results" / "busy" / "rows.jsonl").read_text().splitlines()
    assert len(busy) == len(rows)
    assert all(json.loads(line)[k] is None for line in busy for k in run.TIMES)
    later = tmp_path / "results" / "later"
    plans = [json.loads(line) for line in (later / "plans.jsonl").read_text().splitlines()]
    assert {r["prep_s"] for r in plans} == {None} and {r["prep_s"] for r in rows} != {None}
    assert "parallel" in json.loads((later / "run.json").read_text())["prep_times"]

    assert len(load("videomme", "dev", data, ["short"]).questions) == 2
    assert load("videomme", "dev", data, ["long"]).total_questions == 0
    with pytest.raises(ValueError, match="only Video-MME has them"):
        load("egoschema", "dev", data, ["short"])

    heard = go("--plan-only", "--subtitled", "--name", "heard")
    assert len((heard / "plans.jsonl").read_text().splitlines()) == len(rows)
    for srt in data.rglob("*.srt"):
        srt.unlink()
    with pytest.raises(SystemExit, match="no videomme/dev videos"):
        go("--plan-only", "--subtitled", "--name", "none-heard")

    score.main([str(out), "--by", "task_type"])
    table = [line for line in capsys.readouterr().out.splitlines() if "| uniform |" in line]
    assert table[-3] == "| 2 | uniform | 100 | 0 |"  # "A" for two frames: right on counting only
    summary = json.loads((out / "summary.json").read_text())
    cells = {(e["method"], e["budget"]): e for e in summary}
    assert cells[("uniform", 2)]["accuracy"] == 0.5  # "A" for two frames: right once
    assert cells[("uniform", 2)]["p_gold"] == pytest.approx(0.45)
    versus = cells[("motus", 3)]["vs_baseline"]
    assert versus["baseline"] == "uniform" and versus["p_gold"] == 0  # as many frames each
    assert (out / "summary.md").read_text().startswith("### videomme dev")


def test_prepare_does_each_piece_of_work_once(clip: Clip, tmp_path: Path) -> None:
    names = ["uniform", "keyframe", "motus-fast", "motus-fast-v2"]  # the last two share an index
    cache = tmp_path / "cache"
    q = question(clip("h264_mp4"))
    assert prep.prepare(names, [q, q], cache, jobs=2) == []
    assert prep.shared_cpu(cache) and not prep.shared_cpu(tmp_path)
    assert sorted(p.name for p in cache.iterdir()) == [prep.MARK, "keyframe", "motus-fast"]
    assert len(list((cache / "keyframe").iterdir())) == 1
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    failed = prep.prepare(["keyframe"], [q, question(broken)], cache, jobs=2)
    assert len(failed) == 1 and failed[0].startswith("keyframe broken: ")


def _fake_server(path: Path, listing: str) -> Path:
    lines = "".join(f"echo '{line}'\n" for line in listing.splitlines())
    path.write_text("#!/bin/sh\n" + lines)
    path.chmod(0o755)
    return path


def test_a_scout_looks_while_it_prepares(clip: Clip, tmp_path: Path) -> None:
    """So that a run only adds what a question points at, and still counts the time."""
    q, scout = question(clip("h264_mp4")), methods(tmp_path)["scout-320"]()
    assert isinstance(scout, Motus)
    scout.prepare(q)
    (kept,) = tmp_path.rglob("thumbs.npz")
    before = kept.read_bytes()
    plan = scout.plan(q, Request(4, False))
    assert len(plan.frames) == 4 and kept.read_bytes() == before
    ix = scout.index(q)
    assert plan.prep_s == pytest.approx(ix.meta["timings_s"]["index"] + ix.thumbs_s)
    assert ix.thumbs_s > 0


@pytest.mark.parametrize("name", ["scout-320", "uniform-320"])
def test_asking_again_keeps_the_frames_and_adds_others(
    clip: Clip, tmp_path: Path, name: str
) -> None:
    q, make = question(clip("h264_mp4")), methods(tmp_path)
    cost = GridCost("m", cell=32, min_tokens=1, max_tokens=4096, extra=2)
    each = cost.tokens(320, 180)

    def times(method: str, budget: int) -> list[float]:
        plan = make[method]().plan(q, Request(budget, False, budget * each, cost))
        assert {side for _, side in plan.frames} == {320}
        return [t for t, _ in plan.frames]

    first, second, third = (times(f"{name}-again", n) for n in (4, 8, 16))
    assert [len(first), len(second), len(third)] == [4, 8, 16]
    assert first == times(name, 4)  # nothing to add to yet
    assert set(first) < set(second) < set(third) and third == sorted(third)
    assert max(b - a for a, b in itertools.pairwise(third)) < 8.0 / 16 * 3


def test_even_sampling_refines_where_the_gaps_are_widest() -> None:
    assert halvings(4) == [4] and halvings(32) == [4, 8, 16, 32]
    assert widest_gaps([1.0, 3.0, 5.0, 7.0], 3, 8.0) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    ends = widest_gaps([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 2, 8.0)
    assert ends == pytest.approx([1 / 3, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8 - 1 / 3])


def test_belief_in_each_option_comes_from_the_first_token() -> None:
    first = {"A": math.log(0.5), " A": math.log(0.1), "C": math.log(0.3), "The": math.log(0.02)}
    p = prompt.option_probs(first, "ABCD")
    assert p is not None and sum(p.values()) == pytest.approx(1)
    assert p["A"] / p["C"] == pytest.approx(2)  # both spellings of the letter count
    assert p["B"] == p["D"] == pytest.approx(0.02 / 0.94)  # unseen: at most the least seen
    assert prompt.option_probs({"The": -0.1, "": -3.0}, "ABCD") is None
    assert prompt.option_probs({}, "ABCD") is None


def test_what_the_model_server_is_started_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bench import vlm

    monkeypatch.setattr(vlm, "model_files", lambda *_: (Path("lm.gguf"), Path("proj.gguf"), []))
    monkeypatch.setattr(vlm, "binary", lambda: ("llama-server", {"PATH": "/bin"}, []))
    server = vlm.Server(vlm.BACKENDS["qwen3vl-2b"], tmp_path, tmp_path / "log")
    cmd, env = server.command()
    secret = {"LLAMA_API_KEY": server.key, "LLAMA_ARG_ALIAS": server.name}
    assert env == {"PATH": "/bin", "LLAMA_ARG_CACHE_RAM": "0"} | secret  # no old prompts in RAM
    assert cmd[cmd.index("--parallel") + 1] == "1"
    assert not {server.key, server.name} & set(cmd) and server.key not in repr(server)
    assert server.key != vlm.Server(server.backend, tmp_path, tmp_path / "log").key


def test_only_our_own_model_server_will_do(fake_vlm: str, tmp_path: Path) -> None:
    from bench import vlm

    server = vlm.Server(vlm.BACKENDS["qwen3vl-2b"], tmp_path, tmp_path / "log")
    server.port = int(fake_vlm.rsplit(":", 1)[1])
    assert not server._ours()  # somebody else was quicker to take the port
    server.name = "fake"
    assert server._ours()


@pytest.mark.skipif(os.name == "nt", reason="the stand-in is a shell script")
def test_llama_server_choice_prefers_a_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bench import vlm

    (tmp_path / "bin").mkdir()
    cpu = _fake_server(tmp_path / "bin" / "llama-server", "Available devices:\n  (none)")
    assert vlm.devices(str(cpu), {}) == []
    lib = tmp_path / "ollama"
    (lib / "cuda_v12").mkdir(parents=True)
    gpu = _fake_server(lib / "llama-server", "noise\nAvailable devices:\n  CUDA0: A GPU (8 GB)")
    assert vlm.devices(str(gpu), {}) == ["CUDA0: A GPU (8 GB)"]
    assert vlm.devices(str(tmp_path / "missing"), {}) == []

    monkeypatch.delenv("MOTUS_LLAMA_SERVER", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr(vlm, "OLLAMA_LIB", lib)
    exe, env, devs = vlm.binary()  # the CPU-only build on PATH loses to the bundled GPU one
    assert exe == str(gpu) and devs == ["CUDA0: A GPU (8 GB)"]
    assert env["LD_LIBRARY_PATH"].split(":")[:2] == [str(lib), str(lib / "cuda_v12")]
    monkeypatch.setenv("MOTUS_LLAMA_SERVER", str(cpu))
    assert vlm.binary()[0] == str(cpu)  # an explicit choice always wins


def test_motus_asr_hears_the_soundtrack_not_the_subtitle_file(
    whisper: type[FakeWhisper], clip: Clip, tmp_path: Path
) -> None:
    video = tmp_path / "videos" / "v1.mp4"
    video.parent.mkdir()
    shutil.copy(clip("h264_mp4"), video)
    srt = tmp_path / "subtitles" / "v1.srt"  # kept apart from the videos, as Video-MME does
    srt.parent.mkdir()
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nA square.\n\n")
    m = Motus("motus-asr", tmp_path / "cache", asr="base")
    assert m.cache.name == "motus-full-asr-base"
    plan = m.plan(question(video, srt), Request(budget=4, subtitles=False))
    ix = m.index(question(video, srt))
    assert ix.transcript is not None and ix.transcript.source == "asr"  # the .srt is not read
    assert len(plan.frames) == 4 and len(whisper.calls) == 1
    plain = Motus("motus", tmp_path / "cache").index(question(video, srt))
    assert plain.transcript is not None and plain.transcript.source == "file"  # its own cache

    beside = tmp_path / "beside" / "v2.mp4"  # a sidecar would win over speech recognition
    beside.parent.mkdir()
    shutil.copy(clip("h264_mp4"), beside)
    shutil.copy(srt, beside.with_suffix(".srt"))
    with pytest.raises(RuntimeError, match="sidecar subtitles found"):
        Motus("motus-asr", tmp_path / "cache", asr="base").index(question(beside))


def test_runs_with_speech_recognition_need_the_local_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from motus import asr

    models = tmp_path / "models"
    monkeypatch.setenv("MOTUS_WHISPER_DIR", str(models))
    chosen = [Motus("motus-asr", tmp_path, asr="base"), Motus("motus", tmp_path)]
    monkeypatch.setattr(asr, "available", lambda: False)
    with pytest.raises(SystemExit, match="not installed"):
        check_asr(chosen, models)
    monkeypatch.setattr(asr, "available", lambda: True)
    with pytest.raises(SystemExit, match="fetch --only whisper-base"):
        check_asr(chosen, models)
    (models / "whisper-base").mkdir(parents=True)
    (models / "whisper-base" / "model.bin").write_bytes(b"")
    check_asr(chosen, models)  # ready: no download can happen mid-run
    check_asr([Motus("motus", tmp_path)], models)  # nothing to check without asr


def spoken(n: int = 80) -> Transcript:
    cues = [Cue(i / 10, i / 10 + 0.1, f"word{i} said here now") for i in range(n)]
    cues[70] = Cue(7.0, 7.1, "a zebra walks past")
    return Transcript(tuple(cues), "file", "test")


@pytest.mark.parametrize("name", ["uniform", "uniform-224", "keyframe", "shares", "motus-fast"])
def test_budgeted_speech_is_paid_for_from_the_same_tokens(
    clip: Clip, tmp_path: Path, name: str
) -> None:
    def count(text: str) -> int:
        return len(text.split())

    q = replace(question(clip("h264_mp4")), question="What does the zebra do?")
    each = GridCost("t", cell=32, min_tokens=1, max_tokens=10_000, extra=2)
    make = methods(tmp_path / "cache")
    cap = 6 * each.tokens(320, 180)
    req = Request(6, True, cap, each)
    tr = spoken()

    plan, text = speech.with_cues(make[name](), q, req, tr, count)
    used = speech.frame_tokens(q, req, plan)
    assert used + count(text) <= cap and plan.frames
    assert used + count(text) > cap - 2 * each.tokens(320, 180)  # and little is left over
    shown = [c.text for c in tr.cues if any(c.t0 <= t < c.t1 for t, _ in plan.frames)]
    assert text == prompt.SUBTITLE_HEADER + "\n".join(shown)

    inner = make[name + "+speech"]()
    assert isinstance(inner, WithSpeech) and inner.name == name + "+speech"
    plan, text = speech.with_excerpts(inner.inner, q, req, tr, count, inner.share)
    assert "zebra" in text and count(text) <= inner.share * cap
    assert speech.frame_tokens(q, req, plan) + count(text) <= cap
    assert speech.frame_tokens(q, req, plan) >= (1 - inner.share) * cap - each.tokens(320, 180)

    plan, text = speech.with_excerpts(inner.inner, q, req, None, count, inner.share)
    assert text.endswith("No subtitles available") and plan.frames

    woven = make[name + "+woven"]()
    assert isinstance(woven, WithSpeech) and woven.name == name + woven.kind == name + "+woven"
    plan, lines = speech.with_woven(woven.inner, q, req, tr, count, woven.share, "+woven")
    assert any("zebra" in x.words for x in lines) and plan.frames
    spent = sum(count(prompt.said(line)) for line in lines)
    assert cap / 2 < speech.frame_tokens(q, req, plan) + spent <= cap
    assert speech.with_woven(woven.inner, q, req, None, count, woven.share)[1] == []
    more, only = speech.with_woven(woven.inner, q, req, tr, count, woven.share, "+matched")
    assert sum(x.words.count("zebra") for x in only) == 1 and len(more.frames) > 0
    assert sum(len(x.words) for x in only) <= sum(len(x.words) for x in lines)
    plan, lines = speech.with_woven(woven.inner, q, req, tr, lambda text: 150, 1.0)
    assert plan.frames and lines  # dear speech and nothing kept back for frames: still both
    assert speech.frame_tokens(q, req, plan) + 150 * len(lines) <= cap
    with pytest.raises(RuntimeError, match="budgeted"):
        inner.plan(q, req)


def test_moments_asks_about_one_frame_at_a_time(clip: Clip, fake_vlm: str, tmp_path: Path) -> None:
    path = clip("h264_mp4")
    options = ("A. one", "B. two", "C. three", "D. four")
    qs = [
        Question("videomme", f"v-{i}", "v", path, f"question {i}?", options, gold)
        for i, gold in enumerate("AB")
    ]
    picker = Motus("motus-fast", tmp_path / "cache", detail="fast")
    found = moments.candidates(picker.index(qs[0]), 4)
    t = picker.index(qs[0]).t
    assert {(k, kind) for k, kind, _ in found} == {
        (k, kind) for k in range(4) for kind in moments.KINDS
    }  # a keyframe every 2 s: one in each 2 s slice
    for k, kind, at in found:
        assert np.abs(t - at).min() < 1e-9 and 2 * k <= at < 2 * k + 2, kind
    calm = {k: at for k, kind, at in found if kind == "calm"}
    assert not 2.6 < calm[1] < 3.4  # the cut at 3 s is inside slice 1, and avoided

    rows_path = tmp_path / "rows.jsonl"
    client = Client(fake_vlm)
    moments.run(client, qs, picker, 4, rows_path)
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    asked = [r for r in rows if r["kind"] != "finished"]
    assert len(asked) == 2 * (1 + len(found))
    for r in asked:  # the stand-in says A without a frame and B with one
        assert r["pred"] == ("A" if r["kind"] == "blind" else "B")
        assert r["p_gold"] == (0.7 if r["correct"] else 0.2) and set(r["p"]) == set("ABCD")
    images = [
        sum(part["type"] == "image_url" for part in body["messages"][0]["content"])
        for body in FakeVLM.seen
    ]
    assert max(images) == 1

    calls = len(FakeVLM.seen)
    assert moments.run(client, qs, picker, 4, rows_path) == 0  # finished: nothing asked again
    assert len(FakeVLM.seen) == calls
    keep = [r for r in rows if r["kind"] not in ("finished", "calm")]  # as if stopped early
    rows_path.write_text("".join(json.dumps(r) + "\n" for r in keep))
    moments.run(client, qs, picker, 4, rows_path)
    again = [json.loads(line) for line in rows_path.read_text().splitlines()]
    key = operator.itemgetter("qid", "kind", "slice")
    assert sorted(map(str, map(key, again))) == sorted(map(str, map(key, rows)))


def test_moments_score_finds_the_signal_that_points_at_the_answer(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    slices, rows, said = 8, [], {}
    for i in range(40):
        useful = rng.permutation(slices).astype(np.float64)  # p(gold) grows with it
        qid, video = f"q{i}", f"v{i // 2}"
        said[qid] = {"good": useful, "bad": -useful, "flat": np.zeros(slices)}
        rows.append({"qid": qid, "video": video, "slice": None, "kind": "blind", "p_gold": 0.2})
        for k in range(slices):
            p = 0.3 + 0.05 * float(useful[k])
            cell = {"qid": qid, "video": video, "slice": k}
            rows.append({**cell, "kind": "middle", "p_gold": p})
            rows.append({**cell, "kind": "calm", "p_gold": p + 0.02})
    found = {e["signal"]: e for e in moments_score.by_signal(rows, said, slices)}
    assert set(found) == {"good", "bad"}  # a flat signal says nothing
    assert found["good"]["corr"] == pytest.approx(1) and found["bad"]["corr"] == pytest.approx(-1)
    assert found["good"]["lift"] == pytest.approx(0.05 * (6.5 - 3.5))  # the best two of eight
    middle, calm = moments_score.by_kind(rows)
    assert middle["kind"] == "middle" and middle["vs_middle"] == 0
    assert calm["vs_middle"] == pytest.approx(0.02) and calm["ci"] == pytest.approx((0.02, 0.02))
    text = moments_score.table([middle, calm], list(found.values()), 0.2)
    assert "| calm | 320 | 49.5 | +2.0 [+2.0, +2.0] |" in text and "no frame at all: 20.0" in text


def test_ties_share_the_top_quarter() -> None:
    y = np.arange(8.0)
    x = np.array([0, 0, 0, 0, 0, 1, 1, 1.0])  # three slices tied for two places
    lift, _ = moments_score.agreement(x, y) or (0.0, 0.0)
    assert lift == pytest.approx(6.0 - 3.5)
    assert moments_score.ranks(np.array([5.0, 1.0, 5.0, 3.0])).tolist() == [2.5, 0.0, 2.5, 1.0]
    assert moments_score.agreement(np.ones(8), y) is None


def test_every_signal_is_read_per_slice(clip: Clip, tmp_path: Path) -> None:
    q = replace(question(clip("h264_mp4")), question="What does the zebra do at the end?")
    fast = Motus("motus-fast", tmp_path / "cache", detail="fast").index(q)
    full = Motus("motus", tmp_path / "cache").index(q)
    said = moments_score.signals(q, fast, full, spoken(), 4)
    assert all(x.shape == (4,) and np.isfinite(x).all() for x in said.values())
    assert said["keyframes"].tolist() == [1, 1, 1, 1]  # one every 2 s
    assert said["speech matches question"].tolist() == [0, 0, 1, 1]  # the 5 s of talk around it
    assert said["place named in question"].argmax() == 3
    assert said["novelty (packets)"].argmin() == 0  # the first 3 s are still
    assert len(said) == 12
