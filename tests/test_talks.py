"""The talks task: is the answer on screen while its topic is spoken, and only then?"""

from __future__ import annotations

import itertools
import json
import random
import shutil
from pathlib import Path

import av
import numpy as np
import pytest

from bench import talks
from bench.screens import Spec, questions
from bench.talks import RATE, Voice, make, scene, script, specs, srt
from bench.tasks import load
from motus.transcript import Cue, parse_subtitles

needs_voice = pytest.mark.skipif(shutil.which("espeak-ng") is None, reason="needs espeak-ng")


@pytest.mark.parametrize("spec", specs("dev"), ids=lambda s: s.name)
def test_every_page_is_named_while_it_is_up_and_questions_have_one_answer(spec: Spec) -> None:
    talk = scene(spec)
    pages = talk.notices
    assert pages[0].t0 == 0 and pages[-1].t1 == pytest.approx(spec.minutes * 60)
    assert all(a.t1 == b.t0 for a, b in itertools.pairwise(pages))
    assert len({p.number for p in pages}) == len(pages) == len(set(talk.topics))
    asked = [p for p in pages if p.ask]
    assert sorted(p.t1 - p.t0 for p in asked) == pytest.approx(sorted(spec.lengths))
    for q, page in zip(questions(spec, talk, random.Random(0)), asked, strict=True):
        i = pages.index(page)
        assert q["question"].endswith(f"about the {talk.topics[i]}?") and i > 0
        assert int(q["options"]["ABCD".index(q["answer"])].split(". ")[1]) == page.number

    said = script(talk, lambda text: 0.06 * len(text))
    for i, page in enumerate(pages[:-1]):
        (at,) = [s.at for s in said if f" {talk.topics[i]}." in s.text]
        assert page.t0 - 0.7 <= at < page.t1
    ends = [s.at + 0.06 * len(s.text) for s in said]
    assert all(end < after.at for end, after in zip(ends, said[1:], strict=False))


def test_the_splits_share_no_seed_and_codecs_are_dealt_out() -> None:
    dev, test = specs("dev"), specs("test")
    assert (len(dev), len(test)) == (12, 24) and not {s.name for s in dev} & {s.name for s in test}
    assert len({(s.codec, s.minutes) for s in dev}) == 12


def test_srt_is_read_back() -> None:
    cues = [Cue(0.0, 1.25, "one"), Cue(59.9996, 3661.5, "two")]
    back = parse_subtitles(srt(cues))
    assert [(c.t0, c.t1, c.text) for c in back] == [(0.0, 1.25, "one"), (60.0, 3661.5, "two")]


@needs_voice
@pytest.mark.parametrize("codec", ["h264-2s", "vp9"])
def test_a_talk_has_its_voice_where_the_script_says(tmp_path: Path, codec: str) -> None:
    for d in ("videos", "parts"):
        (tmp_path / "talks" / d).mkdir(parents=True)
    spec = Spec(f"unit-talk-{codec}", "talk", 0.8, codec, 10, (4.0, 6.0))
    entry = make(spec, tmp_path / "talks")
    path = tmp_path / "talks" / "videos" / spec.file
    with av.open(str(path)) as c:
        assert [s.type for s in c.streams] == ["video", "audio"]
        assert sum(1 for _ in c.decode(video=0)) == 480
    with av.open(str(path)) as c:
        resampler = av.AudioResampler("flt", "mono", RATE)
        parts = [g for f in c.decode(audio=0) for g in resampler.resample(f)]
        pcm = np.concatenate([p.to_ndarray().ravel() for p in parts])
    assert pcm.size / RATE == pytest.approx(48, abs=0.2)
    voice = Voice(entry["voice"], tmp_path)
    loud = [
        float(np.sqrt(np.mean(pcm[round(t * RATE) : round((t + voice.lasts(s)) * RATE)] ** 2)))
        for t, s in entry["said"]
    ]
    first = entry["said"][0][0]
    assert min(loud) > 0.02 and np.sqrt(np.mean(pcm[: round((first - 0.05) * RATE)] ** 2)) < 0.01

    (tmp_path / "talks" / "dev.json").write_text(json.dumps([entry]))
    (tmp_path / "talks" / "subtitles").mkdir()
    (tmp_path / "talks" / "subtitles" / f"{spec.name}.srt").write_text(srt([Cue(0, 1, "a")]))
    got = load("talks", "dev", tmp_path)
    assert len(got.questions) == 2 and got.questions[0].subtitles is not None
    assert got.questions[0].task == "talks" and talks.ASKED_S[0] == 4.0
