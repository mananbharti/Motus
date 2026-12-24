"""Choosing the part of a transcript worth its tokens."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from motus.excerpts import Excerpt, Line, _spread, estimate_tokens, excerpts, weave
from motus.transcript import Cue, Transcript, by_sentence

FILLER = ["walk", "along", "river", "bank", "under", "grey", "sky", "today"]


def talk(special: dict[int, str], n: int = 40) -> Transcript:
    """``n`` cues of 10 s, eight filler words each unless ``special`` says otherwise."""
    cues = [
        Cue(10.0 * i, 10.0 * i + 9.5, special.get(i, " ".join(FILLER[i % 8 :] + FILLER[: i % 8])))
        for i in range(n)
    ]
    return Transcript(tuple(cues), "file", "test")


def words(text: str) -> int:
    return len(text.split())


def test_spread_covers_the_range_from_the_first_pick_on() -> None:
    assert _spread(7) == [3, 1, 5, 0, 2, 4, 6]
    for n in (1, 2, 9, 40):
        assert sorted(_spread(n)) == list(range(n))
    first = sorted(_spread(40)[:4])
    assert first[0] <= 10 and first[-1] >= 25


def test_the_best_match_is_bought_first() -> None:
    tr = talk({23: "the volcano erupted at dawn that very morning"})
    got = excerpts(tr, "When did the volcano erupt?", 9, count=words, match=1.0)
    assert [e.t0 for e in got] == [230.0] and got[0].score > 0
    assert got[0].line().startswith("[230s] the volcano")
    # with room for more, the rest is spread over the video and everything is in time order
    got = excerpts(tr, "When did the volcano erupt?", 60, count=words)
    t = [e.t0 for e in got]
    assert 230.0 in t and t == sorted(t) and len(t) == 6
    assert min(t) < 100 and max(t) > 290


@pytest.mark.parametrize("budget", [5, 40, 100, 1000])
def test_never_over_budget_and_nothing_left_that_fits(budget: int) -> None:
    tr = talk({i: "volcano lava ash cloud smoke fire rock heat" for i in range(0, 40, 2)})
    got = excerpts(tr, "volcano", budget, count=words)
    spent = sum(words(e.line()) for e in got)
    assert spent <= budget and (len(got) == 40 or spent > budget - 9)
    if budget == 100:  # 11 windows of 9 words: at most 70 words on matches, the rest even
        assert sum(e.score > 0 for e in got) >= 7 and any(e.score == 0 for e in got)


def test_without_a_question_or_a_match_it_is_an_even_sample() -> None:
    tr = talk({})
    for query in (None, "volcano"):
        got = excerpts(tr, query, 27, count=words)
        assert [e.t0 for e in got] == [100.0, 200.0, 300.0] and all(e.score == 0 for e in got)


def test_windows_are_cut_shorter_for_a_small_budget() -> None:
    cues = [Cue(float(i), i + 1.0, f"line {i} of a long and fast speech") for i in range(60)]
    cues[42] = Cue(42.0, 43.0, "then the volcano erupted")
    tr = Transcript(tuple(cues), "file", "test")
    got = excerpts(tr, "volcano", 40, count=words)
    assert any("volcano" in e.text for e in got) and all(e.t1 - e.t0 <= 5 for e in got)
    assert max(e.t1 - e.t0 for e in excerpts(tr, "volcano", 4000, count=words)) > 8


def test_sound_tags_are_not_speech() -> None:
    tr = Transcript(
        (Cue(0, 5, "[Music]"), Cue(20, 25, "\u266a \u266a"), Cue(40, 45, "[Applause] thank you")),
        "file",
        "test",
    )
    assert [e.text for e in excerpts(tr, None, 100)] == ["[Applause] thank you"]
    assert excerpts(tr, None, 0) == [] and excerpts(Transcript((), "file", "test"), "x", 50) == []


def test_the_estimate_is_close_and_scripts_differ() -> None:
    line = "[35s] and then we walked along the river bank under a grey sky"
    assert 13 < estimate_tokens(line) < 20  # Qwen3-VL reads 17
    assert estimate_tokens("\uac00" * 13) == 10 and estimate_tokens("") == 0


def test_only_what_matches_and_what_is_said_around_it() -> None:
    rest = " ".join(FILLER[:5])
    tr = talk({23: f"volcano dawn lava {rest}", 30: f"volcano lava {rest}", 35: f"dawn {rest}"})
    ask = "Was there lava from the volcano at dawn?"

    def times(query: str, budget: int, **how: Any) -> list[float]:
        return [e.t0 for e in excerpts(tr, query, budget, count=words, **how)]

    only = {"match": 1.0, "least": 0.5, "even": False}
    assert times(ask, 1000, **only) == [230.0, 300.0]  # "dawn" is less than half as good
    assert times("volcano dawn", 10, **only) == [230.0]
    assert times("zebra", 1000, **only) == []
    around = {**only, "beside": 1}
    assert times(ask, 1000, **around) == [220.0, 230.0, 240.0, 290.0, 300.0, 310.0]
    assert times(ask, 28, **around) == [220.0, 230.0, 240.0]  # the best match first
    more = times(ask, 150, least=0.5, beside=1)  # and then all over the video
    assert set(times(ask, 1000, **around)) < set(more) and min(more) < 100 and max(more) > 340


def test_speech_is_woven_in_between_the_frames() -> None:
    words = ["one", "two", "three", "four", "five", "six"]
    tr = Transcript(tuple(Cue(2.0 * i, 2.0 * i + 1.9, w) for i, w in enumerate(words)), "file", "")
    whole = [Excerpt(0.0, 11.9, "", 1.0)]
    assert weave(tr, whole, []) == [Line(0, 0.0, "one two three four five six")]
    # a frame ends a line, and one taken just as something is said still comes before it
    cut = [Line(0, 0.0, "one two"), Line(1, 4.0, "three four"), Line(2, 8.0, "five six")]
    assert weave(tr, whole, [4.5, 7.5]) == cut
    # what was left out ends a line too
    some = [Excerpt(0.0, 3.9, "", 1.0), Excerpt(8.0, 11.9, "", 0.5)]
    assert weave(tr, some, [20.0]) == [Line(0, 0.0, "one two"), Line(0, 8.0, "five six")]
    assert weave(tr, [], [1.0]) == []


def test_a_cue_of_several_sentences_is_cut_between_them() -> None:
    long = Cue(10.0, 20.0, "That is all. Now the old library. Yes.")
    tr = Transcript((Cue(0.0, 2.0, "Hello."), long), "asr", "")
    got = weave(tr, [Excerpt(0.0, 20.0, "", 1.0)], [9.0, 13.5, 18.0])
    assert [(x.after, x.words) for x in got] == [
        (0, "Hello."),
        (1, "That is all."),
        (2, "Now the old library."),
        (3, "Yes."),
    ]
    assert [x.t for x in got] == pytest.approx([0.0, 10.0, 13.33, 18.89], abs=0.01)
    cut = tuple(by_sentence(tr))
    assert cut[0] == tr.cues[0] and cut[-1].t1 == 20.0
    assert tuple(by_sentence(replace(tr, cues=cut))) == cut
