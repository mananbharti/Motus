"""Excerpts: the part of a transcript worth its tokens for one question.

Speech and frames compete for the same context window, and a line of speech is cheap: ten
seconds of talk is about 35 tokens, less than one small frame. The transcript is cut into
windows of a few cues. Windows are taken best match first (BM25 against the question) until
``match`` of the budget is spent; the rest buys windows spread evenly over the video, since many
questions ("what is the video about?") match no words in particular. A window costs its line as
printed, time stamp included.
"""

from __future__ import annotations

import heapq
import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from motus.transcript import Transcript, Window, bm25, by_sentence, tokens, windows

LAG = 1.0  # a frame this soon after someone starts to speak shows what was there before, seconds
ASIDE = 20_000  # characters; real subtitles come to a fifth of it
_SOUND_TAG = re.compile(r"\[[^\[\]]*\]|[\u266a\u266b]")  # "[music]", notes: not speech


@dataclass(frozen=True)
class Excerpt:
    t0: float
    t1: float
    text: str
    score: float  # BM25 against the question; 0 when chosen for coverage alone

    def line(self) -> str:
        return f"[{self.t0:.0f}s] {self.text}"


def estimate_tokens(text: str) -> int:
    """A model-agnostic guess, on the high side. Qwen3-VL's tokenizer reads subtitles at 4.5
    characters a token in Latin script, 1.4 in Korean and 1.6 in Japanese (243 files)."""
    other = sum(ord(c) > 0x24F for c in text)
    return math.ceil((len(text) - other) / 4.2 + other / 1.3)


def _cut(tr: Transcript, size_s: float) -> list[Window]:
    return [w for w in windows(tr, size_s) if _SOUND_TAG.sub("", w.text).strip()]


def _fine(tr: Transcript, size_s: float, budget: int) -> list[Window]:
    """Windows of ``size_s``, cut shorter when one could use up more than a quarter of the
    budget."""
    ws = _cut(tr, size_s)
    while ws and max(estimate_tokens(w.text) for w in ws) > budget / 4:
        size_s /= 2
        finer = _cut(tr, size_s)
        if len(finer) == len(ws) and size_s < 1:  # single cues already
            break
        ws = finer
    return ws


def _excerpt(w: Window, score: float) -> Excerpt:
    return Excerpt(w.t0, w.t1, " ".join(w.text.split()), round(float(score), 4))


def _spread(n: int) -> list[int]:
    """0..n-1 so that every prefix covers the range evenly: the middle first, then the middles
    of the widest gaps left."""
    order: list[int] = []
    gaps = [(-n, 0)]  # length and start: the widest first, the earlier on ties
    while gaps:
        length, a = heapq.heappop(gaps)
        b = a - length
        mid = (a + b) // 2
        order.append(mid)
        for start, end in ((a, mid), (mid + 1, b)):
            if end > start:
                heapq.heappush(gaps, (start - end, start))
    return order


def excerpts(
    tr: Transcript,
    query: str | None,
    budget: int,
    *,
    match: float = 0.7,
    least: float = 0.0,
    beside: int = 0,
    even: bool = True,
    count: Callable[[str], int] = estimate_tokens,
    size_s: float = 10.0,
) -> list[Excerpt]:
    """The windows to show, in time order, costing at most ``budget`` tokens by ``count``.

    ``match`` is the most that goes to windows matching ``query``, best first: those at least
    ``least`` times as good as the best one, each with the ``beside`` windows before and after
    it, because the next sentence tells where a subject ends. What they leave over goes to
    ``even`` coverage, and what coverage leaves over to further matches.
    """
    ws = _fine(tr, size_s, budget) if budget > 0 else []
    if not ws:
        return []
    scores = bm25([w.words for w in ws], tokens(query)) if query else np.zeros(len(ws))

    def shown(i: int) -> Excerpt:
        return _excerpt(ws[i], scores[i])

    cost: dict[int, int] = {}
    taken: set[int] = set()
    spent = 0

    def buy(order: list[int], limit: float) -> None:
        """Take windows in ``order`` while they fit; the first that does not ends it, so a
        cheap but poor window never replaces a better one that was too long."""
        nonlocal spent
        for i in order:
            if i in taken:
                continue
            if i not in cost:
                cost[i] = count(shown(i).line() + "\n")
            if spent + cost[i] > limit:
                return
            taken.add(i)
            spent += cost[i]

    best = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
    good = [i for i in best if scores[i] >= least * scores[best[0]]]
    near = [0, *(x for d in range(1, beside + 1) for x in (-d, d))]
    buy([i + x for i in good for x in near if 0 <= i + x < len(ws)], match * budget)
    if even:
        buy(_spread(len(ws)), budget)
        buy(best, budget)
    return [shown(i) for i in sorted(taken)]


@dataclass(frozen=True)
class Line:
    """What is said between two frames."""

    after: int  # how many of the frames come before it
    t: float  # when it starts
    words: str


def weave(tr: Transcript, chosen: Sequence[Excerpt], times: Sequence[float]) -> list[Line]:
    """The cues of the ``chosen`` excerpts as lines to print among frames shown at ``times``.

    What is said without a pause in the choice and without a frame in between makes one line. A
    line stands before the first frame taken a moment (``LAG``) after it starts, so speech is
    next to the pictures it goes with and a reader need not match time stamps. Cues of several
    sentences are cut between them: what is on the screen often changes there.

    What others say at the same time comes along, up to four times as much and ``ASIDE``."""
    frames = sorted(times)
    spans: list[list[float]] = []
    for e in sorted(chosen, key=lambda e: e.t0):
        if spans and e.t0 <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], e.t1)
        else:
            spans.append([e.t0, e.t1])
    starts = [a for a, _ in spans]
    room = ASIDE + 4 * sum(len(e.text) + 1 for e in chosen)
    lines: list[tuple[int, float, list[str]]] = []
    last = -2  # the cue that ended the last line
    for i, c in enumerate(by_sentence(tr)):
        middle = (c.t0 + c.t1) / 2
        k = bisect_right(starts, middle) - 1
        if k < 0 or middle > spans[k][1] or not c.text.strip():
            continue
        words = " ".join(c.text.split())
        room -= len(words) + 1
        if room < 0:
            break
        after = bisect_left(frames, c.t0 + min(LAG, (c.t1 - c.t0) / 2))
        if last == i - 1 and lines[-1][0] == after:
            lines[-1][2].append(words)
        else:
            lines.append((after, c.t0, [words]))
        last = i
    return [Line(after, t, " ".join(words)) for after, t, words in lines]
