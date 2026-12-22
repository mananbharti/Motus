"""Excerpts: the part of a transcript worth its tokens for one question.

Speech and frames compete for the same context window, and a line of speech is cheap: ten
seconds of talk is about 35 tokens, less than one small frame. The transcript is cut into
windows of a few cues. Windows are taken best match first (BM25 against the question) until
``match`` of the budget is spent; the rest buys windows spread evenly over the video, since many
questions ("what is the video about?") match no words in particular. A window costs its line as
printed, time stamp included.

Not in the master doc, whose one-shot tool returns the three best windows whatever they cost.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from motus.transcript import Transcript, Window, bm25, tokens, windows

_SOUND_TAG = re.compile(r"\[[^\]]*\]|[\u266a\u266b]")  # "[music]", notes: not speech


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


def _spread(n: int) -> list[int]:
    """0..n-1 so that every prefix covers the range evenly: the middle first, then the middles
    of the widest gaps left."""
    order: list[int] = []
    gaps = [(0, n)]
    while gaps:
        gaps.sort(key=lambda g: (g[0] - g[1], g[0]))  # widest first, earlier on ties
        a, b = gaps.pop(0)
        mid = (a + b) // 2
        order.append(mid)
        gaps += [g for g in ((a, mid), (mid + 1, b)) if g[1] > g[0]]
    return order


def excerpts(
    tr: Transcript,
    query: str | None,
    budget: int,
    *,
    match: float = 0.7,
    count: Callable[[str], int] = estimate_tokens,
    size_s: float = 10.0,
) -> list[Excerpt]:
    """The windows to show, in time order, costing at most ``budget`` tokens by ``count``.

    ``match`` is the most that goes to windows matching ``query``; what they leave over goes to
    even coverage, and what coverage leaves over to further matches. Windows of ``size_s`` are
    cut shorter when one of them could use up more than a quarter of the budget.
    """
    ws = _cut(tr, size_s)
    if not ws or budget <= 0:
        return []
    while max(estimate_tokens(w.text) for w in ws) > budget / 4:
        size_s /= 2
        finer = _cut(tr, size_s)
        if len(finer) == len(ws) and size_s < 1:  # single cues already
            break
        ws = finer
    scores = bm25([w.words for w in ws], tokens(query)) if query else np.zeros(len(ws))

    def shown(i: int) -> Excerpt:
        w: Window = ws[i]
        return Excerpt(w.t0, w.t1, " ".join(w.text.split()), round(float(scores[i]), 4))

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
    buy(best, match * budget)
    buy(_spread(len(ws)), budget)
    buy(best, budget)
    return [shown(i) for i in sorted(taken)]


def weave(
    tr: Transcript, chosen: Sequence[Excerpt], times: Sequence[float]
) -> list[tuple[float, str]]:
    """The cues of the ``chosen`` excerpts as lines to print among frames shown at ``times``, as
    ``(start, words)`` in order of time. What is said without a pause in the choice and without
    a frame in between makes one line; a line that starts at a frame goes before it. So speech
    stands next to the pictures it goes with, and a reader need not match time stamps."""
    frames = sorted(times)
    lines: list[tuple[float, str]] = []
    before: tuple[int, int] | None = None  # the last cue taken, and the frames ahead of it
    for i, c in enumerate(tr.cues):
        if not c.text.strip() or not any(e.t0 <= c.t0 and c.t1 <= e.t1 for e in chosen):
            continue
        here = bisect_left(frames, c.t0)
        words = " ".join(c.text.split())
        if before == (i - 1, here):
            lines[-1] = (lines[-1][0], f"{lines[-1][1]} {words}")
        else:
            lines.append((c.t0, words))
        before = (i, here)
    return lines
