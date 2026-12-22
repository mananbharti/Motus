"""Frames and speech under one token cap: the ``--subtitles budgeted`` condition.

In lmms-eval's "sampled" mode subtitles come on top of the frames, so a method that sends many
frames also gets more text, for free. Here both are paid for from the same cap. Every method
gets the cues shown at its frames, as in "sampled", with as many frames as then still fit.
``<method>+speech`` picks its frames the same way but spends part of the cap on the windows of
speech that match the question (``motus.excerpts``), so the two choices can be credited apart.
The others print the speech between the frames, in order of time: ``+woven`` the same windows;
``+matched`` only what matches, and spends what that leaves on frames; ``+context`` that with
what is said right before and after; ``+said`` as ``+context``, and then windows from all over
the video, as ``+woven``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from bench import prompt
from bench.methods import (
    CONTEXT,
    DEFAULT_SIDE,
    MATCHED,
    SAID,
    WOVEN,
    Method,
    Plan,
    Request,
)
from bench.tasks import Question
from motus.excerpts import Line, excerpts, weave
from motus.frames import fit
from motus.probe import probe
from motus.transcript import Transcript

Count = Callable[[str], int]
WOVEN_BY: dict[str, dict[str, Any]] = {  # kind -> how ``excerpts`` chooses the windows
    WOVEN: {},
    MATCHED: {"match": 1.0, "least": 0.5, "even": False},
    CONTEXT: {"match": 1.0, "least": 0.5, "beside": 1, "even": False},
    SAID: {"least": 0.5, "beside": 1},
}


def _smaller(q: Question, req: Request, cap: int) -> Request:
    """``req`` with less to spend on frames."""
    assert req.model is not None
    v = probe(q.path).video
    each = req.model.tokens(*fit(v.width, v.height, DEFAULT_SIDE))
    return replace(req, token_cap=cap, budget=max(1, min(req.budget, cap // each)))


def frame_tokens(q: Question, req: Request, plan: Plan) -> int:
    assert req.model is not None
    v = probe(q.path).video
    return sum(req.model.tokens(*fit(v.width, v.height, side)) for _, side in plan.frames)


def with_cues(
    method: Method, q: Question, req: Request, tr: Transcript | None, count: Count
) -> tuple[Plan, str]:
    """The method's frames with the cues shown at them, as many as fit the cap together."""
    assert req.token_cap is not None

    def attempt(cap: int) -> tuple[Plan, str, int]:
        plan = method.plan(q, _smaller(q, req, cap))
        text = prompt.subtitle_text(tr, [t for t, _ in plan.frames], "sampled") or ""
        return plan, text, frame_tokens(q, req, plan) + count(text)

    lo, hi = 0, req.token_cap  # what the frames may cost: hi is too much, unless it fits at once
    best = attempt(hi)
    if best[2] <= req.token_cap:
        return best[0], best[1]
    fits: tuple[Plan, str, int] | None = None
    for _ in range(8):  # down to 1/256 of the cap: less than a frame
        mid = (lo + hi) // 2
        got = attempt(mid)
        if got[2] <= req.token_cap:
            lo = mid
            if fits is None or got[2] > fits[2]:
                fits = got
        else:
            hi = mid
    chosen = fits or attempt(0)  # one frame and its cues, whatever they cost
    return chosen[0], chosen[1]


def _query(q: Question) -> str:
    return q.question + "\n" + "\n".join(q.options)


def with_woven(
    method: Method,
    q: Question,
    req: Request,
    tr: Transcript | None,
    count: Count,
    share: float,
    kind: str = SAID,
) -> tuple[Plan, list[Line]]:
    """As ``with_excerpts``, with the speech as lines to print between the frames. Frames cut it
    into more lines, each with its time, so what it costs is known only once they are chosen."""
    assert req.token_cap is not None
    chosen = []
    if tr is not None:
        limit = int(share * req.token_cap)
        chosen = excerpts(tr, _query(q), limit, count=count, **WOVEN_BY[kind])
    spend = sum(count(prompt.said(Line(0, e.t0, e.text))) for e in chosen)
    while True:
        plan = method.plan(q, _smaller(q, req, req.token_cap - spend))
        if tr is None or not chosen:
            return plan, []
        lines = weave(tr, chosen, [t for t, _ in plan.frames])
        cost = sum(count(prompt.said(line)) for line in lines)
        if frame_tokens(q, req, plan) + cost <= req.token_cap:
            return plan, lines
        if cost <= spend:  # not even one frame fits next to it
            chosen.remove(min(chosen, key=lambda e: e.score))
        spend = max(spend, cost)


def with_excerpts(
    method: Method,
    q: Question,
    req: Request,
    tr: Transcript | None,
    count: Count,
    share: float,
) -> tuple[Plan, str]:
    """At most ``share`` of the cap on speech chosen for the question, the rest on frames."""
    assert req.token_cap is not None
    lines: list[str] = []
    if tr is not None:
        budget = int(share * req.token_cap) - count(prompt.SUBTITLE_HEADER)
        lines = [e.line() for e in excerpts(tr, _query(q), budget, count=count)]
    text = prompt.SUBTITLE_HEADER + ("\n".join(lines) or "No subtitles available")
    plan = method.plan(q, _smaller(q, req, req.token_cap - count(text)))
    return plan, text
