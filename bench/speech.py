"""Frames and speech under one token cap: the ``--subtitles budgeted`` condition.

In lmms-eval's "sampled" mode subtitles come on top of the frames, so a method that sends many
frames also gets more text, for free. Here both are paid for from the same cap. Every method
gets the cues shown at its frames, as in "sampled", with as many frames as then still fit.
``<method>+speech`` picks its frames the same way but spends part of the cap on the windows of
speech that match the question (``motus.excerpts``), so the two choices can be credited apart.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from bench import prompt
from bench.methods import DEFAULT_SIDE, Method, Plan, Request
from bench.tasks import Question
from motus.excerpts import excerpts
from motus.frames import fit
from motus.probe import probe
from motus.transcript import Transcript

Count = Callable[[str], int]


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
        query = q.question + "\n" + "\n".join(q.options)
        lines = [e.line() for e in excerpts(tr, query, budget, count=count)]
    text = prompt.SUBTITLE_HEADER + ("\n".join(lines) or "No subtitles available")
    plan = method.plan(q, _smaller(q, req, req.token_cap - count(text)))
    return plan, text
