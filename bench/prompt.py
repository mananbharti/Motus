"""One prompt for every method, following lmms-eval's Qwen3-VL format for Video-MME.

Frames go first, each after a ``<t seconds>`` caption (Qwen3-VL's own timestamp style), then the
subtitles when the condition has them, then the question. With subtitles, lmms-eval's "sampled"
mode is used: the cues on screen at the frames sent, after the line "This video's subtitles are
listed below: ". So the text a method gets depends on the frames it picked, as in lmms-eval. In
the "budgeted" mode the same text is paid for from the token cap (``bench.speech``), and speech
may also stand between the frames.
"""

from __future__ import annotations

import base64
import math
import re
from collections.abc import Sequence
from typing import Any, Literal

from bench.tasks import LETTERS, Question
from motus.excerpts import Line
from motus.transcript import Transcript

SUBTITLE_HEADER = "This video's subtitles are listed below: \n"  # lmms-eval wording, space kept
INSTRUCTION = "Answer with the option letter only."
Subtitles = Literal["none", "sampled", "full", "budgeted"]


def question_text(q: Question) -> str:
    return f"Question: {q.question}\nOptions:\n" + "\n".join(q.options) + "\n" + INSTRUCTION


def subtitle_text(tr: Transcript | None, times: list[float], mode: Subtitles) -> str | None:
    """The subtitle block for ``mode``; None when the condition has no subtitles."""
    if mode == "none":
        return None
    if tr is None:
        return SUBTITLE_HEADER + "No subtitles available"
    if mode == "full":
        cues = list(tr.cues)
    else:
        cues = [c for c in tr.cues if any(c.t0 <= t < c.t1 for t in times)]
    return SUBTITLE_HEADER + "\n".join(c.text for c in cues)


def text_part(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def image_part(jpeg: bytes) -> dict[str, Any]:
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def caption(t: float) -> str:
    return f"<{t:.1f} seconds>"


def said(line: Line) -> str:
    """A line of speech among the frames."""
    return f'{caption(line.t)} speech: "{line.words}"\n'


def build(
    q: Question,
    frames: list[tuple[float, bytes]],
    subtitles: str | None,
    lines: Sequence[Line] = (),
) -> list[Any]:
    """Message content: captioned frames with the ``lines`` of speech between them, then
    subtitles, then the question."""
    parts: list[Any] = []
    for i in range(len(frames) + 1):
        parts += [text_part(said(x)) for x in lines if x.after == i]
        if i < len(frames):
            parts += [text_part(caption(frames[i][0])), image_part(frames[i][1])]
    tail = question_text(q)
    if subtitles is not None:
        tail = subtitles + "\n" + tail
    parts.append(text_part(tail))
    return parts


def _norm(s: str) -> str:
    return " ".join(s.lower().split()).rstrip(".")


def _body(option: str) -> str:
    """An option's text without its "A. " label."""
    return re.sub(r"^[A-E][\.\)]\s*", "", option.strip())


def option_probs(first: dict[str, float], letters: str) -> dict[str, float] | None:
    """The model's belief in each option: the probabilities of the letters as the first token of
    its reply, scaled to sum to 1. A letter outside the reported tokens counts as the least
    likely of them; None when no letter was reported."""
    if not any(t.strip() in letters for t in first if t.strip()):
        return None
    floor = min(first.values())
    seen = {x: [p for t, p in first.items() if t.strip() == x] or [floor] for x in letters}
    p = {x: sum(math.exp(v) for v in ps) for x, ps in seen.items()}
    total = sum(p.values())
    return {x: v / total for x, v in p.items()}


def parse_answer(text: str, options: tuple[str, ...]) -> str | None:
    """The option letter a reply picks, or None when it is missing or ambiguous.

    Accepts a bare letter ("B", "(B)", "B."), a letter after "The answer is", a letter followed
    by its own option text (or by the first words of it: replies are cut short), the text of
    exactly one option, or prose naming exactly one letter.
    """
    letters = LETTERS[: len(options)]
    bodies = {letters[i]: _norm(_body(o)) for i, o in enumerate(options)}
    s = re.sub(
        r"^(?:the\s+)?(?:best\s+|correct\s+)?(?:answer|option)\s*(?:is|:)?\s*",
        "",
        text.strip(),
        flags=re.I,
    )
    whole = [k for k, v in bodies.items() if v and v == _norm(s)]
    if len(whole) == 1:
        return whole[0]
    named = set(re.findall(rf"(?<![A-Za-z])([{letters}])(?![A-Za-z])", s))
    m = re.match(rf"^[\(\[]?([{letters}])(?:[\)\]\.:,]|\s|$)", s)
    if m:
        letter = m.group(1)
        rest = _norm(s[m.end() :].strip(" )]:,"))
        cut = len(rest.split()) > 2 and bodies[letter].startswith(rest)
        return letter if rest == bodies[letter] or cut or named <= {letter} else None
    return named.pop() if len(named) == 1 else None
