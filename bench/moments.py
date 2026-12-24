"""Which moments of a video are worth showing? One frame at a time, across the whole video.

    python -m bench.moments --split dev --durations short,medium --name dev-2b-moments

Each video is cut into equal slices. From every slice the model is shown one frame on its own,
picked in several ways, and the probability it then gives the right option is recorded, next to
the same without any frame. That answers two questions with no allocator in between:

- Which signals point at the slices that help? (``bench.moments_score`` correlates them.)
- Which frame of a given stretch should be shown: its middle, its calmest, its keyframe, or the
  novelty peak?

Development split only: this exists to design selectors, and the test split must not shape them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import signal
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from bench import prompt
from bench.methods import DEFAULT_SIDE, Motus
from bench.run import RESULTS, _git, _warm_up
from bench.tasks import TASKS, Question, load
from bench.vlm import BACKENDS, Client, Server
from motus.frames import extract
from motus.index import VideoIndex
from motus.shares import calmness

log = logging.getLogger("bench.moments")
KINDS = ("middle", "calm", "key", "peak")
SETTLE_S = 0.5


def candidates(ix: VideoIndex, slices: int) -> list[tuple[int, str, float]]:
    """``(slice, kind, time)`` for every slice and kind; a slice without a keyframe has none."""
    seen = ~ix.hidden
    t, novelty, key = ix.t[seen], np.nan_to_num(ix.novelty[seen]), ix.key[seen]
    calm = calmness(t, novelty, key, SETTLE_S)
    out: list[tuple[int, str, float]] = []
    edges = np.linspace(0.0, ix.duration_s, slices + 1)
    for k, (a, b) in enumerate(itertools.pairwise(edges)):
        inside = np.nonzero((t >= a) & (t < b))[0]
        if inside.size == 0:
            continue
        middle = inside[np.argmin(np.abs(t[inside] - (a + b) / 2))]
        out.append((k, "middle", float(t[middle])))
        out.append((k, "calm", float(t[inside[np.argmin(calm[inside])]])))
        out.append((k, "peak", float(t[inside[np.argmax(novelty[inside])]])))
        if (keys := inside[key[inside]]).size:
            out.append((k, "key", float(t[keys[np.argmin(np.abs(t[keys] - (a + b) / 2))]])))
    return out


def ask(client: Client, q: Question, frames: list[tuple[float, bytes]]) -> dict[str, Any]:
    reply = client.chat_shared(prompt.build(q, frames, None), max_tokens=4)
    probs = prompt.option_probs(reply.first, q.letters)
    pred = prompt.parse_answer(reply.text, q.options)
    return {
        "pred": pred,
        "correct": pred == q.answer,
        "p_gold": None if probs is None else round(probs[q.answer], 5),
        "p": None if probs is None else {k: round(v, 5) for k, v in probs.items()},
    }


def _videos(
    groups: list[list[Question]], picker: Motus, slices: int
) -> Iterator[tuple[list[Question], list[tuple[int, str, float]], dict[float, bytes]]]:
    """Each video's questions, candidates and encoded frames, one video ahead of the model."""

    def one(qs: list[Question]) -> tuple[list[tuple[int, str, float]], dict[float, bytes]]:
        found = candidates(picker.index(qs[0]), slices)
        times = sorted({t for _, _, t in found})
        got = extract(qs[0].path, [(t, DEFAULT_SIDE) for t in times])
        return found, {t: f.encode("JPEG", 90) for t, f in zip(times, got, strict=True)}

    with ThreadPoolExecutor(1) as ex:
        waiting = [ex.submit(one, g) for g in groups[:2]]
        for i, qs in enumerate(groups):
            found, shots = waiting.pop(0).result()
            if i + 2 < len(groups):
                waiting.append(ex.submit(one, groups[i + 2]))
            yield qs, found, shots


def run(
    client: Client, questions: list[Question], picker: Motus, slices: int, rows_path: Path
) -> int:
    """Ask everything not yet in ``rows_path``; the number of rows written."""
    done: set[tuple[Any, ...]] = set()
    if rows_path.is_file():
        done = {
            (r["qid"], r["slice"], r["kind"])
            for r in map(json.loads, rows_path.read_text().splitlines())
        }
    whole = {q.qid for q in questions if (q.qid, None, "finished") in done}
    groups = [list(g) for _, g in itertools.groupby(questions, key=lambda q: q.path)]
    groups = [g for g in groups if any(q.qid not in whole for q in g)]
    written = 0
    with rows_path.open("a") as f:

        def put(
            q: Question, k: int | None, kind: str, t: float | None, got: dict[str, Any]
        ) -> None:
            nonlocal written
            row = {"qid": q.qid, "video": q.video, "slice": k, "kind": kind, "t": t, **got}
            f.write(json.dumps(row) + "\n")
            written += 1

        for n, (qs, found, shots) in enumerate(_videos(groups, picker, slices), 1):
            for q in qs:
                if (q.qid, None, "blind") not in done:
                    put(q, None, "blind", None, ask(client, q, []))
            same: dict[tuple[float, str], dict[str, Any]] = {}  # kinds that chose one frame
            for k, kind, t in sorted(found, key=lambda c: c[2]):
                for q in qs:
                    if (q.qid, k, kind) in done:
                        continue
                    if (t, q.qid) not in same:
                        same[t, q.qid] = ask(client, q, [(t, shots[t])])
                    put(q, k, kind, round(t, 3), same[t, q.qid])
            for q in qs:
                if q.qid not in whole:
                    put(q, None, "finished", None, {})
            f.flush()
            log.info("%d/%d %s: %d rows so far", n, len(groups), qs[0].video, written)
    return written


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.moments")
    p.add_argument("--task", choices=TASKS, default="videomme")
    p.add_argument("--split", choices=["dev"], default="dev")
    p.add_argument("--durations", type=lambda s: s.split(","), help="e.g. short,medium")
    p.add_argument("--backend", choices=sorted(BACKENDS), default="qwen3vl-2b")
    p.add_argument("--slices", type=int, default=24)
    p.add_argument("--name", required=True, help="results folder name")
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--cache", type=Path, default=Path("bench/cache"))
    p.add_argument("--server-url", help="use a running server instead of starting one")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so the model server stops as well
    questions = load(a.task, a.split, a.data, a.durations).questions
    out = a.out / a.name
    out.mkdir(parents=True, exist_ok=True)
    args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    meta = {"args": args, "git": _git(), "questions": len(questions), "side": DEFAULT_SIDE}
    (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    picker = Motus("motus-fast", a.cache, detail="fast")
    if a.server_url:
        client = Client(a.server_url, key=os.environ.get("LLAMA_API_KEY"))
        run(client, questions, picker, a.slices, out / "rows.jsonl")
        return
    with Server(BACKENDS[a.backend], a.models, out / "server.log") as server:
        client = server.client()
        _warm_up(client, 1)
        run(client, questions, picker, a.slices, out / "rows.jsonl")


if __name__ == "__main__":
    main()
