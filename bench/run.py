"""Run frame selection methods against a VLM on a benchmark split, one JSONL row per answer.

    python -m bench.run --task videomme --split dev --backend qwen3vl-2b \\
        --methods uniform,keyframe,scene,mpdecimate,motus,motus-fast --budgets 8,16,32,64

Rows go to bench/results/<name>/rows.jsonl; a rerun skips rows already there, so a run survives
interruptions. ``--plan-only`` runs selection and frame extraction without a VLM (costs and token
estimates only, rows in plans.jsonl). Conditions:
  --subtitles none|sampled|full  subtitles in the prompt (lmms-eval's modes); selectors may read
                                 subtitles only when the prompt has them
                 budgeted        as sampled, but paid for from the same tokens as the frames, and
                                 ``<method>+speech`` spends some of them on speech that matches
                                 the question (``bench.speech``; needs --match tokens)
  --match frames|tokens          every method gets N frames, or at most N x (tokens of one
                                 DEFAULT_SIDE frame and its time caption) (needs a calibrated
                                 backend: ``bench.costs``)

Times are comparable across methods: each video is read into the page cache before any method
opens it, and the model answers warm-up requests before the first timed one. Preparation times
are left out when the cache was filled by several jobs at once (``bench.prep``), and all times
with ``--untimed``. That mode is for accuracy runs: frames are extracted ahead of the model, and
questions that show it the same frames do so from its prompt cache (``Client.chat_shared``).
Accuracy is compared within that mode only: timed runs evaluate prompts in other batches, which
can tip a near-tie the other way (1 of 21 answers when tried on Qwen3-VL-2B).
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import logging
import os
import platform
import signal
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Any

import av
from PIL import Image

from bench import costs, prep, prompt, speech
from bench.methods import (
    DEFAULT_SIDE,
    SPEECH,
    ClaudeRealVideo,
    Method,
    Plan,
    Request,
    WithSpeech,
    check_asr,
    innermost,
    methods,
)
from bench.tasks import TASKS, Question, load
from bench.vlm import BACKENDS, Client, Server, model_files
from motus import __version__
from motus.excerpts import Line, estimate_tokens
from motus.frames import extract, fit
from motus.probe import probe
from motus.tokens import GridCost
from motus.transcript import Transcript, read_subtitle_file

log = logging.getLogger("bench.run")
RESULTS = Path(__file__).resolve().parent / "results"
KEY = ("qid", "method", "budget", "match", "subtitles")
TIMES = ("prep_s", "select_s", "extract_s", "prompt_ms", "predicted_ms", "vlm_s")


def _git() -> dict[str, Any]:
    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], capture_output=True, text=True, check=False
        ).stdout.strip()

    code = ("src", "bench", "pyproject.toml", "uv.lock", ":!bench/results")
    dirty = bool(git("status", "--porcelain", "--", *code))  # of what a run depends on
    return {"commit": git("rev-parse", "HEAD"), "dirty": dirty}


def _gpu() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


def _cpu() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _ffmpeg_cli() -> str | None:
    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.partition("\n")[0]


def _done(path: Path) -> set[tuple[Any, ...]]:
    if not path.is_file():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            keys.add(tuple(row[k] for k in KEY))
    return keys


@contextmanager
def _backend(args: argparse.Namespace, out: Path, meta: dict[str, Any]) -> Iterator[Client | None]:
    if args.plan_only:
        yield None
    elif args.server_url:
        client = Client(args.server_url, key=os.environ.get("LLAMA_API_KEY"))
        if not client.healthy():
            raise SystemExit(f"no healthy server at {args.server_url}")
        yield client
    else:
        backend = BACKENDS[args.backend]
        if args.ctx:
            backend = replace(backend, ctx=args.ctx)
        with Server(backend, args.models, out / "server.log") as server:
            log.info("llama-server devices: %s", server.devices or "CPU only")
            meta["server_devices"] = server.devices
            (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
            yield server.client()


def _warm_up(client: Client, frames: int) -> list[float]:
    """Send untimed requests shaped like the run's until they stop getting faster; the seconds
    each took. A GPU build compiles and allocates the first time it sees a kind of request, and
    that cost belongs to no method."""
    parts: list[Any] = []
    for i, side in enumerate([DEFAULT_SIDE] * frames + [224, 896]):
        buf = io.BytesIO()
        Image.new("RGB", (side, side * 9 // 16), (i % 256, 128, 64)).save(buf, "JPEG")
        parts += [
            prompt.text_part(prompt.caption(float(i))),
            prompt.image_part(buf.getvalue()),
        ]
    parts.append(prompt.text_part("Describe the video in one word."))
    took: list[float] = []
    while len(took) < 6:
        took.append(round(client.chat(parts, max_tokens=2).wall_s, 3))
        if len(took) > 1 and took[-1] > 0.8 * took[-2]:
            break
    log.info("model warm-up: %s s", took)
    return took


def _read_through(path: Path) -> None:
    """Bring a file into the page cache, so no method pays for the disk on others' behalf."""
    with path.open("rb", buffering=0) as f:
        while f.read(1 << 22):
            pass


Shot = tuple[float, bytes, tuple[int, int]]  # time, JPEG, size


class Frames:
    """Frames extracted for the current video, shared by plans that ask for the same ones."""

    def __init__(self, quality: int = 90) -> None:
        self.quality = quality
        self.video: Path | None = None
        self.memo: dict[tuple[tuple[float, int], ...], tuple[list[Shot], float]] = {}
        self.single: dict[tuple[float, int], Shot] = {}

    def _shots(self, path: Path, asked: list[tuple[float, int]]) -> list[Shot]:
        return [(f.t, f.encode("JPEG", self.quality), f.size) for f in extract(path, asked)]

    def _turn_to(self, path: Path) -> None:
        if path != self.video:
            self.video, self.memo, self.single = path, {}, {}

    def fetch(self, path: Path, plans: Iterable[Plan], at_once: int = 256) -> None:
        """Extract what all ``plans`` for a video ask for in one pass over it, where one plan
        after another would decode much of it every time. The frames are the same, but nobody
        can say how long each plan's took: only for runs that log no times."""
        self._turn_to(path)
        asked = sorted({x for p in plans for x in p.frames} - set(self.single))
        for i in range(0, len(asked), at_once):  # at most so many uncompressed in memory
            part = asked[i : i + at_once]
            self.single |= zip(part, self._shots(path, part), strict=True)

    def get(self, path: Path, plan: Plan) -> tuple[list[Shot], float]:
        self._turn_to(path)
        if plan.frames not in self.memo:
            start = time.perf_counter()
            if all(x in self.single for x in plan.frames):
                shots = [self.single[x] for x in plan.frames]
            else:
                shots = self._shots(path, list(plan.frames))
            self.memo[plan.frames] = (shots, time.perf_counter() - start)
        return self.memo[plan.frames]


def _transcript(q: Question, cache: dict[Path, Transcript | None]) -> Transcript | None:
    if q.subtitles is None:
        return None
    if q.subtitles not in cache:
        cache.clear()
        cache[q.subtitles] = read_subtitle_file(q.subtitles, source="dataset")
    return cache[q.subtitles]


@dataclass
class Item:
    """One question for one method and budget, ready for the model."""

    question: Question
    row: dict[str, Any]
    content: list[Any] | None  # None when the method failed (the row says how)
    last_of_video: bool


@dataclass
class Choice:
    """The frames and the speech a method chose for one question."""

    question: Question
    row: dict[str, Any]
    plan: Plan | None = None  # None when the method failed (the row says how)
    subtitles: str | None = None
    lines: list[Line] = field(default_factory=list)

    def failed(self, e: Exception) -> None:
        """A method failing on a video is a result, not a crash."""
        log.error("%s failed on %s", self.row["method"], self.question.video, exc_info=e)
        self.row |= {"error": f"{type(e).__name__}: {e}", "correct": False}


def _choose(
    c: Choice, method: Method, req: Request, how: str, tr: Transcript | None, count: speech.Count
) -> Choice:
    try:
        if how != "budgeted":
            c.plan = method.plan(c.question, req)
        elif not isinstance(method, WithSpeech):
            c.plan, c.subtitles = speech.with_cues(method, c.question, req, tr, count)
        elif method.kind == SPEECH:
            c.plan, c.subtitles = speech.with_excerpts(
                method.inner, c.question, req, tr, count, method.share
            )
        else:
            c.plan, c.lines = speech.with_woven(
                method.inner, c.question, req, tr, count, method.share, method.kind
            )
            c.row["speech_chars"] = sum(len(x.words) for x in c.lines)
    except Exception as e:
        c.failed(e)
    return c


def _items(
    args: argparse.Namespace,
    qs: list[Question],
    chosen: list[Method],
    done: set[tuple[Any, ...]],
    model: GridCost | None,
    shared: bool,
    count: speech.Count = estimate_tokens,
) -> Iterator[Item]:
    """Select and extract the frames for everything still to be asked. A video's questions come
    one after another for each method and budget: most methods show them the same frames."""
    transcripts: dict[Path, Transcript | None] = {}
    frames = Frames()
    each = costs.per_frame(args.backend)
    for path, group in itertools.groupby(qs, key=lambda q: q.path):
        todo = [
            (m, q, key)
            for (m, b), q in itertools.product(itertools.product(chosen, args.budgets), list(group))
            if (key := (q.qid, m.name, b, args.match, args.subtitles)) not in done
        ]
        if not todo:
            continue
        _read_through(path)
        v = probe(path).video

        def choose(method: Method, q: Question, key: tuple[Any, ...], video: Any = v) -> Choice:
            budget, cap = key[2], None
            if args.match == "tokens" and each is not None:
                cap = budget * each.tokens(*fit(video.width, video.height, DEFAULT_SIDE))
            row = {
                **dict(zip(KEY, key, strict=True)),
                "task": q.task,
                "split": args.split,
                "video": q.video,
                "gold": q.answer,
                "meta": q.meta,
                "token_cap": cap,
            }
            tr = _transcript(q, transcripts) if args.subtitles != "none" else None
            req = Request(budget, args.subtitles != "none", cap, each)
            return _choose(Choice(q, row), method, req, args.subtitles, tr, count)

        choices: Iterable[Choice] = itertools.starmap(choose, todo)
        if args.untimed:
            choices = list(choices)
            with suppress(Exception):  # it comes up again, and is logged, for each plan below
                frames.fetch(path, [c.plan for c in choices if c.plan is not None])
        for i, c in enumerate(choices, 1):
            content = None
            if c.plan is not None:
                try:
                    shots, extract_s = frames.get(path, c.plan)
                except Exception as e:
                    c.failed(e)
                else:
                    tokens = sum(model.tokens(*size) for _, _, size in shots) if model else None
                    c.row |= {
                        "frames": [[round(t, 3), side] for t, side in c.plan.frames],
                        "sizes": [list(size) for _, _, size in shots],
                        "visual_tokens": tokens,
                        "prep_s": None if shared else round(c.plan.prep_s, 4),
                        "select_s": round(c.plan.select_s, 4),
                        "extract_s": round(extract_s, 4),
                        "notes": list(c.plan.notes),
                    }
                    if args.subtitles in ("sampled", "full"):
                        c.subtitles = prompt.subtitle_text(
                            _transcript(c.question, transcripts),
                            [t for t, _, _ in shots],
                            args.subtitles,
                        )
                    if c.subtitles is not None:
                        c.row["speech_chars"] = len(c.subtitles) - len(prompt.SUBTITLE_HEADER)
                    content = prompt.build(
                        c.question, [(t, jpeg) for t, jpeg, _ in shots], c.subtitles, c.lines
                    )
            yield Item(c.question, c.row, content, i == len(todo))


def _ahead(items: Iterator[Item], n: int) -> Iterator[Item]:
    """The same items, produced up to ``n`` ahead on another thread, so the model never waits
    for frames. Only for runs that log no times."""
    queue: Queue[Item | BaseException | None] = Queue(n)

    def produce() -> None:
        try:
            for item in items:
                queue.put(item)
            queue.put(None)
        except BaseException as e:  # re-raised where the items are consumed
            queue.put(e)

    Thread(target=produce, daemon=True, name="frames").start()
    while (got := queue.get()) is not None:
        if isinstance(got, BaseException):
            raise got
        yield got


def run(args: argparse.Namespace) -> Path:
    loaded = load(args.task, args.split, args.data, args.durations)
    qs = [q for q in loaded.questions if q.subtitles is not None or not args.subtitled]
    if args.videos:
        keep = sorted({q.video for q in qs})[: args.videos]
        qs = [q for q in qs if q.video in keep]
    if not qs:
        raise SystemExit(f"no {args.task}/{args.split} videos on disk yet")
    name = args.name or f"{args.task}-{args.split}-{args.backend}-{args.subtitles}-{args.match}"
    out = (args.out or RESULTS) / name
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / ("plans.jsonl" if args.plan_only else "rows.jsonl")
    done = _done(rows_path)
    asked = itertools.product((q.qid for q in qs), args.methods, args.budgets)
    if all((*a, args.match, args.subtitles) in done for a in asked):
        log.info("nothing left to do in %s", out)
        return out
    model: GridCost | None = costs.load(args.backend)
    if args.match == "tokens" and costs.per_frame(args.backend) is None:
        raise SystemExit(
            "--match tokens needs a calibrated token cost: "
            f"python -m bench.costs --backend {args.backend}"
        )
    if args.subtitles == "budgeted" and args.match != "tokens":
        raise SystemExit("--subtitles budgeted shares out a token cap: it needs --match tokens")
    spoken = [m for m in args.methods if m.endswith((SPEECH, *speech.WOVEN_BY))]
    if spoken and args.subtitles != "budgeted":
        raise SystemExit(f"{', '.join(spoken)} need --subtitles budgeted")
    registry = methods(args.cache)
    unknown = [m for m in args.methods if m not in registry]
    if unknown:
        raise SystemExit(f"unknown methods {unknown}; known: {sorted(registry)}")
    chosen: list[Method] = [registry[m]() for m in args.methods]
    check_asr(chosen, args.models)
    shared = prep.shared_cpu(args.cache)
    ffmpeg_cli = _ffmpeg_cli()
    if ffmpeg_cli is None and any(isinstance(innermost(m), ClaudeRealVideo) for m in chosen):
        raise SystemExit("claude-real-video needs the ffmpeg command on PATH")
    meta = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "questions": len(qs),
        "videos": len({q.video for q in qs}),
        "split_questions": loaded.total_questions,
        "missing_videos": loaded.missing_videos,
        "motus_version": __version__,
        "git": _git(),
        "python": sys.version.split()[0],
        "pyav": av.__version__,
        "ffmpeg": {k: ".".join(map(str, v)) for k, v in av.library_versions.items()},
        "ffmpeg_cli": ffmpeg_cli,
        "cpu": _cpu(),
        "gpu": _gpu(),
        "token_cost": asdict(model) if model else None,
        "times": "left out: run untimed" if args.untimed else "measured",
        "prep_times": "left out: prepared in parallel" if shared else "measured",
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if not args.plan_only and not args.server_url:
        meta["model_files"] = model_files(BACKENDS[args.backend], args.models)[2]
    if (out / "run.json").is_file():  # rows already logged keep the record of how they were made
        old = json.loads((out / "run.json").read_text())
        meta["earlier_runs"] = [*old.pop("earlier_runs", []), old]
    (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    log.info(
        "%d questions on %d videos (%d of the split's videos not on disk)",
        len(qs),
        meta["videos"],
        len(loaded.missing_videos),
    )

    score: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    with _backend(args, out, meta) as client, rows_path.open("a") as sink:
        count = client.count if client is not None else estimate_tokens
        items = _items(args, qs, chosen, done, model, shared, count)
        for item in _ahead(items, 64) if args.untimed else items:
            q, row, content = item.question, item.row, item.content
            if client is not None and content is not None:
                if "warm_up_s" not in meta:
                    meta["warm_up_s"] = _warm_up(client, max(args.budgets))
                ask = client.chat_shared if args.untimed else client.chat
                reply = ask(content, max_tokens=args.max_tokens)
                pred = prompt.parse_answer(reply.text, q.options)
                probs = prompt.option_probs(reply.first, q.letters)
                row |= {
                    "reply": reply.text,
                    "pred": pred,
                    "correct": pred == q.answer,
                    "p_gold": round(probs[q.answer], 5) if probs else None,
                    "p": {k: round(v, 5) for k, v in probs.items()} if probs else None,
                    "prompt_tokens": reply.prompt_tokens,
                    "completion_tokens": reply.completion_tokens,
                    "prompt_ms": reply.prompt_ms,
                    "predicted_ms": reply.predicted_ms,
                    "vlm_s": round(reply.wall_s, 4),
                }
                s = score[f"{row['method']}@{row['budget']}"]
                s[0] += int(row["correct"])
                s[1] += 1
            if args.untimed:
                row |= {k: None for k in TIMES if k in row}
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            if item.last_of_video and client is not None:
                line = "  ".join(f"{k} {a}/{n}" for k, (a, n) in sorted(score.items()))
                log.info("%s  %s", q.video, line)
    meta["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.run", description=__doc__.split("\n\n")[0])
    p.add_argument("--task", choices=TASKS, default="videomme")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--backend", choices=sorted(BACKENDS), default="qwen3vl-2b")
    p.add_argument("--methods", type=lambda s: s.split(","), default=["uniform", "motus"])
    p.add_argument("--budgets", type=lambda s: [int(x) for x in s.split(",")], default=[8, 16])
    p.add_argument("--subtitles", choices=["none", "sampled", "full", "budgeted"], default="none")
    p.add_argument(
        "--subtitled", action="store_true", help="only questions whose video comes with subtitles"
    )
    p.add_argument("--match", choices=["frames", "tokens"], default="frames")
    p.add_argument(
        "--durations", type=lambda s: s.split(","), help="Video-MME classes, e.g. short,medium"
    )
    p.add_argument("--videos", type=int, help="only the first N videos (by id) on disk")
    p.add_argument("--plan-only", action="store_true", help="selection and extraction only, no VLM")
    p.add_argument("--ctx", type=int, help="reserve room for fewer tokens than usual on the GPU")
    p.add_argument(
        "--server-url", help="use a running OpenAI-compatible server instead of starting one"
    )
    p.add_argument(
        "--untimed", action="store_true", help="accuracy only: as fast as possible, log no times"
    )
    p.add_argument("--max-tokens", type=int, default=16, help="reply length cap")
    p.add_argument("--name", help="results folder name (default from the condition)")
    p.add_argument("--out", type=Path, help="results root (default bench/results)")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--cache", type=Path, default=Path("bench/cache"))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so the model server stops as well
    print(run(args))


if __name__ == "__main__":
    main()
