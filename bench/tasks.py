"""Benchmark questions from the pinned annotations and the committed splits (bench/splits/).

Video-MME: options come as "A. ..." and the answer as a letter; subtitles are the dataset's own
SRT files (data/videomme/subtitles/**/<videoID>.srt). EgoSchema (the public-answer subset):
options come as "A. ...", the answer as a 0-based index; no subtitles. Screens: synthetic screen
recordings with brief events, made by ``bench.screens``, which also writes their questions.
Talks: synthetic recordings of someone talking through numbered pages (``bench.talks``). Sites:
real websites, filmed on a desktop of their own while a script uses them (``bench.sites``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from bench.data import datasets

LETTERS = "ABCDE"
MADE = ("screens", "talks", "sites")  # not downloaded: ``python -m bench.<task>`` makes them
TASKS = ("videomme", "egoschema", *MADE)
DURATIONS = ("short", "medium", "long")  # Video-MME's classes: under 2.5 min, 4-15, 30-60


@dataclass(frozen=True)
class Question:
    task: str
    qid: str
    video: str  # the dataset's video id
    path: Path
    question: str
    options: tuple[str, ...]  # as shown to the model, each "A. ..."
    answer: str  # gold letter
    subtitles: Path | None = None
    meta: dict[str, str] = field(default_factory=dict, compare=False, hash=False)

    @property
    def letters(self) -> str:
        return LETTERS[: len(self.options)]


@dataclass(frozen=True)
class Loaded:
    questions: list[Question]
    missing_videos: list[str]  # in the split but not on disk (still downloading)
    total_questions: int


def _split_ids(task: str, split: str) -> list[str]:
    ids: list[str] = json.loads((datasets.SPLITS_DIR / f"{task}_v1.json").read_text())[split]
    return ids


def _videos(root: Path, task: str) -> dict[str, Path]:
    folder = root / task / "videos"
    found = sorted(folder.glob("*.mp4")) + sorted(folder.glob("*.mkv")) if folder.is_dir() else []
    return {p.stem: p for p in found}


def _made(root: Path, task: str, split: str) -> Loaded:
    listed = root / task / f"{split}.json"
    if not listed.is_file():
        raise SystemExit(f"{listed} is missing: python -m bench.{task} --split {split}")
    rows, missing, total = [], [], 0
    for v in json.loads(listed.read_text()):
        path = root / task / "videos" / v["file"]
        captions = root / task / "subtitles" / f"{v['video']}.srt"
        total += len(v["questions"])
        if not path.is_file():
            missing.append(v["video"])
            continue
        about = {k: str(v[k]) for k in ("kind", "minutes", "codec", "fps")}
        for q in v["questions"]:
            rows.append(
                Question(
                    task=task,
                    qid=q["qid"],
                    video=v["video"],
                    path=path,
                    question=q["question"],
                    options=tuple(q["options"]),
                    answer=q["answer"],
                    subtitles=captions if captions.is_file() else None,
                    meta=about | {k: f"{q[k]:g}" for k in ("seconds", "t0", "t1")},
                )
            )
    return Loaded(sorted(rows, key=lambda q: (q.video, q.qid)), sorted(missing), total)


def load(
    task: str, split: str, root: Path = Path("data"), durations: Sequence[str] | None = None
) -> Loaded:
    """Questions of ``task``/``split`` whose video is on disk, grouped by video; for Video-MME
    optionally only those in some of its duration classes."""
    import pandas as pd

    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    if durations is not None and (task != "videomme" or not set(durations) <= set(DURATIONS)):
        raise ValueError(f"durations {list(durations)}: only Video-MME has them, {DURATIONS}")
    if task in MADE:
        return _made(root, task, split)
    wanted = set(_split_ids(task, split))
    df = pd.read_parquet(root / task / "annotations.parquet")
    videos = _videos(root, task)
    rows: list[Question] = []
    if task == "videomme":
        subs = {p.stem: p for p in (root / task / "subtitles").rglob("*.srt")}
        df = df[df.videoID.isin(wanted)]
        if durations is not None:
            df = df[df.duration.isin(durations)]
        for r in df.itertuples(index=False):
            if r.videoID not in videos:
                continue
            rows.append(
                Question(
                    task=task,
                    qid=str(r.question_id),
                    video=str(r.videoID),
                    path=videos[r.videoID],
                    question=str(r.question),
                    options=tuple(str(o) for o in r.options),
                    answer=str(r.answer).strip().upper(),
                    subtitles=subs.get(r.videoID),
                    meta={
                        "duration": str(r.duration),
                        "domain": str(r.domain),
                        "task_type": str(r.task_type),
                    },
                )
            )
        present = set(df.videoID) & set(videos)
        missing = sorted(set(df.videoID) - present)
        total = len(df)
    else:
        df = df[df.video_idx.isin(wanted)]
        for r in df.itertuples(index=False):
            if r.video_idx not in videos:
                continue
            rows.append(
                Question(
                    task=task,
                    qid=str(r.question_idx),
                    video=str(r.video_idx),
                    path=videos[r.video_idx],
                    question=str(r.question),
                    options=tuple(str(o) for o in r.option),
                    answer=LETTERS[int(r.answer)],
                )
            )
        missing = sorted(set(df.video_idx) - set(videos))
        total = len(df)
    rows.sort(key=lambda q: (q.video, q.qid))
    return Loaded(rows, missing, total)
