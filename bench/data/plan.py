"""Ordered fetch plan for a slow or metered link.

Each stage unblocks the next piece of work for the fewest bytes: short Video-MME dev videos for
codec work on real footage, a small model so the harness runs end to end, more dev data, then the
main model, then the test splits. ``run`` retries each stage with backoff until it completes, and
every file resumes where it stopped, so the plan survives dropped connections, sleep and restarts.
"""

from __future__ import annotations

import http.client
import json
import logging
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

from bench.data import datasets, models, remote, wheels
from bench.data.remote import IntegrityError

log = logging.getLogger("bench.data")


@dataclass(frozen=True)
class Stage:
    name: str
    kind: str  # "videos" | "subtitles" | "model" | "wheels"
    dataset: str = ""
    split: str = ""
    duration: str = ""  # Video-MME duration bucket; "" means every video in the split
    model: str = ""
    extra: str = ""  # "wheels": the project extra whose wheels to fetch


# On a slow link the small VLM comes first, so the harness runs end to end on the first dev
# videos while the rest download; then speech recognition (wheels for the asr extra, then the
# model), which videos without subtitles need.
PLAN: tuple[Stage, ...] = (
    Stage("qwen3vl-2b", "model", model="qwen3vl-2b"),
    Stage("asr-wheels", "wheels", extra="asr"),
    Stage("whisper-base", "model", model="whisper-base"),
    Stage("videomme-subtitles", "subtitles", "videomme"),
    Stage("videomme-dev-short", "videos", "videomme", "dev", "short"),
    Stage("videomme-dev-medium", "videos", "videomme", "dev", "medium"),
    Stage("egoschema-dev", "videos", "egoschema", "dev"),
    Stage("qwen3vl-8b", "model", model="qwen3vl-8b"),
    Stage("videomme-dev-long", "videos", "videomme", "dev", "long"),
    Stage("videomme-test-short", "videos", "videomme", "test", "short"),
    Stage("videomme-test-medium", "videos", "videomme", "test", "medium"),
    Stage("egoschema-test", "videos", "egoschema", "test"),
    Stage("videomme-test-long", "videos", "videomme", "test", "long"),
)
STAGES = {s.name: s for s in PLAN}

# Worth retrying: the link dropped, a server sent an error page or a truncated read, or some
# videos in a pass failed.
TRANSIENT = (
    OSError,
    http.client.HTTPException,
    json.JSONDecodeError,
    zipfile.BadZipFile,
    RuntimeError,
)


def _dataset(name: str) -> datasets.Dataset:
    return {"videomme": datasets.VIDEOMME, "egoschema": datasets.EGOSCHEMA}[name]


def stage_ids(stage: Stage, data_root: Path) -> list[str]:
    split_file = datasets.SPLITS_DIR / f"{stage.dataset}_v1.json"
    ids: list[str] = json.loads(split_file.read_text())[stage.split]
    if stage.duration:
        df = datasets.load_annotations(_dataset(stage.dataset), data_root)
        duration = dict(zip(df.videoID, df.duration, strict=False))
        ids = [i for i in ids if duration[i] == stage.duration]
    return ids


def run_stage(stage: Stage, data_root: Path, models_root: Path, workers: int = 2) -> None:
    if stage.kind == "videos":
        ds = _dataset(stage.dataset)
        datasets.fetch_videos(ds, data_root, stage_ids(stage, data_root), workers)
    elif stage.kind == "subtitles":
        datasets.fetch_videomme_subtitles(data_root)
    elif stage.kind == "model":
        models.fetch_models(models_root, [stage.model])
    elif stage.kind == "wheels":
        wheels.fetch_wheels(stage.extra, models_root / "wheels")
    else:
        raise ValueError(f"unknown stage kind {stage.kind!r}")


def run(
    stages: list[Stage],
    data_root: Path,
    models_root: Path,
    workers: int = 2,
    max_delay: float = 600.0,
) -> list[str]:
    """Run stages in order, retrying transient failures forever. Returns the stages skipped
    because fetched bytes failed an integrity check (those need a look before a re-run)."""
    skipped: list[str] = []
    for stage in stages:
        delay = 30.0
        while True:
            log.info("stage %s: start", stage.name)
            before = remote.TOTAL.n
            try:
                run_stage(stage, data_root, models_root, workers)
            except IntegrityError as e:
                log.error("stage %s: %s; skipping this stage", stage.name, e)
                skipped.append(stage.name)
                break
            except TRANSIENT as e:
                if remote.TOTAL.n > before:
                    delay = 30.0  # bytes were flowing: the link is up, so come back soon
                log.warning("stage %s: %s; retrying in %.0f s", stage.name, e, delay)
                time.sleep(delay)
                delay = min(max_delay, delay * 2)
                continue
            log.info("stage %s: complete", stage.name)
            break
    return skipped


def status(data_root: Path, models_root: Path) -> list[dict[str, object]]:
    """Bytes on disk per stage, counting partial files. Reads only local files and caches,
    except that listing a dataset's archives the first time needs the network."""
    rows: list[dict[str, object]] = []
    lock = json.loads(models.LOCK.read_text()) if models.LOCK.exists() else {}
    for st in PLAN:
        files_done, files, have, total = 0, 0, 0, 0
        if st.kind == "videos":
            ds = _dataset(st.dataset)
            index = datasets.zip_index(ds, data_root)
            videos = data_root / ds.name / "videos"
            for vid in stage_ids(st, data_root):
                m = index[vid]
                dest = videos / Path(m.name).name
                raw = dest.with_name(dest.name + ".zpart")
                files, total = files + 1, total + m.compress_size
                if dest.exists() and dest.stat().st_size == m.file_size:
                    files_done, have = files_done + 1, have + m.compress_size
                elif raw.exists():
                    have += raw.stat().st_size
        elif st.kind == "subtitles":
            archive = data_root / "videomme" / "subtitle.zip"
            files = 1
            if archive.exists():
                files_done, have, total = 1, archive.stat().st_size, archive.stat().st_size
        elif st.kind == "model" and st.model in lock:
            for e in lock[st.model]:
                dest = models_root / st.model / str(e["file"])
                part = dest.with_name(dest.name + ".part")
                files, total = files + 1, total + int(e["size"])
                if dest.exists():
                    files_done, have = files_done + 1, have + dest.stat().st_size
                elif part.exists():
                    have += part.stat().st_size
        elif st.kind == "wheels":  # wheels still missing from this interpreter
            for w in wheels.wheels_for_extra(st.extra):
                dest = models_root / "wheels" / w.filename
                part = dest.with_name(dest.name + ".part")
                files, total = files + 1, total + w.size
                if dest.exists():
                    files_done, have = files_done + 1, have + dest.stat().st_size
                elif part.exists():
                    have += part.stat().st_size
        rows.append(
            {
                "stage": st.name,
                "files": f"{files_done}/{files}",
                "done_gb": round(have / 1e9, 3),
                "total_gb": round(total / 1e9, 3) if total else None,
            }
        )
    return rows
