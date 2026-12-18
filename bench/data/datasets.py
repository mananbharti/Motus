"""Benchmark subsets: deterministic selection, dev/test splits and fetching.

Selection rules are fixed here, before any method is run, and the resulting splits are written
to ``bench/splits/`` and committed. Dataset revisions are pinned to Hugging Face commit hashes.
"""

from __future__ import annotations

import json
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.data.remote import ZipMember, download, extract_member, list_zip

log = logging.getLogger("bench.data")

SPLITS_DIR = Path(__file__).resolve().parents[1] / "splits"


@dataclass(frozen=True)
class Dataset:
    name: str
    repo: str
    revision: str  # pinned Hugging Face dataset commit
    annotations: str  # parquet path inside the repo
    video_zips: tuple[str, ...]

    def url(self, path: str) -> str:
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{path}"


VIDEOMME = Dataset(
    name="videomme",
    repo="lmms-lab/Video-MME",
    revision="ead1408f75b618502df9a1d8e0950166bf0a2a0b",
    annotations="videomme/test-00000-of-00001.parquet",
    video_zips=tuple(f"videos_chunked_{k:02d}.zip" for k in range(1, 21)),
)
VIDEOMME_SUBTITLES = "subtitle.zip"

EGOSCHEMA = Dataset(
    name="egoschema",
    repo="lmms-lab/egoschema",
    revision="58350524ea7eb29c47000121f4f4b65eb6b4acb9",
    annotations="Subset/test-00000-of-00001.parquet",
    video_zips=tuple(f"videos_chunked_{k:02d}.zip" for k in range(1, 6)),
)


def load_annotations(ds: Dataset, root: Path):  # -> pandas.DataFrame
    import pandas as pd

    path = root / ds.name / "annotations.parquet"
    download(ds.url(ds.annotations), path)
    return pd.read_parquet(path)


def select_videomme(df, per_duration: int = 100, seed: int = 0) -> list[str]:
    """Stratified by duration, then proportionally by domain within each duration bucket."""
    vids = df.drop_duplicates("videoID")[["videoID", "duration", "domain"]]
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for duration in ("short", "medium", "long"):
        bucket = vids[vids.duration == duration]
        for domain in sorted(bucket.domain.unique()):
            ids = sorted(bucket[bucket.domain == domain].videoID)
            k = round(per_duration * len(ids) / len(bucket))
            picks = rng.permutation(len(ids))[:k]
            chosen += [ids[i] for i in sorted(picks)]
    return chosen


def split(
    ids: list[str], strata: dict[str, str], dev_frac: float = 0.2, seed: int = 1
) -> dict[str, list[str]]:
    """Dev/test split by video, stratified, so no video's questions leak across splits."""
    rng = np.random.default_rng(seed)
    dev: list[str] = []
    for stratum in sorted(set(strata.values())):
        members = sorted(i for i in ids if strata[i] == stratum)
        k = round(dev_frac * len(members))
        dev += [members[i] for i in sorted(rng.permutation(len(members))[:k])]
    dev_set = set(dev)
    return {"dev": sorted(dev_set), "test": sorted(i for i in ids if i not in dev_set)}


def write_split(name: str, payload: dict[str, object]) -> Path:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    path = SPLITS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1) + "\n")
    return path


def zip_index(ds: Dataset, root: Path) -> dict[str, ZipMember]:
    """Map video id -> zip member, cached on disk after the first read."""
    cache = root / ds.name / "zip_index.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
        return {k: ZipMember(**v) for k, v in raw.items()}
    members: dict[str, ZipMember] = {}
    with ThreadPoolExecutor(8) as ex:
        for listing in ex.map(lambda z: list_zip(ds.url(z)), ds.video_zips):
            for m in listing:
                members[Path(m.name).stem] = m
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({k: m.to_json() for k, m in members.items()}))
    return members


def fetch_videos(ds: Dataset, root: Path, ids: list[str], workers: int = 6) -> None:
    index = zip_index(ds, root)
    missing = [i for i in ids if i not in index]
    if missing:
        raise KeyError(f"{len(missing)} ids not found in {ds.name} archives, e.g. {missing[:3]}")
    todo = sorted(ids, key=lambda i: index[i].file_size)  # small files first: early coverage
    total = sum(index[i].file_size for i in todo)
    log.info("%s: %d videos, %.1f GB", ds.name, len(todo), total / 1e9)
    done_bytes, t0 = 0, time.monotonic()
    videos = root / ds.name / "videos"

    def one(vid: str) -> tuple[str, int]:
        m = index[vid]
        fetched = extract_member(ds.url(m.archive), m, videos / Path(m.name).name)
        return vid, fetched

    failures: list[str] = []
    with ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(one, v): v for v in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            vid = futures[fut]
            try:
                fut.result()
            except Exception as e:  # keep going; report at the end
                failures.append(vid)
                log.error("%s: %s", vid, e)
                continue
            done_bytes += index[vid].file_size
            rate = done_bytes / max(1e-6, time.monotonic() - t0) / 1e6
            log.info(
                "%s %d/%d  %.1f/%.1f GB  %.1f MB/s",
                ds.name,
                n,
                len(todo),
                done_bytes / 1e9,
                total / 1e9,
                rate,
            )
    if failures:
        raise RuntimeError(f"{len(failures)} videos failed: {failures[:5]}")


def fetch_videomme_subtitles(root: Path) -> None:
    archive = root / "videomme" / "subtitle.zip"
    download(VIDEOMME.url(VIDEOMME_SUBTITLES), archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(root / "videomme" / "subtitles")


def prepare_videomme(root: Path) -> dict[str, list[str]]:
    df = load_annotations(VIDEOMME, root)
    ids = select_videomme(df)
    duration = dict(zip(df.videoID, df.duration, strict=False))
    sp = split(ids, {i: duration[i] for i in ids})
    q = df[df.videoID.isin(ids)]
    write_split(
        "videomme_v1",
        {
            "dataset": VIDEOMME.repo,
            "revision": VIDEOMME.revision,
            "selection": "per duration bucket: 100 videos allocated to domains in proportion, "
            "uniform without replacement within (duration, domain), numpy seed 0",
            "split": "20% of selected videos per duration bucket to dev, numpy seed 1",
            "counts": {
                k: {"videos": len(v), "questions": int(q.videoID.isin(v).sum())}
                for k, v in sp.items()
            },
            **sp,
        },
    )
    return sp


def prepare_egoschema(root: Path) -> dict[str, list[str]]:
    df = load_annotations(EGOSCHEMA, root)
    ids = sorted(df.video_idx.unique())
    sp = split(ids, dict.fromkeys(ids, "all"))
    write_split(
        "egoschema_v1",
        {
            "dataset": EGOSCHEMA.repo,
            "revision": EGOSCHEMA.revision,
            "selection": "the 500-question public-answer Subset",
            "split": "20% of videos to dev, numpy seed 1",
            "counts": {
                k: {"videos": len(v), "questions": int(df.video_idx.isin(v).sum())}
                for k, v in sp.items()
            },
            **sp,
        },
    )
    return sp
