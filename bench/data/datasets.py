"""Benchmark subsets: deterministic selection, dev/test splits and fetching.

Selection rules are fixed here, before any method is run, and the resulting splits are written
to ``bench/splits/`` and committed. Dataset revisions are pinned to Hugging Face commit hashes, and
every file to its SHA-256 (``cd data && sha256sum -c ../bench/splits/downloads_v1.sha256``).
"""

from __future__ import annotations

import json
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from bench.data.remote import IntegrityError, ZipMember, download, extract_member, list_zip

log = logging.getLogger("bench.data")

SPLITS_DIR = Path(__file__).resolve().parents[1] / "splits"
CHECKSUMS = SPLITS_DIR / "downloads_v1.sha256"


@cache
def checksums() -> dict[str, str]:
    """SHA-256 by the file's place under ``data/``."""
    return {name: h for h, name in (x.split("  ", 1) for x in CHECKSUMS.read_text().splitlines())}


def checksum(name: str) -> str:
    """A file that is not on the list is not downloaded."""
    if name not in checksums():
        raise KeyError(f"{name}: no checksum in {CHECKSUMS.name}")
    return checksums()[name]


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


def load_annotations(ds: Dataset, root: Path) -> Any:  # a pandas DataFrame
    import pandas as pd

    path = root / ds.name / "annotations.parquet"
    download(ds.url(ds.annotations), path, checksum(f"{ds.name}/annotations.parquet"))
    return pd.read_parquet(path)


def select_videomme(df: Any, per_duration: int = 100, seed: int = 0) -> list[str]:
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


MAX_INTEGRITY_FAILURES = 2  # then skip the video rather than re-download it forever


def _integrity_log(ds: Dataset, root: Path) -> Path:
    return root / ds.name / "integrity_failures.json"


def fetch_videos(ds: Dataset, root: Path, ids: list[str], workers: int = 2) -> None:
    """Fetch the given videos, smallest first. Raises ``RuntimeError`` if any failed this pass."""
    index = zip_index(ds, root)
    missing = [i for i in ids if i not in index]
    if missing:
        raise KeyError(f"{len(missing)} ids not found in {ds.name} archives, e.g. {missing[:3]}")
    bad_path = _integrity_log(ds, root)
    bad: dict[str, int] = json.loads(bad_path.read_text()) if bad_path.exists() else {}
    skipped = sorted(i for i in ids if bad.get(i, 0) >= MAX_INTEGRITY_FAILURES)
    if skipped:
        log.error(
            "%s: skipping %d videos that failed integrity twice: %s", ds.name, len(skipped), skipped
        )
    todo = sorted((i for i in ids if i not in skipped), key=lambda i: index[i].compress_size)
    total = sum(index[i].compress_size for i in todo)
    log.info("%s: %d videos, %.2f GB", ds.name, len(todo), total / 1e9)
    fetched, t0 = 0, time.monotonic()
    videos = root / ds.name / "videos"

    def one(vid: str) -> int:
        m = index[vid]
        name = Path(m.name).name
        sha256 = checksum(f"{ds.name}/videos/{name}")
        return extract_member(ds.url(m.archive), m, videos / name, sha256)

    failures: list[str] = []
    with ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(one, v): v for v in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            vid = futures[fut]
            try:
                fetched += fut.result()
            except IntegrityError as e:
                bad[vid] = bad.get(vid, 0) + 1
                bad_path.write_text(json.dumps(bad, indent=1) + "\n")
                failures.append(vid)
                log.error("%s: %s", vid, e)
                continue
            except Exception as e:  # network trouble: keep going, the next pass resumes
                failures.append(vid)
                log.error("%s: %s", vid, e)
                continue
            rate = fetched / max(1e-6, time.monotonic() - t0) / 1e3
            log.info(
                "%s %d/%d  fetched %.1f MB this pass  %.1f KB/s",
                ds.name,
                n,
                len(todo),
                fetched / 1e6,
                rate,
            )
    if failures:
        raise RuntimeError(
            f"{len(failures)} of {len(todo)} {ds.name} videos failed: {failures[:5]}"
        )


def fetch_videomme_subtitles(root: Path) -> None:
    archive = root / "videomme" / "subtitle.zip"
    out = root / "videomme" / "subtitles"
    sha256 = checksum("videomme/subtitle.zip")
    if download(VIDEOMME.url(VIDEOMME_SUBTITLES), archive, sha256) or not out.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)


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
