"""Do every method's one-off work per video ahead of a run, several videos at a time.

    python -m bench.prep --task videomme --split dev --methods scene,videoctx,motus --jobs 5

Scans and indexes land in the run's cache, so an accuracy run spends its time on the model. The
jobs compete for the CPU, which makes the seconds they take meaningless as a cost: the cache is
marked, and runs on a marked cache report no preparation times. Finished work is skipped, so an
interrupted call picks up where it stopped.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from bench.methods import check_asr, methods
from bench.tasks import Question, load

log = logging.getLogger("bench.prep")
MARK = "PREPARED_IN_PARALLEL"


def shared_cpu(cache: Path) -> bool:
    """Whether preparation times in ``cache`` were measured with jobs competing for the CPU."""
    return (cache / MARK).is_file()


def _one(name: str, cache: Path, q: Question) -> float:
    start = time.perf_counter()
    methods(cache)[name]().prepare(q)
    return time.perf_counter() - start


def prepare(names: list[str], questions: list[Question], cache: Path, jobs: int) -> list[str]:
    """Fill ``cache`` for these methods and videos; a line for each piece of work that failed."""
    videos = {q.path: q for q in questions}
    registry = methods(cache)
    work: dict[tuple[Path, Path], str] = {}  # variants that share a cache folder share the work
    for name in names:
        folder = registry[name]().cache
        if folder is not None:
            for path in videos:
                work.setdefault((folder, path), name)
    order = sorted(work, key=lambda k: -k[1].stat().st_size)  # long videos first: even finish
    cache.mkdir(parents=True, exist_ok=True)
    (cache / MARK).touch()
    failed = []
    start = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(jobs, mp_context=context) as pool:
        futures = {pool.submit(_one, work[k], cache, videos[k[1]]): k for k in order}
        for i, future in enumerate(as_completed(futures), 1):
            folder, path = futures[future]
            label = f"{folder.name} {path.stem}"
            try:
                took = f"{future.result():.1f} s"
            except Exception as e:  # reported at the end; the run records it per question too
                took = f"failed: {type(e).__name__}: {e}"
                failed.append(f"{label}: {type(e).__name__}: {e}")
            elapsed = time.perf_counter() - start
            log.info("%d/%d  %s  %s  (%.0f s so far)", i, len(order), label, took, elapsed)
    return failed


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.prep")
    p.add_argument("--task", choices=["videomme", "egoschema"], default="videomme")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--durations", type=lambda s: s.split(","), help="e.g. short,medium")
    p.add_argument("--methods", type=lambda s: s.split(","), help="default: every method")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--cache", type=Path, default=Path("bench/cache"))
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    registry = methods(a.cache)
    names = a.methods or list(registry)
    if unknown := [m for m in names if m not in registry]:
        raise SystemExit(f"unknown methods {unknown}; known: {sorted(registry)}")
    check_asr([registry[m]() for m in names], a.models)
    loaded = load(a.task, a.split, a.data, a.durations)
    if loaded.missing_videos:
        log.info("%d videos of the split are not on disk yet", len(loaded.missing_videos))
    if failed := prepare(names, loaded.questions, a.cache, a.jobs):
        raise SystemExit("failed:\n" + "\n".join(failed))


if __name__ == "__main__":
    main()
