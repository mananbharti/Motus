"""Fetch benchmark data and models.

python -m bench.data splits              # select subsets, write bench/splits/*.json
python -m bench.data fetch               # run the staged plan (bench/data/plan.py) until done
python -m bench.data fetch --only qwen3vl-2b videomme-dev-short
python -m bench.data status              # bytes on disk per stage
python -m bench.data videos --root data  # every selected video, dev split first
python -m bench.data models --models models

The plan's asr-wheels stage leaves the asr extra's wheels in <models>/wheels; install them
without the network: uv pip install --offline --no-index --find-links models/wheels faster-whisper
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from bench.data import datasets, models, plan


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m bench.data")
    p.add_argument("what", choices=["splits", "fetch", "status", "videos", "models"])
    p.add_argument("--root", type=Path, default=Path("data"), help="dataset directory")
    p.add_argument("--models", type=Path, default=Path("models"), help="model directory")
    p.add_argument("--dataset", choices=["videomme", "egoschema", "all"], default="all")
    p.add_argument("--only", nargs="+", choices=list(plan.STAGES), help="fetch: these stages")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if a.what == "fetch":
        stages = [plan.STAGES[n] for n in a.only] if a.only else list(plan.PLAN)
        skipped = plan.run(stages, a.root, a.models, a.workers)
        if skipped:
            raise SystemExit(f"stages skipped after integrity failures: {skipped}")
        return
    if a.what == "status":
        for row in plan.status(a.root, a.models):
            print(json.dumps(row))
        return
    if a.what == "models":
        models.fetch_models(a.models)
        return
    wanted = ["videomme", "egoschema"] if a.dataset == "all" else [a.dataset]
    for name in wanted:
        prep = datasets.prepare_videomme if name == "videomme" else datasets.prepare_egoschema
        split_file = datasets.SPLITS_DIR / f"{name}_v1.json"
        if a.what == "splits" or not split_file.exists():
            prep(a.root)
        if a.what == "videos":
            sp = json.loads(split_file.read_text())
            ds = datasets.VIDEOMME if name == "videomme" else datasets.EGOSCHEMA
            if name == "videomme":
                datasets.fetch_videomme_subtitles(a.root)
            # dev first: tuning can start before the test split finishes downloading
            datasets.fetch_videos(ds, a.root, sp["dev"], a.workers)
            datasets.fetch_videos(ds, a.root, sp["test"], a.workers)


if __name__ == "__main__":
    main()
