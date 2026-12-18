"""Fetch benchmark data and models.

python -m bench.data splits              # select subsets, write bench/splits/*.json
python -m bench.data videos --root data  # fetch the selected videos (+ Video-MME subtitles)
python -m bench.data models --root models
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from bench.data import datasets, models


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m bench.data")
    p.add_argument("what", choices=["splits", "videos", "models"])
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--dataset", choices=["videomme", "egoschema", "all"], default="all")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if a.what == "models":
        models.fetch_models(a.root)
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
