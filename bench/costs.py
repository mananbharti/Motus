"""Measure a backend's visual-token cost per image and fit ``motus.tokens.GridCost`` to it.

    python -m bench.costs --backend qwen3vl-2b [--server-url URL]

Sends one image at each of SIZES (plus the same prompt without it) and records the server's
prompt-token difference. The grid model is fitted by search; the fit, its worst error and the raw
measurements go to bench/token_costs.json, with the mean cost of the time caption that goes in
front of every frame. Runs use the fitted model for visual-token estimates, and with the caption
added for ``--match tokens``: many small frames bring many captions, and those are paid for too.
Nothing in the harness assumes a model's constants.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import logging
import math
import os
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from bench import prompt
from bench.vlm import BACKENDS, Client, Server
from motus.tokens import GridCost

FILE = Path(__file__).resolve().parent / "token_costs.json"
SIZES = [
    (32, 32), (64, 36), (126, 224), (224, 126), (224, 224), (320, 180), (448, 252),
    (448, 448), (640, 360), (896, 504), (1280, 720), (1920, 1080), (2560, 1440), (4000, 4000),
]  # fmt: skip


def load(backend: str) -> GridCost | None:
    if not FILE.is_file():
        return None
    entry = json.loads(FILE.read_text()).get(backend)
    return GridCost(**entry["cost"]) if entry else None


def per_frame(backend: str) -> GridCost | None:
    """What one frame adds to the prompt: its image and its caption. None if not measured."""
    grid = load(backend)
    caption = json.loads(FILE.read_text())[backend].get("caption_tokens") if grid else None
    return replace(grid, extra=grid.extra + math.ceil(caption)) if grid and caption else None


def _jpeg(w: int, h: int) -> bytes:
    rng = np.random.default_rng(w * 7919 + h)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


def measure(client: Client) -> list[tuple[int, int, int]]:
    text = prompt.text_part("Describe the image in one word.")
    base = client.chat([prompt.text_part(prompt.caption(0.0)), text], max_tokens=1).prompt_tokens
    out = []
    for w, h in SIZES:
        parts = [prompt.text_part(prompt.caption(0.0)), prompt.image_part(_jpeg(w, h)), text]
        out.append((w, h, client.chat(parts, max_tokens=1).prompt_tokens - base))
    return out


def measure_caption(client: Client) -> float:
    """Mean tokens of a frame's caption, over times from the first second to the first hour."""
    times = [round(3600 ** (i / 49), 1) for i in range(50)]
    text = prompt.text_part("Describe the video in one word.")
    base = client.chat([text], max_tokens=1).prompt_tokens
    parts = [prompt.text_part(prompt.caption(t)) for t in times]
    return (client.chat([*parts, text], max_tokens=1).prompt_tokens - base) / len(times)


def fit_grid(name: str, measured: list[tuple[int, int, int]]) -> tuple[GridCost, int]:
    """The grid model closest to ``measured`` (worst-case token error), and that error.

    A server may cap images at any size, not just a round one, so every measured count is also
    tried as the cap: a square image over the cap costs exactly that.
    """
    best: tuple[int, int, GridCost] | None = None
    round_caps = {256, 512, 1024, 1280, 2048, 4096, 16384, 65536}
    for cell, extra in itertools.product((14, 16, 28, 32), range(0, 5)):
        caps = sorted(round_caps | {n - extra for _, _, n in measured if n - extra >= 256})
        for lo, hi in itertools.product((1, 2, 4, 8, 16, 32, 64, 128, 256), caps):
            g = GridCost(name, cell, lo, hi, extra)
            errs = [abs(g.tokens(w, h) - n) for w, h, n in measured]
            score = (max(errs), sum(errs))
            if best is None or score < best[:2]:
                best = (score[0], score[1], g)
    assert best is not None
    return best[2], best[0]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.costs")
    p.add_argument("--backend", choices=sorted(BACKENDS), default="qwen3vl-2b")
    p.add_argument("--server-url")
    p.add_argument("--models", type=Path, default=Path("models"))
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.server_url:
        client = Client(a.server_url, key=os.environ.get("LLAMA_API_KEY"))
        measured, caption = measure(client), measure_caption(client)
    else:
        log = Path("bench/results/costs") / f"{a.backend}-server.log"
        with Server(BACKENDS[a.backend], a.models, log) as server:
            client = server.client()
            measured, caption = measure(client), measure_caption(client)
    grid, err = fit_grid(a.backend, measured)
    table = json.loads(FILE.read_text()) if FILE.is_file() else {}
    table[a.backend] = {
        "cost": asdict(grid),
        "max_abs_error": err,
        "caption_tokens": caption,
        "measured": [list(m) for m in measured],
        "measured_on": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    FILE.write_text(json.dumps(table, indent=1) + "\n")
    for w, h, n in measured:
        print(f"{w}x{h}: {n} tokens (model {grid.tokens(w, h)})")
    print(f"fit: {grid}  worst error {err} tokens; caption {caption:.2f} tokens")


if __name__ == "__main__":
    main()
