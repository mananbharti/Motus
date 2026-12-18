"""Command line: ``motus probe FILE`` and ``motus tier0 FILE``.

More subcommands (index, overview, frames, analyze) land with the allocator and the index.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from motus import __version__
from motus.branding import CLI_NAME, PROJECT_NAME
from motus.errors import MotusError


def _probe(args: argparse.Namespace) -> dict[str, object]:
    from motus.codecs import detect
    from motus.probe import probe

    info = probe(args.file).to_dict()
    if args.detect:
        info["capabilities"] = detect(args.file).to_dict()
    return info


def _tier0(args: argparse.Namespace) -> dict[str, object]:
    from motus.novelty import tier0_novelty
    from motus.packets import read_tier0

    r = read_tier0(args.file, audio=not args.no_audio, max_seconds=args.max_seconds)
    v = r.video
    nov = tier0_novelty(v, mode=args.mode)
    top = np.argsort(nov)[::-1][: args.top]
    return {
        "codec": v.codec,
        "frames": v.n,
        "duration_s": round(v.duration_s, 3),
        "fps": v.fps,
        "types": v.type_counts(),
        "keyframes": int(v.key.sum()),
        "hidden_frames": int(v.hidden.sum()),
        "mean_bytes": float(v.size.mean()) if v.n else 0,
        "audio_packets": r.audio.t.size if r.audio else 0,
        "elapsed_s": round(r.elapsed_s, 4),
        "x_realtime": round(r.x_realtime, 1),
        "novelty_mode": args.mode,
        "top_novelty_s": [round(float(v.t[i]), 3) for i in sorted(top)],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=CLI_NAME, description=f"{PROJECT_NAME} {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="container and stream facts")
    p.add_argument("file")
    p.add_argument(
        "--detect",
        action="store_true",
        help="decode a few frames to measure motion-vector and QP export",
    )
    p.set_defaults(fn=_probe)
    t = sub.add_parser("tier0", help="packet statistics and Tier 0 novelty")
    t.add_argument("file")
    t.add_argument("--mode", choices=["raw", "per_type", "per_type_detrended"], default="raw")
    t.add_argument("--top", type=int, default=10)
    t.add_argument("--max-seconds", type=float)
    t.add_argument("--no-audio", action="store_true")
    t.set_defaults(fn=_tier0)
    args = ap.parse_args(argv)
    try:
        out = args.fn(args)
    except MotusError as e:
        json.dump({"error": e.to_dict()}, sys.stdout, indent=1)
        print()
        return 2
    json.dump(out, sys.stdout, indent=1, default=str)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
