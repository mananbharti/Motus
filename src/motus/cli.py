"""Command line: ``motus probe``, ``tier0``, ``tier1``, ``frames``, ``index`` and ``overview``."""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from motus import __version__
from motus.branding import CLI_NAME, PROJECT_NAME, TAGLINE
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


def _nan_median(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    return round(float(np.median(finite)), 3) if finite.size else None


def _tier1(args: argparse.Namespace) -> dict[str, object]:
    from motus.motion import align, read_tier1
    from motus.novelty import NoveltyWeights, tier1_novelty
    from motus.packets import read_tier0

    packets = read_tier0(args.file, audio=False, max_seconds=args.max_seconds).video
    m = read_tier1(args.file, packets=packets, workers=args.workers, max_seconds=args.max_seconds)
    weights = NoveltyWeights(mv_spread=args.spread_weight)
    nov = tier1_novelty(packets, align(packets, m), mode=args.mode, weights=weights)
    top = np.argsort(nov)[::-1][: args.top]
    notes = []
    if not m.has_motion_vectors:
        notes.append(f"{m.codec}: the decoder exports no motion vectors; novelty uses packets only")
    if m.fallback:
        notes.append(f"chunked decoding abandoned ({m.fallback}); decoded in one pass")
    if m.error:
        notes.append(m.error)
    return {
        "codec": m.codec,
        "resolution": f"{m.width}x{m.height}",
        "frames": m.n,
        "duration_s": round(m.duration_s, 3),
        "motion_vectors": m.has_motion_vectors,
        "qp": m.has_qp,
        "median": {
            "mv_mean_px": _nan_median(m.mv_mean),
            "mv_p95_px": _nan_median(m.mv_p95),
            "mv_zero": _nan_median(m.mv_zero),
            "mv_spread_px": _nan_median(m.mv_spread),
            "qp": _nan_median(m.qp),
        },
        "workers": m.workers,
        "chunks": m.chunks,
        "elapsed_s": round(m.elapsed_s, 3),
        "x_realtime": round(m.x_realtime, 1),
        "novelty_mode": args.mode,
        "top_novelty_s": [round(float(packets.t[i]), 3) for i in sorted(top)],
        "notes": notes,
    }


def _frames(args: argparse.Namespace) -> dict[str, object]:
    from pathlib import Path

    from motus.allocator import AllocatorConfig
    from motus.novelty import NoveltyWeights
    from motus.pipeline import frames_for, select
    from motus.scout import Scout

    start = time.perf_counter()
    scouting = args.picker == "scout"
    config = AllocatorConfig(alpha=args.alpha, within=args.within, tier_by=args.tier_by)
    if scouting:
        config = AllocatorConfig(tiers=(args.side, args.side, args.side))
    sel = select(
        args.file,
        args.budget,
        scout=Scout() if scouting else None,
        detail=args.detail or ("fast" if scouting else "full"),
        mode=args.mode,
        workers=args.workers,
        weights=NoveltyWeights(mv_spread=args.spread_weight),
        config=config,
        audio=not args.no_audio,
        subtitles=args.subtitles,
        asr=None if args.no_audio else args.whisper_model,
        query=args.query,
        query_weight=args.query_weight,
    )
    images = frames_for(sel)
    out_dir = Path(args.out) if args.out else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}[args.format]
    frames = []
    for i, (f, img) in enumerate(zip(sel.allocation.frames, images, strict=True)):
        row: dict[str, object] = {
            "t": round(img.t, 3),
            "tier": f.tier,
            "size": list(img.size),
            "novelty": round(f.novelty, 3),
            "segment": f.segment,
        }
        if out_dir is not None:
            dest = out_dir / f"{i:03d}_{img.t:010.3f}s_{f.tier}.{ext}"
            dest.write_bytes(img.encode(args.format))
            row["path"] = str(dest)
        frames.append(row)
    sel.timings_s["total"] = time.perf_counter() - start
    if out_dir is not None:
        manifest = sel.allocation.manifest()
        manifest["frames_written"] = frames
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return {
        "file": str(sel.path),
        "resolution": f"{sel.width}x{sel.height}",
        "duration_s": round(sel.packets.duration_s, 3),
        "signal_tier": sel.tier,
        "budget": args.budget,
        "segments": len(sel.allocation.segments),
        "tiers": sel.allocation.tier_counts(),
        "audio": None
        if sel.audio is None
        else {
            "codec": sel.audio.codec,
            "active_fraction": round(float(sel.audio.active.mean()), 3) if sel.audio.n else 0.0,
            "x_realtime": round(sel.audio.x_realtime, 1),
        },
        "transcript": None
        if sel.transcript is None
        else {
            "source": sel.transcript.source,
            "origin": sel.transcript.origin,
            "language": sel.transcript.language,
            "cues": len(sel.transcript.cues),
        },
        "asr": sel.asr,
        "change_points": [[round(c.t, 3), c.kind, c.strength] for c in sel.change_points],
        "frames": frames,
        "timings_s": {k: round(v, 4) for k, v in sel.timings_s.items()},
        "notes": sel.notes,
    }


def _index(args: argparse.Namespace) -> dict[str, object]:
    from motus.index import index_video
    from motus.server import BUDGET, _index_facts

    ix = index_video(
        args.file,
        detail=args.detail,
        cache=args.cache,
        force=args.force,
        subtitles=args.subtitles,
        asr=args.whisper_model,
        look_ahead=BUDGET,
    )
    return _index_facts(ix)


def _overview(args: argparse.Namespace) -> dict[str, object]:
    from pathlib import Path

    from motus.index import index_video, load_index

    if Path(args.video).is_file():
        ix = index_video(args.video, cache=args.cache, asr=args.whisper_model)
    else:
        ix = load_index(args.video, args.cache)
    return ix.overview(args.rows)


WHISPER_HELP = (
    "speech recognition for videos without subtitles: a Whisper model name (base, small, ...), "
    "the path of a folder holding one (./mine), or 'none' (needs the asr extra; default: base)"
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog=CLI_NAME, description=f"{PROJECT_NAME} {__version__}: {TAGLINE}"
    )
    ap.add_argument("--version", action="version", version=f"{PROJECT_NAME} {__version__}")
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
    m = sub.add_parser("tier1", help="motion-vector and QP statistics and full novelty")
    m.add_argument("file")
    m.add_argument("--mode", choices=["raw", "per_type", "per_type_detrended"], default="raw")
    m.add_argument("--workers", type=int, default=4, help="concurrent single-threaded decoders")
    m.add_argument("--spread-weight", type=float, default=0.0, help="weight of the MV spread term")
    m.add_argument("--top", type=int, default=10)
    m.add_argument("--max-seconds", type=float)
    m.set_defaults(fn=_tier1)
    f = sub.add_parser("frames", help="choose frames and resolutions, extract them")
    f.add_argument("file")
    f.add_argument("--budget", type=int, default=16, help="frames to choose")
    f.add_argument(
        "--picker",
        choices=["scout", "segments"],
        default="scout",
        help="scout: look at thumbnails of the likeliest moments (what the MCP server does); "
        "segments: the first design, on codec statistics alone",
    )
    f.add_argument("--side", type=int, default=320, help="longer side of a scout's frames")
    f.add_argument(
        "--detail", choices=["fast", "full"], help="default: full for segments, fast for scout"
    )
    f.add_argument("--mode", choices=["raw", "per_type", "per_type_detrended"], default="raw")
    f.add_argument("--alpha", type=float, default=0.7, help="segments only, like the next two")
    f.add_argument("--within", choices=["peaks", "stratified", "settled"], default="peaks")
    f.add_argument(
        "--tier-by",
        choices=["novelty", "spatial"],
        default="novelty",
        help="rank frames for resolution tiers by novelty or by spatial detail",
    )
    f.add_argument("--spread-weight", type=float, default=0.0)
    f.add_argument("--workers", type=int, default=4, help="decoders reading motion vectors")
    f.add_argument("--out", help="directory for the images and manifest.json")
    f.add_argument("--format", choices=["JPEG", "PNG", "WEBP"], default="JPEG")
    f.add_argument("--no-audio", action="store_true", help="ignore the soundtrack")
    f.add_argument("--subtitles", help="subtitle file (.srt/.vtt) to use as the transcript")
    f.add_argument("--whisper-model", default="base", help=WHISPER_HELP)
    f.add_argument("--query", help="question to weight the transcript-relevant moments")
    f.add_argument("--query-weight", type=float, default=1.0)
    f.set_defaults(fn=_frames)
    ix = sub.add_parser("index", help="analyse a video into the cache (what index_video does)")
    ix.add_argument("file")
    ix.add_argument("--detail", choices=["fast", "full"], default="fast")
    ix.add_argument("--subtitles", help="subtitle file (.srt/.vtt) to use as the transcript")
    ix.add_argument("--whisper-model", default="base", help=WHISPER_HELP)
    ix.add_argument("--cache", help="cache directory (default: $MOTUS_CACHE or ~/.cache/motus)")
    ix.add_argument("--force", action="store_true", help="re-analyse even if cached")
    ix.set_defaults(fn=_index)
    ov = sub.add_parser("overview", help="the text layer for a video_id or a file")
    ov.add_argument("video", help="video_id from `index`, or a video file")
    ov.add_argument("--rows", type=int, help="segments to show (default: by duration)")
    ov.add_argument("--cache", help="cache directory (default: $MOTUS_CACHE or ~/.cache/motus)")
    ov.add_argument("--whisper-model", default="base", help=WHISPER_HELP)
    ov.set_defaults(fn=_overview)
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
