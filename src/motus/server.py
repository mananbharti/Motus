"""MCP server: video input for agents, over stdio.

Tools: ``index_video``, ``get_video_overview``, ``query_frames``, ``get_transcript``,
``search_moments``, ``analyze_video``, ``list_indices``, ``delete_index``. Errors come back as
``{"error": {"code", "message", "hint"}}`` with ``isError`` set. Heavy work runs in a worker
thread so the server keeps answering while a video is analysed.

Run: ``motus-mcp`` (stdio). Cache: ``$MOTUS_CACHE`` or ``~/.cache/motus``.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, ParamSpec
from urllib.parse import unquote, urlparse

import anyio
import mcp_types as types
from mcp.server.mcpserver import Image, MCPServer

from motus import __version__, errors
from motus.allocator import AllocatorConfig
from motus.branding import MCP_SERVER_NAME, PROJECT_NAME, TAGLINE
from motus.excerpts import Line, estimate_tokens, excerpts, weave
from motus.frames import fit
from motus.index import (
    VideoIndex,
    cache_root,
    delete_index,
    index_video,
    list_indices,
    load_index,
)
from motus.scout import Scout
from motus.tokens import VENDORS, roomiest
from motus.transcript import search

HOW = "https://github.com/mananbharti/Motus#use-it-from-an-agent-mcp-stdio"

INSTRUCTIONS = f"""{PROJECT_NAME} lets you watch a video for few tokens. On CPU, it finds the
moments worth seeing from the compressed file, some thumbnails and the soundtrack, and sends you
only those frames.

1. index_video(path) once per file (or analyze_video for a one-shot answer). It returns a
   video_id; later calls reuse the cached analysis.
2. get_video_overview(video_id) before spending frames: segments, sound changes and speech,
   without pixels.
3. query_frames(video_id) for a first look at the whole video: 16 small frames by default.
   Pass your question as `query`: times it names and speech that matches it count, and you get
   that speech between the frames.
4. If that does not settle it, call query_frames again: with t0 and t1 around a moment, with
   `seen` (the times you have) for other frames, or with a larger max_side for small print.
5. get_transcript / search_moments for what is said.

Visual claims must cite the frames you fetched, by timestamp. Times are seconds from the start
of the file."""

DOWNLOAD_TIMEOUT_S = 1800
BUDGET = 16  # frames, and
SIDE = 320  # their longer side unless the caller wants others: as the benchmark tests them
MOST = 256  # frames in one answer
SPEECH = 0.4  # at most this share of the tokens goes to speech that matches the query
Model = Literal["claude", "claude-standard", "gpt", "gpt-4o", "gemini", "gemini-low"]
P = ParamSpec("P")


def _error(e: errors.MotusError) -> types.CallToolResult:
    body = {"error": e.to_dict()}
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(body))],
        structured_content=body,
        is_error=True,
    )


def _guard(fn: Callable[P, Awaitable[Any]]) -> Callable[P, Awaitable[Any]]:
    """Turn MOTUS errors into structured tool errors."""

    @functools.wraps(fn)
    async def run(*args: P.args, **kwargs: P.kwargs) -> Any:
        try:
            return await fn(*args, **kwargs)
        except errors.MotusError as e:
            return _error(e)

    return run


def _resolve(path_or_url: str, cache: Path) -> Path:
    """A local path for ``path_or_url``; URLs are fetched with yt-dlp into the cache."""
    parsed = urlparse(path_or_url)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path))
    if parsed.scheme not in ("http", "https"):
        return Path(path_or_url).expanduser()
    exe = shutil.which("yt-dlp")
    if exe is None:
        raise errors.url_unsupported(path_or_url, "yt-dlp is not installed")
    folder = cache / "downloads" / hashlib.sha256(path_or_url.encode()).hexdigest()[:16]
    found = [p for p in folder.glob("video.*") if p.suffix in (".mp4", ".mkv", ".webm", ".mov")]
    if found:
        return found[0]
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [
        exe,
        "--no-playlist",
        "--format",
        "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
        "--merge-output-format",
        "mp4",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs",
        "en.*,en",
        "--sub-format",
        "vtt",
        "--output",
        str(folder / "video.%(ext)s"),
        "--",
        path_or_url,
    ]
    try:
        done = subprocess.run(
            cmd, capture_output=True, text=True, timeout=DOWNLOAD_TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired as e:
        raise errors.url_unsupported(path_or_url, "yt-dlp timed out") from e
    found = [p for p in folder.glob("video.*") if p.suffix in (".mp4", ".mkv", ".webm", ".mov")]
    if done.returncode != 0 or not found:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
        raise errors.url_unsupported(path_or_url, f"yt-dlp failed: {tail[0]}")
    return found[0]


def _no_transcript(asr: dict[str, Any] | None) -> str:
    subs = "no subtitles found (sidecar .srt/.vtt or embedded text track)"
    if not asr:
        return f"{subs}; speech recognition was not asked for (whisper_model='none')"
    status = asr.get("status")
    if status == "no audio":
        return f"{subs}, and the video has no audio track"
    if status == "ok":
        return f"{subs}; speech recognition found no speech"
    hint = f" ({asr['hint']})" if asr.get("hint") else ""
    return f"{subs}; speech recognition {status}: {asr.get('error', '')}{hint}"


def _index_facts(ix: VideoIndex) -> dict[str, Any]:
    m = ix.meta
    video = m["media"]["video"]
    tr = ix.transcript
    transcript: dict[str, Any]
    if tr is not None:
        transcript = {"status": "ready", "source": tr.source, "cues": len(tr.cues)}
        if tr.language:
            transcript["language"] = tr.language
        if tr.source == "asr":
            transcript["model"] = tr.origin.removeprefix("whisper:")
    else:
        transcript = {"status": "none", "why": _no_transcript(m.get("asr"))}
    return {
        "video_id": ix.video_id,
        "path": str(ix.source),
        "duration_s": round(ix.duration_s, 3),
        "video": {k: video[k] for k in ("codec", "width", "height", "fps")},
        "audio": None if m.get("audio") is None else {"codec": m["audio"]["codec"]},
        "detail": ix.detail,
        "signal_tier": m["signals"]["tier"],
        "frames": m["signals"]["frames"],
        "change_points": len(ix.change_points),
        "novelty": {
            "p50": round(float(_quantile(ix, 0.5)), 3),
            "p90": round(float(_quantile(ix, 0.9)), 3),
            "max": round(float(_quantile(ix, 1.0)), 3),
        },
        "transcript": transcript,
        "timings_s": m.get("timings_s", {}),
        "notes": m.get("notes", []),
    }


def _quantile(ix: VideoIndex, q: float) -> float:
    import numpy as np

    shown = ix.novelty[~ix.hidden]
    return float(np.quantile(shown, q)) if shown.size else 0.0


def _frames_payload(
    ix: VideoIndex,
    *,
    t0: float | None = None,
    t1: float | None = None,
    budget: int | None = None,
    query: str | None = None,
    max_side: int | None = None,
    seen: list[float] | None = None,
    max_tokens: int | None = None,
    target_model: Model = "claude",
    speech: bool = True,
    inline: bool = True,
) -> list[Any]:
    """A line of facts, then a time and an image per frame, with speech that matches the query
    where it belongs between them. Everything here costs the reader tokens, so images carry
    nothing but their time; paths come with the frame's novelty."""
    if budget is not None and not 1 <= budget <= MOST:
        raise errors.invalid_argument("budget", f"must be between 1 and {MOST}")
    if t0 is not None and t1 is not None and t1 <= t0:
        raise errors.invalid_argument("t1", "must be greater than t0")
    if max_side is not None and max_side < 32:
        raise errors.invalid_argument("max_side", "must be at least 32 pixels")
    price = VENDORS[target_model]
    side = min(max_side or SIDE, ix.long_side)
    if max_side is None:
        side = roomiest(price, *ix.size, side)
    each = price.tokens(*fit(*ix.size, side))
    n = BUDGET if budget is None else budget
    if max_tokens is not None:
        if max_tokens < each:
            why = f"one frame of {side} px costs {target_model} {each} tokens"
            raise errors.invalid_argument("max_tokens", why)
        n = min(max_tokens // each, MOST if budget is None else budget)
    heard, said = None, []
    if speech and query and ix.transcript is not None:
        heard = replace(ix.transcript, cues=tuple(ix.transcript.between(t0, t1)))
        limit = int(SPEECH * (max_tokens or n * each))
        said = excerpts(heard, query, limit, match=1.0, least=0.5, beside=1, even=False)
    while True:
        notes: list[str] = []
        alloc = ix.allocate(
            n,
            t0=t0,
            t1=t1,
            query=query,
            config=AllocatorConfig(tiers=(side, side, side)),
            scout=Scout(),
            seen=seen or (),
            notes=notes,
        )
        lines = weave(heard, said, [f.t for f in alloc.frames]) if heard and said else []
        words = sum(estimate_tokens(_said(x)) for x in lines)
        if max_tokens is None or n * each + words <= max_tokens:
            break
        if n == 1:
            lines, words = [], 0
            break
        n = max(1, min(n - 1, (max_tokens - words) // each))
    if not alloc.frames:
        notes.append("no frames in that time range" + (" besides those seen" if seen else ""))
    paths = ix.frame_files(alloc.frames)
    head: dict[str, Any] = {
        "video_id": ix.video_id,
        "frames": len(paths),
        "image_tokens": {target_model: each * len(paths)},
    }
    if lines:
        head["speech_tokens"] = words
    if notes:
        head["notes"] = notes
    if not inline:
        if lines:
            head["speech"] = [[round(x.t, 3), x.words] for x in lines]
        head["frames"] = [
            {"t": round(f.t, 3), "novelty": round(f.novelty, 3), "path": str(p)}
            for f, p in zip(alloc.frames, paths, strict=True)
        ]
        return [json.dumps(head)]
    out: list[Any] = [json.dumps(head)]
    for i in range(len(paths) + 1):
        out += [_said(x) for x in lines if x.after == i]
        if i < len(paths):
            image = Image(data=paths[i].read_bytes(), format="jpeg")
            out += [f"t={alloc.frames[i].t:.3f} s", image]
    return out


def _said(line: Line) -> str:
    return f't={line.t:.3f} s, speech: "{line.words}"'


def _transcript_payload(ix: VideoIndex, t0: float | None, t1: float | None) -> dict[str, Any]:
    tr = ix.transcript
    if tr is None:
        return {"video_id": ix.video_id, "status": "none", "cues": []}
    cues = [[round(c.t0, 3), round(c.t1, 3), c.text] for c in tr.between(t0, t1)]
    return {
        "video_id": ix.video_id,
        "status": "ready",
        "source": tr.source,
        "language": tr.language,
        "cues": cues,
    }


def build_server(cache: str | Path | None = None) -> MCPServer:
    root = cache_root(cache)
    server = MCPServer(MCP_SERVER_NAME, instructions=INSTRUCTIONS, version=__version__)

    async def offload(fn: Callable[[], Any]) -> Any:
        return await anyio.to_thread.run_sync(fn)

    @server.tool(name="index_video")
    @_guard
    async def index_video_tool(
        path_or_url: str,
        detail: Literal["fast", "full"] = "fast",
        whisper_model: str = "base",
        subtitles: str | None = None,
    ) -> Any:
        """Analyse a video (local path, or URL when yt-dlp is installed) and cache the result.

        detail="fast" reads packet statistics only; "full" adds motion vectors where the codec
        exports them (H.264, MPEG-4 Part 2). subtitles: an .srt/.vtt file to use as the
        transcript; sidecar and embedded subtitles are found automatically. whisper_model:
        speech recognition for videos without subtitles ("base" by default, "small" is slower
        and more accurate, "none" skips it); it needs the asr extra, and the result says
        whether a transcript exists and why not."""

        def work() -> dict[str, Any]:
            ix = index_video(
                _resolve(path_or_url, root),
                detail=detail,
                cache=root,
                subtitles=subtitles,
                asr=whisper_model,
                look_ahead=BUDGET,
            )
            return _index_facts(ix)

        return await offload(work)

    @server.tool()
    @_guard
    async def get_video_overview(video_id: str) -> Any:
        """Segments with their share of visual activity, sound changes and speech, plus the
        strongest visual peaks: read this before spending frames."""
        return await offload(lambda: load_index(video_id, root).overview())

    @server.tool(structured_output=False)  # pictures and text, not JSON
    @_guard
    async def query_frames(
        video_id: str,
        t0: float | None = None,
        t1: float | None = None,
        budget: int | None = None,
        query: str | None = None,
        max_side: int | None = None,
        seen: list[float] | None = None,
        max_tokens: int | None = None,
        target_model: Model = "claude",
        speech: bool = True,
        inline: bool = True,
    ) -> Any:
        """Frames chosen for the time range [t0, t1] (whole video by default), each with its exact
        timestamp. Brief and unusual moments come first, and no long stretch goes without a frame.

        budget: how many frames (default 16). max_tokens: instead, as many frames as cost at most
        this many tokens in target_model. query: your question; times it names and moments where
        the speech matches it count for more, and what is said there stands between the frames
        (speech=False: frames only). seen: timestamps you already have, to get other frames.
        max_side: longer side of the frames in pixels (default 320, or more where target_model
        charges no more for it); raise it, to 1280 say, to read small print in a few frames.
        inline=False: file paths, not images."""

        def work() -> list[Any]:
            return _frames_payload(
                load_index(video_id, root),
                t0=t0,
                t1=t1,
                budget=budget,
                query=query,
                max_side=max_side,
                seen=seen,
                max_tokens=max_tokens,
                target_model=target_model,
                speech=speech,
                inline=inline,
            )

        return await offload(work)

    @server.tool()
    @_guard
    async def get_transcript(
        video_id: str, t0: float | None = None, t1: float | None = None
    ) -> Any:
        """Timestamped transcript cues [t0, t1, text], optionally within [t0, t1]."""
        return await offload(lambda: _transcript_payload(load_index(video_id, root), t0, t1))

    @server.tool()
    @_guard
    async def search_moments(video_id: str, query: str, top_k: int = 5) -> Any:
        """Moments whose speech best matches the query (BM25 over the transcript)."""

        def work() -> dict[str, Any]:
            ix = load_index(video_id, root)
            if ix.transcript is None:
                return {"video_id": video_id, "moments": [], "notes": ["no transcript"]}
            hits = search(ix.transcript, query, top_k=max(1, min(top_k, 50)))
            moments = [
                {"t0": round(h.t0, 3), "t1": round(h.t1, 3), "score": h.score, "text": h.text}
                for h in hits
            ]
            return {"video_id": video_id, "query": query, "moments": moments}

        return await offload(work)

    @server.tool(structured_output=False)  # as above
    @_guard
    async def analyze_video(
        path_or_url: str,
        query: str | None = None,
        budget: int = BUDGET,
        detail: Literal["fast", "full"] = "fast",
        whisper_model: str = "base",
    ) -> Any:
        """One shot: index if needed, then the overview and the chosen frames, with the speech
        that matches the query between them, or else the start of the transcript.
        whisper_model: as for index_video."""

        def work() -> list[Any]:
            ix = index_video(
                _resolve(path_or_url, root),
                detail=detail,
                cache=root,
                asr=whisper_model,
                look_ahead=min(budget, MOST),
            )
            overview = ix.overview()
            speech: dict[str, Any] = {"status": "none"}
            if ix.transcript is not None:
                if query and search(ix.transcript, query, top_k=1):
                    speech = {"status": "what matches the query stands between the frames"}
                else:
                    text = ix.transcript.text()
                    status = "nothing said matches the query; " if query else ""
                    status += "start of transcript" + (" (truncated)" if len(text) > 2000 else "")
                    speech = {"status": status, "text": text[:2000]}
            frames = _frames_payload(ix, budget=budget, query=query)
            head = {"overview": overview, "speech": speech}
            return [json.dumps(head), *frames]

        return await offload(work)

    @server.tool(name="list_indices")
    @_guard
    async def list_indices_tool() -> Any:
        """Videos in the local cache."""
        return {"cache": str(root), "indices": await offload(lambda: list_indices(root))}

    @server.tool(name="delete_index")
    @_guard
    async def delete_index_tool(video_id: str) -> Any:
        """Remove one video's cached analysis and frames (the video file is not touched)."""
        return {
            "video_id": video_id,
            "deleted": await offload(lambda: delete_index(video_id, root)),
        }

    return server


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="motus-mcp",
        description=f"{PROJECT_NAME} {__version__}: {TAGLINE}. This is its MCP server. An "
        "agent starts it and talks to it over standard input and output.",
        epilog=f"How to add it to yours: {HOW}",
    )
    ap.add_argument("--version", action="version", version=f"{PROJECT_NAME} {__version__}")
    ap.parse_args(argv)
    if sys.stdin.isatty():  # started by a person
        print(f"Waiting for an agent. How to add this to yours: {HOW}", file=sys.stderr)
    build_server(os.environ.get("MOTUS_CACHE")).run("stdio")


if __name__ == "__main__":
    main()
