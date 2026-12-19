"""MCP contract: tool names and schemas, results, structured errors, URL fetching, stdio."""

from __future__ import annotations

import io
import json
import os
import shutil
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anyio
import mcp_types as types
import pytest
from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters
from PIL import Image

from motus.server import build_server
from tests.test_pipeline import SUBS

Clip = Callable[[str], Path]
TOOLS = {
    "index_video",
    "get_video_overview",
    "query_frames",
    "get_transcript",
    "search_moments",
    "analyze_video",
    "list_indices",
    "delete_index",
}


def call(server: Any, name: str, args: dict[str, Any] | None = None) -> types.CallToolResult:
    async def go() -> types.CallToolResult:
        async with Client(server) as client:
            return await client.call_tool(name, args or {})

    return anyio.run(go)


def body(result: types.CallToolResult, item: int = 0) -> Any:
    first = result.content[item]
    assert isinstance(first, types.TextContent)
    return json.loads(first.text)


def error_code(result: types.CallToolResult) -> str:
    assert result.is_error
    return str(body(result)["error"]["code"])


@pytest.fixture
def lesson(clip: Clip, tmp_path: Path) -> Path:
    video = tmp_path / "media" / "lesson.mp4"
    video.parent.mkdir()
    shutil.copy(clip("h264_mp4"), video)
    (video.parent / "lesson.srt").write_text(SUBS)
    return video


@pytest.fixture
def server(tmp_path: Path) -> Any:
    return build_server(tmp_path / "cache")


def test_tools_and_instructions(server: Any) -> None:
    async def go() -> tuple[set[str], dict[str, Any], str | None]:
        async with Client(server) as client:
            listed = await client.list_tools()
            schemas = {t.name: t.input_schema for t in listed.tools}
            return set(schemas), schemas, client.instructions

    names, schemas, instructions = anyio.run(go)
    assert names == TOOLS
    assert instructions and "cite the frames" in instructions
    assert schemas["index_video"]["required"] == ["path_or_url"]
    detail = schemas["index_video"]["properties"]["detail"]
    assert detail["default"] == "fast" and set(detail["enum"]) == {"fast", "full"}
    assert schemas["query_frames"]["properties"]["budget"]["default"] == 8


def test_index_overview_frames_transcript(server: Any, lesson: Path) -> None:
    r = call(server, "index_video", {"path_or_url": str(lesson)})
    assert not r.is_error
    facts = body(r)
    vid = facts["video_id"]
    assert len(vid) == 16 and facts["duration_s"] == pytest.approx(8.0, abs=0.1)
    assert facts["transcript"] == {"status": "ready", "source": "sidecar", "cues": 4}
    assert facts["signal_tier"] == 0 and facts["change_points"] >= 1  # fast: packets only
    again = body(call(server, "index_video", {"path_or_url": str(lesson), "detail": "full"}))
    assert again["video_id"] == vid and again["signal_tier"] == 1

    overview = body(call(server, "get_video_overview", {"video_id": vid}))
    assert overview["segments"] and overview["transcript"].startswith("sidecar")
    assert any("pasta" in s.get("speech", "") for s in overview["segments"])

    r = call(server, "query_frames", {"video_id": vid, "budget": 4})
    head = body(r)
    assert head["allocated"] == 4 and len(r.content) == 1 + 2 * 4
    for k, row in enumerate(head["frames"]):
        caption, image = r.content[1 + 2 * k], r.content[2 + 2 * k]
        assert isinstance(caption, types.TextContent) and f"t={row['t']:.3f}" in caption.text
        assert isinstance(image, types.ImageContent) and image.mime_type == "image/jpeg"
        import base64

        img = Image.open(io.BytesIO(base64.b64decode(image.data)))
        assert max(img.size) == min(row["tier"], 320)  # the clip is 320x180

    paths = body(call(server, "query_frames", {"video_id": vid, "budget": 3, "inline": False}))
    assert all(Path(f["path"]).is_file() for f in paths["frames"])
    window = body(
        call(server, "query_frames", {"video_id": vid, "t0": 5.0, "t1": 8.0, "budget": 3})
    )
    assert window["allocated"] == 3 and all(5.0 <= f["t"] <= 8.0 for f in window["frames"])
    small = call(server, "query_frames", {"video_id": vid, "budget": 2, "max_side": 160})
    assert all(f["tier"] <= 160 for f in body(small)["frames"])

    late = body(call(server, "get_transcript", {"video_id": vid, "t0": 5.0}))
    assert late["status"] == "ready" and [c[2][:9] for c in late["cues"]] == [
        "now the e",
        "check the",
    ]
    hits = body(call(server, "search_moments", {"video_id": vid, "query": "spark plug gap"}))
    assert hits["moments"] and hits["moments"][0]["t1"] >= 5.0

    listed = body(call(server, "list_indices"))
    assert [i["video_id"] for i in listed["indices"]] == [vid]
    assert body(call(server, "delete_index", {"video_id": vid})) == {
        "video_id": vid,
        "deleted": True,
    }
    assert error_code(call(server, "get_video_overview", {"video_id": vid})) == "index_not_found"


def test_analyze_video_one_shot(server: Any, lesson: Path) -> None:
    r = call(
        server, "analyze_video", {"path_or_url": str(lesson), "query": "spark plug", "budget": 3}
    )
    assert not r.is_error
    head = body(r)
    assert head["overview"]["segments"] and head["speech"]["moments"][0][0] >= 5.0
    frames = body(r, 1)
    assert frames["allocated"] == 3 and frames["query"] == "spark plug"
    assert sum(isinstance(c, types.ImageContent) for c in r.content) == 3


def test_structured_errors(server: Any, lesson: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert (
        error_code(call(server, "index_video", {"path_or_url": "/no/such.mp4"}))
        == "input_not_found"
    )
    assert (
        error_code(call(server, "get_video_overview", {"video_id": "../../etc"}))
        == "invalid_argument"
    )
    vid = body(call(server, "index_video", {"path_or_url": str(lesson)}))["video_id"]
    assert (
        error_code(call(server, "query_frames", {"video_id": vid, "budget": 0}))
        == "invalid_argument"
    )
    bad_range = {"video_id": vid, "t0": 5.0, "t1": 2.0}
    assert error_code(call(server, "query_frames", bad_range)) == "invalid_argument"
    monkeypatch.setenv("PATH", "")
    url = {"path_or_url": "https://videos.example/talk"}
    assert error_code(call(server, "index_video", url)) == "url_unsupported"


def test_moved_source(server: Any, lesson: Path, tmp_path: Path) -> None:
    vid = body(call(server, "index_video", {"path_or_url": str(lesson)}))["video_id"]
    moved = tmp_path / "elsewhere.mp4"
    lesson.rename(moved)
    assert error_code(call(server, "query_frames", {"video_id": vid})) == "source_missing"
    again = body(call(server, "index_video", {"path_or_url": str(moved)}))
    assert again["video_id"] == vid and again["path"] == str(moved)  # same content, new path
    assert not call(server, "query_frames", {"video_id": vid, "budget": 2}).is_error


FAKE_YTDLP = """#!{python}
import pathlib, shutil, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--output") + 1])
calls = pathlib.Path({calls!r})
before = calls.read_text() if calls.exists() else ""
calls.write_text(before + " ".join(args) + "\\n")
shutil.copy({clip!r}, out.parent / "video.mp4")
(out.parent / "video.en.vtt").write_text("WEBVTT\\n\\n00:00.500 --> 00:02.000\\nfetched words\\n")
"""


def test_urls_through_ytdlp(
    server: Any, clip: Clip, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.txt"
    exe = bin_dir / "yt-dlp"
    exe.write_text(
        FAKE_YTDLP.format(python=sys.executable, calls=str(calls), clip=str(clip("h264_mp4")))
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    url = {"path_or_url": "https://videos.example/talk?id=1"}
    facts = body(call(server, "index_video", url))
    assert "/downloads/" in facts["path"] and facts["transcript"]["status"] == "ready"
    lines = calls.read_text().splitlines()
    assert len(lines) == 1 and lines[0].endswith("-- https://videos.example/talk?id=1")
    assert "--no-playlist" in lines[0]
    body(call(server, "index_video", url))  # cached download: yt-dlp is not run again
    assert len(calls.read_text().splitlines()) == 1


def test_stdio_entry_point(tmp_path: Path) -> None:
    exe = Path(sys.executable).with_name("motus-mcp")
    assert exe.is_file(), "install the package (uv sync) to get the motus-mcp script"
    params = StdioServerParameters(
        command=str(exe), env={**os.environ, "MOTUS_CACHE": str(tmp_path / "cache")}
    )

    async def go() -> set[str]:
        async with Client(params) as client:
            listed = await client.list_tools()
            result = await client.call_tool("list_indices", {})
            assert json.loads(result.content[0].text)["indices"] == []  # type: ignore[union-attr]
            return {t.name for t in listed.tools}

    assert anyio.run(go) == TOOLS
