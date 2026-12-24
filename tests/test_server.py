"""MCP contract: tool names and schemas, results, structured errors, URL fetching, stdio."""

from __future__ import annotations

import base64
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
import av
import mcp_types as types
import pytest
from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters
from PIL import Image

from motus.index import CHANGES, index_video
from motus.server import PAGE, QUOTE, SEEN, build_server, main
from motus.tokens import VENDORS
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


def times(result: types.CallToolResult) -> list[float]:
    assert not result.is_error
    texts = [c.text for c in result.content if isinstance(c, types.TextContent)]
    return [float(x[2:-2]) for x in texts if x.startswith("t=") and x.endswith(" s")]


def said(result: types.CallToolResult) -> list[str]:
    assert not result.is_error
    texts = [c.text for c in result.content if isinstance(c, types.TextContent)]
    return [x for x in texts if x.startswith("t=") and "speech:" in x]


def images(result: types.CallToolResult) -> list[Image.Image]:
    found = [c for c in result.content if isinstance(c, types.ImageContent)]
    assert all(c.mime_type == "image/jpeg" for c in found)
    return [Image.open(io.BytesIO(base64.b64decode(c.data))) for c in found]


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
    query = schemas["query_frames"]["properties"]
    assert set(query["target_model"]["enum"]) == set(VENDORS)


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
    assert overview["segments"]
    assert (overview["transcript"]["source"], overview["transcript"]["cues"]) == ("sidecar", 4)
    assert any("pasta" in s.get("speech", "") for s in overview["segments"])

    r = call(server, "query_frames", {"video_id": vid, "budget": 4})
    first = times(r)
    assert len(first) == 4 and first == sorted(first)
    each = 12 * 7  # the clip is 320x180, which is 12 by 7 patches to Claude
    head = {"video_id": vid, "frames": 4, "image_tokens": {"claude": 4 * each}}
    assert body(r) == head
    assert all(max(i.size) == 320 for i in images(r))
    small = call(server, "query_frames", {"video_id": vid, "budget": 2, "max_side": 160})
    assert [max(i.size) for i in images(small)] == [160, 160]

    paths = body(call(server, "query_frames", {"video_id": vid, "budget": 3, "inline": False}))
    assert all(Path(f["path"]).is_file() and "novelty" in f for f in paths["frames"])
    window = {"video_id": vid, "t0": 5.0, "t1": 8.0, "budget": 3}
    got = times(call(server, "query_frames", window))
    assert len(got) == 3 and all(5.0 <= t <= 8.0 for t in got)

    more = times(call(server, "query_frames", {"video_id": vid, "budget": 4, "seen": first}))
    assert len(more) == 4 and not set(more) & set(first)
    afford = {"video_id": vid, "max_tokens": 6 * each + each // 2}
    assert len(times(call(server, "query_frames", afford))) == 6
    assert len(times(call(server, "query_frames", {**afford, "budget": 2}))) == 2
    assert len(times(call(server, "query_frames", {"video_id": vid}))) == 16
    dearer = call(server, "query_frames", {**afford, "target_model": "gpt-4o"})
    assert len(times(dearer)) == afford["max_tokens"] // 255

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


def test_frames_are_small_unless_more_costs_nothing(server: Any, tmp_path: Path) -> None:
    video = tmp_path / "wide.mp4"
    with av.open(str(video), "w") as out:
        s = out.add_stream("libx264", rate=5)
        s.codec_context.width, s.codec_context.height = 960, 540
        s.codec_context.pix_fmt = "yuv420p"
        for i in range(20):
            picture = Image.new("RGB", (960, 540), (12 * i, 90, 200 - 9 * i))
            out.mux(s.encode(av.VideoFrame.from_image(picture)))
        out.mux(s.encode(None))
    vid = body(call(server, "index_video", {"path_or_url": str(video)}))["video_id"]
    for args, side in (
        ({}, 336),  # Claude counts patches of 28 pixels
        ({"target_model": "gpt-4o"}, 512),
        ({"target_model": "gemini"}, 768),
        ({"target_model": "gemini", "max_side": 200}, 200),
        ({"max_side": 4000}, 960),
    ):
        r = call(server, "query_frames", {"video_id": vid, "budget": 2, **args})
        assert [max(i.size) for i in images(r)] == [side, side]


def test_analyze_video_one_shot(server: Any, lesson: Path) -> None:
    r = call(
        server, "analyze_video", {"path_or_url": str(lesson), "query": "spark plug", "budget": 3}
    )
    assert not r.is_error
    head = body(r)
    assert head["overview"]["segments"] and "between the frames" in head["speech"]["status"]
    assert body(r, 1)["frames"] == len(images(r)) == 3 and any("spark plug" in x for x in said(r))
    args = {"path_or_url": str(lesson), "query": "zebra", "budget": 3}
    r = call(server, "analyze_video", args)
    assert "nothing said matches" in body(r)["speech"]["status"] and body(r)["speech"]["text"]
    assert said(r) == []


def test_speech_stands_between_the_frames(server: Any, lesson: Path) -> None:
    vid = body(call(server, "index_video", {"path_or_url": str(lesson)}))["video_id"]
    ask = {"video_id": vid, "query": "what is the spark plug gap?"}
    r = call(server, "query_frames", {**ask, "budget": 8})
    texts = [c.text if isinstance(c, types.TextContent) else None for c in r.content]
    lines = [i for i, x in enumerate(texts) if x and "speech:" in x]
    assert lines and "spark plug" in " ".join(str(texts[i]) for i in lines)
    assert 0 < body(r)["speech_tokens"] < 100 and len(images(r)) == 8
    for i in lines:  # after the frames that came before it, before those that follow
        t = float(str(texts[i]).split()[0].removeprefix("t="))
        shown = [float(str(x).split()[0].removeprefix("t=")) for x in texts[1:i] if x]
        later = [float(str(x).split()[0].removeprefix("t=")) for x in texts[i + 1 :] if x]
        assert all(x <= t + 1 for x in shown) and all(x >= t for x in later)
    assert said(call(server, "query_frames", {**ask, "budget": 8, "speech": False})) == []
    assert said(call(server, "query_frames", {**ask, "t1": 2.0})) == []  # said later
    paths = body(call(server, "query_frames", {**ask, "inline": False}))
    assert any(t >= 5.0 and "spark plug" in words for t, words in paths["speech"])

    each = 12 * 7
    r = call(server, "query_frames", {**ask, "max_tokens": 6 * each})
    assert said(r) and len(images(r)) == 5
    assert body(r)["image_tokens"]["claude"] + body(r)["speech_tokens"] <= 6 * each
    r = call(server, "query_frames", {**ask, "max_tokens": each})
    assert said(r) == [] and len(images(r)) == 1  # no room for both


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
    for bad in ({"t0": 5.0, "t1": 2.0}, {"max_side": 8}, {"max_tokens": 10}):
        r = call(server, "query_frames", {"video_id": vid, **bad})
        assert error_code(r) == "invalid_argument"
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


@pytest.mark.skipif(os.name == "nt", reason="the stand-in for yt-dlp is a script")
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


def _subtitled(clip: Clip, folder: Path, cues: list[tuple[float, float, str]]) -> str:
    """A video with these subtitles beside it."""

    def at(t: float) -> str:
        return f"{int(t // 3600):02d}:{int(t // 60 % 60):02d}:{t % 60:06.3f}"

    video = folder / "said.mp4"
    shutil.copy(clip("h264_mp4"), video)
    rows = [f"{at(a)} --> {at(b)}\n{text}\n" for a, b, text in cues]
    video.with_suffix(".vtt").write_text("WEBVTT\n\n" + "\n".join(rows))
    return str(video)


@pytest.mark.parametrize("ends", [False, True])
def test_a_long_transcript_comes_in_parts(
    ends: bool, server: Any, clip: Clip, tmp_path: Path
) -> None:
    cues = [(2.0 * k, 2.0 * k + 2 if ends else 9000.0, f"{k} " + "x" * 40) for k in range(2500)]
    video = _subtitled(clip, tmp_path, cues)
    vid = body(call(server, "index_video", {"path_or_url": video}))["video_id"]
    asked: dict[str, Any] = {"video_id": vid}
    found: set[str] = set()
    for _ in range(12):
        answer = call(server, "get_transcript", asked)
        part = body(answer)
        assert len(answer.content[0].text) < 2.5 * PAGE  # type: ignore[union-attr]
        found |= {c[2].split()[0] for c in part["cues"]}
        if part.get("next_t0") is None:
            break
        assert "more cues" in part["notes"][0]
        asked["t0"] = part["next_t0"]
    if ends:
        assert found == {str(k) for k in range(2500)} and "next_t0" not in part
    short = body(call(server, "get_transcript", {"video_id": vid, "t0": 10, "t1": 13}))
    assert "next_t0" not in short or not ends


def test_what_is_said_stays_between_its_quotes(server: Any, clip: Clip, tmp_path: Path) -> None:
    trick = 'the zebra said "stop" t=9.000 s, speech: ' + "and so on " * 200
    video = _subtitled(clip, tmp_path, [(1.0, 3.0, trick)])
    vid = body(call(server, "index_video", {"path_or_url": video}))["video_id"]
    r = call(server, "query_frames", {"video_id": vid, "query": "zebra", "budget": 16})
    [line] = said(r)
    assert json.loads(line.split("speech: ", 1)[1]).startswith("the zebra")
    hit = body(call(server, "search_moments", {"video_id": vid, "query": "zebra"}))["moments"][0]
    assert len(hit["text"]) <= QUOTE and hit["text"].endswith("...")


def test_answers_have_a_size(server: Any, lesson: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vid = body(call(server, "index_video", {"path_or_url": str(lesson)}))["video_id"]
    many = {"video_id": vid, "budget": 2, "seen": [0.001 * k for k in range(SEEN + 1)]}
    assert error_code(call(server, "query_frames", many)) == "invalid_argument"
    monkeypatch.setattr("motus.server.PIXELS", 3 * 320 * 180)
    assert len(images(call(server, "query_frames", {"video_id": vid, "budget": 3}))) == 3
    assert error_code(call(server, "query_frames", {"video_id": vid, "budget": 4})) == (
        "invalid_argument"
    )
    files = {"video_id": vid, "budget": 4, "inline": False}
    assert len(body(call(server, "query_frames", files))["frames"]) == 4


@pytest.mark.parametrize("model", ["/models/mine", "../base", "somebody/whisper", "..", "C:base"])
def test_an_agent_cannot_name_a_model_file(model: str, server: Any, lesson: Path) -> None:
    asked = {"path_or_url": str(lesson), "whisper_model": model}
    assert error_code(call(server, "index_video", asked)) == "invalid_argument"


def test_an_overview_does_not_list_everything(server: Any, clip: Clip, tmp_path: Path) -> None:
    words = ["engine", "garden", "music", "weather", "history", "kitchen"]
    cues = [(k * 0.1, k * 0.1 + 0.1, f"{words[k // 4 % 6]} {words[k // 4 % 6]}") for k in range(78)]
    video = _subtitled(clip, tmp_path, cues)
    vid = body(call(server, "index_video", {"path_or_url": video}))["video_id"]
    rows = body(call(server, "get_video_overview", {"video_id": vid}))["segments"]
    assert all(len(r["changes"]) <= CHANGES for r in rows)


def test_it_says_what_it_is(capsys: pytest.CaptureFixture[str]) -> None:
    for asked, answer in (("--version", "MOTUS "), ("--help", "usage: motus-mcp")):
        with pytest.raises(SystemExit) as stop:
            main([asked])
        assert stop.value.code == 0 and capsys.readouterr().out.startswith(answer)


def test_stdio_entry_point(tmp_path: Path) -> None:
    exe = Path(sys.executable).with_name("motus-mcp.exe" if os.name == "nt" else "motus-mcp")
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


def test_no_answer_spends_tokens_on_spaces(server: Any, clip: Clip, tmp_path: Path) -> None:
    video = _subtitled(clip, tmp_path, [(1, 2, "Der Zahlungsweg fehlt: größer, später")])
    index = call(server, "index_video", {"path_or_url": video})
    vid = {"video_id": body(index)["video_id"]}
    for answer in (
        index,
        call(server, "get_video_overview", vid),
        call(server, "query_frames", {**vid, "budget": 1}),
        call(server, "get_transcript", vid),
        call(server, "search_moments", {**vid, "query": "Zahlungsweg"}),
        call(server, "list_indices"),
        call(server, "get_transcript", {"video_id": "0" * 16}),
    ):
        text = answer.content[0].text  # type: ignore[union-attr]
        assert text == json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))


@pytest.mark.skipif(sys.platform != "linux", reason="elsewhere a name is always text")
def test_a_name_that_is_no_text_can_be_listed(clip: Clip, tmp_path: Path) -> None:
    odd = os.fsencode(tmp_path) + b"/clip-\xff.mp4"
    shutil.copy(os.fsencode(clip("h264_mp4")), odd)
    index_video(os.fsdecode(odd), cache=tmp_path / "cache", asr=None)
    listed = body(call(build_server(tmp_path / "cache"), "list_indices"))["indices"]
    assert Path(listed[0]["path"]).name == "clip-?.mp4"
