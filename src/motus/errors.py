"""Structured errors: every failure carries a stable code, a message and a hint.

MCP tools return these as data instead of tracebacks.
"""

from __future__ import annotations

from dataclasses import dataclass

from motus.branding import DIST_NAME


@dataclass
class MotusError(Exception):
    code: str
    message: str
    hint: str = ""

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}" + (f" (hint: {self.hint})" if self.hint else "")

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message, "hint": self.hint}


def input_not_found(path: str) -> MotusError:
    return MotusError(
        "input_not_found", f"no such file: {path}", "pass an absolute path to a local video file"
    )


def unreadable(path: str, why: str) -> MotusError:
    return MotusError(
        "unreadable_media",
        f"cannot open {path}: {why}",
        "check that the file is a complete, playable video",
    )


def unsupported_codec(path: str, what: str) -> MotusError:
    return MotusError(
        "unsupported_codec",
        f"{path}: {what}, which MOTUS does not decode",
        "convert the file, for example: ffmpeg -i input -c:v libx264 -c:a aac output.mp4",
    )


def too_large(path: str, what: str) -> MotusError:
    return MotusError(
        "too_large",
        f"{path}: {what} is more than MOTUS takes on",
        "convert it to a smaller size, or cut it into parts",
    )


def no_video_stream(path: str) -> MotusError:
    return MotusError(
        "no_video_stream",
        f"{path} has no video stream",
        "audio-only files are not supported; pass a video file",
    )


def index_not_found(video_id: str) -> MotusError:
    return MotusError(
        "index_not_found",
        f"no index for video_id {video_id!r}",
        "call index_video with the file path first; list_indices shows what is cached",
    )


def source_missing(path: str, video_id: str) -> MotusError:
    return MotusError(
        "source_missing",
        f"the indexed file is no longer at {path} (video_id {video_id})",
        "call index_video with the file's new path; the cached analysis is reused",
    )


def source_changed(path: str, video_id: str) -> MotusError:
    return MotusError(
        "source_changed",
        f"{path} was changed after it was indexed (video_id {video_id})",
        "call index_video with its path again",
    )


def invalid_argument(name: str, why: str) -> MotusError:
    return MotusError("invalid_argument", f"{name}: {why}", "fix the argument and call again")


def url_unsupported(url: str, why: str) -> MotusError:
    return MotusError(
        "url_unsupported",
        f"cannot fetch {url}: {why}",
        "install yt-dlp (https://github.com/yt-dlp/yt-dlp) or download the video and pass "
        "its local path",
    )


def asr_unavailable() -> MotusError:
    return MotusError(
        "asr_unavailable",
        "speech recognition is not installed",
        f"install the asr extra (pip install '{DIST_NAME}[asr]'), or give a subtitle file",
    )


def asr_failed(model: str, why: str) -> MotusError:
    return MotusError(
        "asr_failed",
        f"speech recognition with whisper model {model!r} failed: {why}",
        "check the model name or folder (and the network on first use of a model name), or "
        "give a subtitle file",
    )
