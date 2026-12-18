"""Structured errors: every failure carries a stable code, a message and a hint.

MCP tools return these as data instead of tracebacks (master doc, section 5.7).
"""

from __future__ import annotations

from dataclasses import dataclass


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


def no_video_stream(path: str) -> MotusError:
    return MotusError(
        "no_video_stream",
        f"{path} has no video stream",
        "audio-only files are not supported; pass a video file",
    )
