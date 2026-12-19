"""Pinned model files: VLM weights (GGUF) for the local backends and the speech recogniser,
verified by SHA-256 (files in Git LFS) or by git blob id (small files kept in plain git)."""

from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path
from typing import Any, cast

from bench.data.remote import USER_AGENT, download, retry

log = logging.getLogger("bench.data")

LOCK = Path(__file__).resolve().parents[1] / "models.lock.json"

# (repo, file) pairs. Revisions and hashes are resolved once and frozen in models.lock.json.
# Vision projectors are Qwen's own Q8_0 files: 0.4 GB smaller than F16 per model, which matters on
# a slow link, and every frame sampler under comparison goes through the same encoder.
MODELS: dict[str, list[tuple[str, str]]] = {
    "qwen3vl-2b": [
        ("Qwen/Qwen3-VL-2B-Instruct-GGUF", "Qwen3VL-2B-Instruct-Q4_K_M.gguf"),
        ("Qwen/Qwen3-VL-2B-Instruct-GGUF", "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"),
    ],
    "qwen3vl-8b": [
        ("Qwen/Qwen3-VL-8B-Instruct-GGUF", "Qwen3VL-8B-Instruct-Q4_K_M.gguf"),
        ("Qwen/Qwen3-VL-8B-Instruct-GGUF", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"),
    ],
    # faster-whisper's CTranslate2 conversion of Whisper base (master doc 5.4: the ASR fallback
    # for videos without subtitles). WhisperModel() loads it from the folder.
    "whisper-base": [
        ("Systran/faster-whisper-base", name)
        for name in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
    ],
    # A second model family; not in the default fetch plan while bandwidth is the constraint.
    "smolvlm2-2.2b": [
        ("ggml-org/SmolVLM2-2.2B-Instruct-GGUF", "SmolVLM2-2.2B-Instruct-Q8_0.gguf"),
        ("ggml-org/SmolVLM2-2.2B-Instruct-GGUF", "mmproj-SmolVLM2-2.2B-Instruct-f16.gguf"),
    ],
}


def _api(url: str) -> object:
    def go() -> object:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    return retry(go, f"GET {url}")


def resolve_lock(keys: list[str] | None = None) -> dict[str, list[dict[str, object]]]:
    """Freeze repo revisions, sizes and hashes: SHA-256 from the Hub's LFS metadata, or the git
    blob id for files kept in plain git.

    Entries already in the lock are never re-resolved; new keys are added to it.
    """
    lock: dict[str, list[dict[str, object]]] = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    wanted = [k for k in (keys or list(MODELS)) if k not in lock]
    if not wanted:
        return lock
    for key in wanted:
        files = MODELS[key]
        entries = []
        for repo, name in files:
            info = cast(dict[str, Any], _api(f"https://huggingface.co/api/models/{repo}"))
            rev = info["sha"]
            tree = cast(
                list[dict[str, Any]], _api(f"https://huggingface.co/api/models/{repo}/tree/{rev}")
            )
            meta = next(x for x in tree if x["path"] == name)
            entry: dict[str, object] = {
                "repo": repo,
                "revision": rev,
                "file": name,
                "size": meta["size"],
            }
            if meta.get("lfs"):
                entry["sha256"] = meta["lfs"]["oid"]
            else:
                entry["git_sha1"] = meta["oid"]
            entries.append(entry)
        lock[key] = entries
    LOCK.write_text(json.dumps(lock, indent=1) + "\n")
    return lock


def fetch_models(root: Path, keys: list[str] | None = None) -> None:
    lock = resolve_lock(keys)
    for key in keys or list(lock):
        for e in lock[key]:
            url = f"https://huggingface.co/{e['repo']}/resolve/{e['revision']}/{e['file']}"
            dest = root / key / str(e["file"])
            size = int(cast(int, e["size"]))
            log.info("model %s: %s (%.2f GB)", key, e["file"], size / 1e9)
            sha256, git_sha1 = e.get("sha256"), e.get("git_sha1")
            download(
                url,
                dest,
                sha256=None if sha256 is None else str(sha256),
                size=size,
                git_sha1=None if git_sha1 is None else str(git_sha1),
            )
            log.info("model %s: %s verified", key, e["file"])
