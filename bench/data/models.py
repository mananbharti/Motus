"""Pinned VLM weights (GGUF) for the local backends, verified by SHA-256."""

from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path
from typing import Any, cast

from bench.data.remote import USER_AGENT, download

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
    # A second model family; not in the default fetch plan while bandwidth is the constraint.
    "smolvlm2-2.2b": [
        ("ggml-org/SmolVLM2-2.2B-Instruct-GGUF", "SmolVLM2-2.2B-Instruct-Q8_0.gguf"),
        ("ggml-org/SmolVLM2-2.2B-Instruct-GGUF", "mmproj-SmolVLM2-2.2B-Instruct-f16.gguf"),
    ],
}


def _api(url: str) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def resolve_lock(keys: list[str] | None = None) -> dict[str, list[dict[str, object]]]:
    """Freeze repo revisions, sizes and SHA-256 hashes (from the Hub's LFS metadata).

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
            entries.append(
                {
                    "repo": repo,
                    "revision": rev,
                    "file": name,
                    "size": meta["size"],
                    "sha256": meta["lfs"]["oid"],
                }
            )
        lock[key] = entries
    LOCK.write_text(json.dumps(lock, indent=1) + "\n")
    return lock


def fetch_models(root: Path, keys: list[str] | None = None) -> None:
    lock = resolve_lock(keys)
    for key in keys or list(lock):
        for e in lock[key]:
            url = f"https://huggingface.co/{e['repo']}/resolve/{e['revision']}/{e['file']}"
            dest = root / key / str(e["file"])
            log.info("model %s: %s (%.2f GB)", key, e["file"], int(e["size"]) / 1e9)  # type: ignore[call-overload]
            download(url, dest, sha256=str(e["sha256"]), size=int(e["size"]))  # type: ignore[call-overload]
            log.info("model %s: %s verified", key, e["file"])
