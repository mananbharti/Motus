"""Local VLMs through llama.cpp's ``llama-server`` (OpenAI-compatible chat API, mtmd images).

``Server`` starts the binary on a free local port with a model and its vision projector from
``models/<key>/`` (pinned in bench/models.lock.json), waits for /health, and stops it on exit;
it never touches a server it did not start. ``Client`` talks to any compatible endpoint, so a
server started by hand works too (``--server-url``).

Binary: ``$MOTUS_LLAMA_SERVER``, else the first build that lists a GPU among ``llama-server`` on
PATH and the CUDA builds bundled with Ollama under /usr/local/lib/ollama (their libraries go on
LD_LIBRARY_PATH for the child only); a CPU-only build only when nothing sees a GPU.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOCK = Path(__file__).resolve().parent / "models.lock.json"
OLLAMA_LIB = Path("/usr/local/lib/ollama")


@dataclass(frozen=True)
class Backend:
    key: str  # entry in models.lock.json and folder under models/
    ctx: int  # context length; frames x tokens per frame must fit
    args: tuple[str, ...] = ()


BACKENDS = {
    "qwen3vl-2b": Backend("qwen3vl-2b", ctx=40960),
    "qwen3vl-8b": Backend(
        "qwen3vl-8b", ctx=24576, args=("--cache-type-k", "q8_0", "--cache-type-v", "q8_0")
    ),
}


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    prompt_ms: float | None  # server-side prompt processing, images included
    predicted_ms: float | None
    wall_s: float
    first: dict[str, float] = field(default_factory=dict)  # likeliest first tokens: log-prob.


class Client:
    def __init__(self, base_url: str, timeout_s: float = 1800.0, key: str | None = None) -> None:
        self.base = base_url.rstrip("/")
        self.timeout = timeout_s
        self._headers = {"Content-Type": "application/json"}
        if key:
            self._headers["Authorization"] = f"Bearer {key}"
        self._frames: list[Any] | None = None  # what the server's prompt cache starts with
        self._counts: dict[str, int] = {}

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=5) as r:
                return bool(r.status == 200)
        except (OSError, urllib.error.URLError):
            return False

    def count(self, text: str) -> int:
        """How many tokens the model reads ``text`` as."""
        if text not in self._counts:
            req = urllib.request.Request(
                self.base + "/tokenize",
                data=json.dumps({"content": text}).encode(),
                headers=self._headers,
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                self._counts[text] = len(json.loads(r.read())["tokens"])
        return self._counts[text]

    def chat(self, content: list[Any], *, max_tokens: int = 16) -> Reply:
        """Ask one question from scratch: it pays for its whole prompt."""
        return self._post(content, max_tokens, cache=False)

    def chat_shared(self, content: list[Any], *, max_tokens: int = 16) -> Reply:
        """Ask a question whose frames the last one may have shown, without paying for them again.

        ``content`` is the frames and then one text part. The frames go first on their own, from
        scratch when they are new, which leaves the server's prompt cache cut right behind the
        last frame. Without that the cut would fall wherever this question stops sharing words
        with the last one, and the answer's probabilities would depend on what was asked before
        (measured: up to 0.07 in the winning letter's log-probability, enough to flip a tie).
        """
        frames, before = content[:-1], self._frames
        if not frames:
            return self.chat(content, max_tokens=max_tokens)
        self._post(frames, 1, cache=frames == before)
        reply = self._post(content, max_tokens, cache=True)
        self._frames = frames
        return reply

    def _post(self, content: list[Any], max_tokens: int, *, cache: bool) -> Reply:
        self._frames = None
        body = {
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "top_k": 1,
            "max_tokens": max_tokens,
            "seed": 0,
            "cache_prompt": cache,
            "logprobs": True,
            "top_logprobs": 20,
            "stream": False,
        }
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers=self._headers,
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise RuntimeError(f"VLM server error {e.code}: {detail}") from e
        wall = time.perf_counter() - start
        logprobs = (out["choices"][0].get("logprobs") or {}).get("content") or [{}]
        usage = out.get("usage", {})
        timings = out.get("timings", {})
        return Reply(
            text=str(out["choices"][0]["message"].get("content") or ""),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            prompt_ms=timings.get("prompt_ms"),
            predicted_ms=timings.get("predicted_ms"),
            wall_s=wall,
            first={t["token"]: t["logprob"] for t in logprobs[0].get("top_logprobs", [])},
        )


def devices(exe: str, env: dict[str, str]) -> list[str]:
    """The compute devices a llama-server build lists (empty for CPU-only builds)."""
    try:
        out = subprocess.run(
            [exe, "--list-devices"], env=env, capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    lines = (out.stdout + out.stderr).splitlines()
    if "Available devices:" not in [x.strip() for x in lines]:
        return []
    start = [x.strip() for x in lines].index("Available devices:") + 1
    return [x.strip() for x in lines[start:] if x.strip() and x.strip() != "(none)"]


def _candidates() -> list[tuple[str, dict[str, str]]]:
    base = dict(os.environ)
    out = []
    if exe := shutil.which("llama-server"):
        out.append((exe, base))
    bundled = OLLAMA_LIB / "llama-server"
    if bundled.is_file():
        for cuda in sorted(OLLAMA_LIB.glob("cuda_v*"), reverse=True):
            env = dict(base)
            libs = [str(OLLAMA_LIB), str(cuda), base.get("LD_LIBRARY_PATH", "")]
            env["LD_LIBRARY_PATH"] = ":".join(x for x in libs if x)
            if (cuda / "libggml-cuda.so").is_file():
                env["GGML_BACKEND_PATH"] = str(cuda / "libggml-cuda.so")
            out.append((str(bundled), env))
        out.append((str(bundled), dict(base, LD_LIBRARY_PATH=str(OLLAMA_LIB))))
    return out


def binary() -> tuple[str, dict[str, str], list[str]]:
    """The llama-server to run, its environment and the devices it sees.

    ``$MOTUS_LLAMA_SERVER`` wins outright. Otherwise the first candidate that lists a GPU:
    ``llama-server`` on PATH, then Ollama's bundled build with each of its CUDA library sets.
    A CPU-only build is used only when no candidate sees a GPU.
    """
    if exe := os.environ.get("MOTUS_LLAMA_SERVER"):
        env = dict(os.environ)
        return exe, env, devices(exe, env)
    found = _candidates()
    if not found:
        raise FileNotFoundError(
            "no llama-server found: set MOTUS_LLAMA_SERVER, put llama-server on PATH, or pass "
            "--server-url for a running server"
        )
    for exe, env in found:
        if gpus := devices(exe, env):
            return exe, env, gpus
    exe, env = found[0]
    return exe, env, []


def model_files(backend: Backend, models: Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    """The language model, its projector and their lock entries; raises if not downloaded."""
    lock = json.loads(LOCK.read_text()) if LOCK.is_file() else {}
    entries: list[dict[str, Any]] = lock.get(backend.key, [])
    if not entries:
        raise FileNotFoundError(f"{backend.key} is not in {LOCK.name}: fetch it first")
    paths = {e["file"]: models / backend.key / e["file"] for e in entries}
    absent = [str(p) for p in paths.values() if not p.is_file()]
    if absent:
        raise FileNotFoundError(f"{backend.key} not downloaded yet: {absent}")
    proj = next(p for n, p in paths.items() if n.lower().startswith("mmproj"))
    lm = next(p for n, p in paths.items() if not n.lower().startswith("mmproj"))
    return lm, proj, entries


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class Server:
    """A llama-server of our own. Other accounts on the computer can reach its port, so it answers
    only to a key; and they could be quicker to take the port, so it has a name to be known by.
    Both go to it through its environment, which is not theirs to read."""

    backend: Backend
    models: Path
    log: Path
    extra: tuple[str, ...] = ()
    gpu_layers: int = 99
    port: int = 0
    devices: list[str] = field(default_factory=list)
    key: str = field(default_factory=lambda: secrets.token_hex(16), repr=False)
    name: str = field(default_factory=lambda: secrets.token_hex(16), repr=False)
    _proc: subprocess.Popen[bytes] | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def client(self) -> Client:
        return Client(self.url, key=self.key)

    def _ours(self) -> bool:
        """Whether it is this server that answers at the port."""
        asked = urllib.request.Request(
            self.url + "/v1/models", headers={"Authorization": f"Bearer {self.key}"}
        )
        try:
            with urllib.request.urlopen(asked, timeout=5) as r:
                return bool(json.loads(r.read(1 << 20))["data"][0]["id"] == self.name)
        except (OSError, ValueError, LookupError):
            return False

    def command(self) -> tuple[list[str], dict[str, str]]:
        lm, proj, _ = model_files(self.backend, self.models)
        exe, env, self.devices = binary()
        self.port = _free_port()
        # llama-server keeps old prompts in RAM, up to 8 GiB by default. Nothing here goes back
        # to one, and on a 16 GB machine it exhausts the memory. (An environment variable, since
        # builds without that cache would refuse the flag.)
        env = {**env, "LLAMA_ARG_CACHE_RAM": "0"}
        env |= {"LLAMA_API_KEY": self.key, "LLAMA_ARG_ALIAS": self.name}
        cmd = [
            exe,
            "--model", str(lm),
            "--mmproj", str(proj),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--ctx-size", str(self.backend.ctx),
            "--gpu-layers", str(self.gpu_layers),
            "--parallel", "1",
            "--temp", "0",
            *self.backend.args,
            *self.extra,
        ]  # fmt: skip
        return cmd, env

    def __enter__(self) -> Server:
        cmd, env = self.command()
        self.log.parent.mkdir(parents=True, exist_ok=True)
        logf = self.log.open("ab")
        self._proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        client = Client(self.url)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited with {self._proc.returncode}; see {self.log}"
                )
            if client.healthy() and self._ours():
                return self
            time.sleep(1.0)
        self.__exit__(None, None, None)
        raise TimeoutError(f"llama-server not ready after 600 s; see {self.log}")

    def __exit__(self, *exc: object) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        self._proc = None
