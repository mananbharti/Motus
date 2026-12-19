"""Resumable fetching against a local HTTP server that drops connections on purpose."""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import threading
import zipfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bench.data import plan, remote


class _Server(http.server.ThreadingHTTPServer):
    root: Path
    drops: list[int]  # for each large GET in turn: bytes to send before closing early
    ignore_range: bool
    gets: list[tuple[str, int | None]]  # (path, range start or None)


class _Handler(http.server.BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, *args: object) -> None:
        pass

    def _data(self) -> bytes:
        return (self.server.root / self.path.lstrip("/")).read_bytes()

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(self._data())))
        self.end_headers()

    def do_GET(self) -> None:
        data = self._data()
        start, end, status = 0, len(data) - 1, 200
        rng = self.headers.get("Range")
        if rng and not self.server.ignore_range:
            a, b = rng.removeprefix("bytes=").split("-")
            start, end, status = int(a), int(b) if b else len(data) - 1, 206
        body = data[start : end + 1]
        self.server.gets.append((self.path, start if status == 206 else None))
        cut = self.server.drops.pop(0) if self.server.drops and len(body) > 4096 else None
        self.send_response(status)
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        with contextlib.suppress(ConnectionResetError):  # the client gave up on a cut body
            self.wfile.write(body if cut is None else body[:cut])


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[_Server, str]]:
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    srv = _Server(("127.0.0.1", 0), _Handler)
    srv.root, srv.drops, srv.ignore_range, srv.gets = tmp_path / "srv", [], False, []
    srv.root.mkdir()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _payload(n: int, seed: int) -> bytes:
    # Compressible but not trivial, so the deflated member spans many network reads.
    rng = np.random.default_rng(seed)
    return bytes(rng.integers(0, 16, n, dtype=np.uint8))


@pytest.fixture
def archive(server: tuple[_Server, str]) -> dict[str, bytes]:
    srv, _ = server
    files = {"data/a.mp4": _payload(400_000, 1), "data/b.mp4": _payload(300_000, 2)}
    with zipfile.ZipFile(srv.root / "v.zip", "w") as z:
        z.writestr("data/a.mp4", files["data/a.mp4"], compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("data/b.mp4", files["data/b.mp4"], compress_type=zipfile.ZIP_STORED)
    return files


def _members(url: str) -> dict[str, remote.ZipMember]:
    return {m.name: m for m in remote.list_zip(url)}


@pytest.mark.parametrize("name", ["data/a.mp4", "data/b.mp4"])
def test_member_resumes_after_drop(
    server: tuple[_Server, str], archive: dict[str, bytes], tmp_path: Path, name: str
) -> None:
    srv, base = server
    m = _members(f"{base}/v.zip")[name]
    srv.drops = [50_000]
    srv.gets.clear()
    dest = tmp_path / "out" / "x.mp4"

    fetched = remote.extract_member(f"{base}/v.zip", m, dest)

    assert dest.read_bytes() == archive[name]
    assert fetched == m.compress_size  # nothing fetched twice
    assert not list(dest.parent.glob("*.zpart")) and not list(dest.parent.glob("*.part"))
    data_gets = [s for _, s in srv.gets if s is not None and s > m.header_offset + 30]
    assert len(data_gets) == 2 and data_gets[1] - data_gets[0] == 50_000  # resumed, not restarted
    assert remote.extract_member(f"{base}/v.zip", m, dest) == 0  # already complete


def test_corrupt_member_is_discarded(
    server: tuple[_Server, str], archive: dict[str, bytes], tmp_path: Path
) -> None:
    _, base = server
    m = replace(_members(f"{base}/v.zip")["data/a.mp4"], crc=0)
    dest = tmp_path / "x.mp4"
    with pytest.raises(remote.IntegrityError):
        remote.extract_member(f"{base}/v.zip", m, dest)
    assert not dest.exists() and not list(tmp_path.glob("x.mp4.*"))  # next attempt starts clean


def test_server_ignoring_range_is_refused(
    server: tuple[_Server, str], archive: dict[str, bytes], tmp_path: Path
) -> None:
    srv, base = server
    m = _members(f"{base}/v.zip")["data/b.mp4"]  # second member: non-zero offset
    srv.ignore_range = True
    with pytest.raises(OSError, match="Range"):
        remote.extract_member(f"{base}/v.zip", m, tmp_path / "x.mp4")


def test_download_resumes_and_verifies(server: tuple[_Server, str], tmp_path: Path) -> None:
    srv, base = server
    data = _payload(200_000, 3)
    (srv.root / "m.gguf").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    srv.drops = [70_000]
    dest = tmp_path / "m.gguf"

    assert remote.download(f"{base}/m.gguf", dest, sha256=digest, size=len(data)) == len(data)
    assert dest.read_bytes() == data
    assert [s for _, s in srv.gets] == [0, 70_000]
    srv.gets.clear()
    assert remote.download(f"{base}/m.gguf", dest, sha256=digest, size=len(data)) == 0
    assert srv.gets == []

    with pytest.raises(remote.IntegrityError):
        remote.download(f"{base}/m.gguf", tmp_path / "bad.gguf", sha256="0" * 64)
    assert not list(tmp_path.glob("bad.gguf*"))


def test_plan_retries_transient_and_skips_integrity(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    outcomes = {
        "a": [OSError("link down"), RuntimeError("2 videos failed"), None],
        "b": [remote.IntegrityError("sha mismatch")],
        "c": [None],
    }

    def fake(stage: plan.Stage, *args: object) -> None:
        calls.append(stage.name)
        if err := outcomes[stage.name].pop(0):
            raise err

    monkeypatch.setattr(plan, "run_stage", fake)
    monkeypatch.setattr(plan.time, "sleep", lambda s: None)
    stages = [plan.Stage(n, "videos") for n in "abc"]
    assert plan.run(stages, Path("d"), Path("m")) == ["b"]
    assert calls == ["a", "a", "a", "b", "c"]


def test_plan_is_well_formed() -> None:
    assert len(plan.STAGES) == len(plan.PLAN)
    for st in plan.PLAN:
        assert st.kind in {"videos", "subtitles", "model"}
        assert st.kind != "model" or st.model in plan.models.MODELS
        assert st.kind != "videos" or (st.dataset and st.split in {"dev", "test"})
    names = [s.name for s in plan.PLAN]
    # Every dev stage comes before any test stage; the small model before the large one.
    assert max(i for i, n in enumerate(names) if "-dev" in n) < min(
        i for i, n in enumerate(names) if "-test" in n
    )
    assert names.index("qwen3vl-2b") < names.index("qwen3vl-8b")


def test_download_keeps_resuming_while_bytes_flow(
    server: tuple[_Server, str], tmp_path: Path
) -> None:
    srv, base = server
    data = _payload(200_000, 4)
    (srv.root / "m.gguf").write_bytes(data)
    srv.drops = [10_000] * 12  # twice as many drops as retry attempts, each after some bytes
    before = remote.TOTAL.n
    dest = tmp_path / "m.gguf"
    got = remote.download(f"{base}/m.gguf", dest, hashlib.sha256(data).hexdigest(), len(data))
    assert got == len(data) and dest.read_bytes() == data
    assert [s for _, s in srv.gets] == [10_000 * i for i in range(13)]
    assert remote.TOTAL.n - before == len(data)


def test_retry_gives_up_only_on_failures_without_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    count = remote._Counter()
    calls: list[int] = []

    def flaky() -> None:
        calls.append(1)
        if len(calls) <= 10:
            count.n += 5  # some bytes, then the link drops
        raise OSError("link down")

    with pytest.raises(OSError):
        remote.retry(flaky, "x", attempts=6, progress=lambda: count.n)
    assert len(calls) == 16  # 10 drops with headway, then 6 in a row without
    calls.clear()
    with pytest.raises(OSError):
        remote.retry(flaky, "x", attempts=6)  # without a progress count: 6 calls, as before
    assert len(calls) == 6


def test_plan_backoff_resets_after_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    moved = iter([False, False, True, False])
    sleeps: list[float] = []

    def fake(stage: plan.Stage, *args: object) -> None:
        step = next(moved, None)
        if step is None:
            return
        if step:
            remote.TOTAL.n += 1
        raise OSError("link down")

    monkeypatch.setattr(plan, "run_stage", fake)
    monkeypatch.setattr(plan.time, "sleep", sleeps.append)
    assert plan.run([plan.Stage("a", "videos")], Path("d"), Path("m")) == []
    assert sleeps == [30.0, 60.0, 30.0, 60.0]  # doubling, back to 30 s after a moving attempt
