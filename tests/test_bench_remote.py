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
    more: bytes  # sent after what was asked for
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
        body += self.server.more if status == 206 else b""
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        # the client gave up on a cut body, or had enough
        with contextlib.suppress(ConnectionResetError, BrokenPipeError):
            self.wfile.write(body if cut is None else body[:cut])


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[_Server, str]]:
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    srv = _Server(("127.0.0.1", 0), _Handler)
    srv.root, srv.drops, srv.ignore_range, srv.gets = tmp_path / "srv", [], False, []
    srv.more = b""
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


@pytest.mark.parametrize("name", ["data/a.mp4", "data/b.mp4"])
def test_no_more_is_taken_than_was_asked_for(
    server: tuple[_Server, str], archive: dict[str, bytes], tmp_path: Path, name: str
) -> None:
    srv, base = server
    m, dest = _members(f"{base}/v.zip")[name], tmp_path / "x.mp4"
    srv.more = b"\0" * 5_000_000
    assert remote.read_range(f"{base}/v.zip", 0, 4) == b"PK\3\4"
    assert remote.extract_member(f"{base}/v.zip", m, dest) == m.compress_size
    assert dest.read_bytes() == archive[name]


def test_a_member_that_unpacks_to_more_than_it_says(
    server: tuple[_Server, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv, base = server
    with zipfile.ZipFile(srv.root / "v.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a.mp4", bytes(40 << 20))
    m = replace(_members(f"{base}/v.zip")["a.mp4"], file_size=1000)
    written: list[int] = []
    crc32 = remote.zlib.crc32
    monkeypatch.setattr(
        remote.zlib, "crc32", lambda data, crc=0: written.append(len(data)) or crc32(data, crc)
    )
    with pytest.raises(remote.IntegrityError):
        remote.extract_member(f"{base}/v.zip", m, tmp_path / "a.mp4")
    assert sum(written) <= 2 * remote.CHUNK
    assert not list(tmp_path.glob("a.mp4*"))


def test_a_member_is_the_one_we_know(
    server: tuple[_Server, str], archive: dict[str, bytes], tmp_path: Path
) -> None:
    _, base = server
    m, dest = _members(f"{base}/v.zip")["data/a.mp4"], tmp_path / "x.mp4"
    with pytest.raises(remote.IntegrityError, match="sha256"):
        remote.extract_member(f"{base}/v.zip", m, dest, sha256="0" * 64)
    assert not list(tmp_path.glob("x.mp4*"))
    digest = hashlib.sha256(archive[m.name]).hexdigest()
    remote.extract_member(f"{base}/v.zip", m, dest, sha256=digest)
    assert dest.read_bytes() == archive[m.name]


def test_a_list_of_members_has_a_size(
    server: tuple[_Server, str], archive: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, base = server
    monkeypatch.setattr(remote.RangeFile, "MOST", 20)
    with pytest.raises(remote.IntegrityError, match="list of members"):
        remote.list_zip(f"{base}/v.zip")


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
        assert st.kind in {"videos", "subtitles", "model", "wheels"}
        assert st.kind != "model" or st.model in plan.models.MODELS
        assert st.kind != "wheels" or st.extra
        assert st.kind != "videos" or (st.dataset and st.split in {"dev", "test"})
    names = [s.name for s in plan.PLAN]
    # Every dev stage comes before any test stage; the small model before the large one.
    assert max(i for i, n in enumerate(names) if "-dev" in n) < min(
        i for i, n in enumerate(names) if "-test" in n
    )
    assert names.index("qwen3vl-2b") < names.index("qwen3vl-8b")
    assert names.index("asr-wheels") < names.index("whisper-base")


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


def test_git_blob_sha1_matches_git(tmp_path: Path) -> None:
    empty, hello = tmp_path / "e", tmp_path / "h"
    empty.write_bytes(b"")
    hello.write_bytes(b"hello\n")
    assert remote.git_blob_sha1(empty) == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert remote.git_blob_sha1(hello) == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_download_checks_git_blob_ids(server: tuple[_Server, str], tmp_path: Path) -> None:
    srv, base = server
    (srv.root / "vocabulary.txt").write_bytes(b"hello\n")
    good = "ce013625030ba8dba906f756967f9e9ca394464a"
    dest = tmp_path / "vocabulary.txt"
    assert remote.download(f"{base}/vocabulary.txt", dest, size=6, git_sha1=good) == 6
    assert remote.download(f"{base}/vocabulary.txt", dest, size=6, git_sha1=good) == 0
    with pytest.raises(remote.IntegrityError):
        remote.download(f"{base}/vocabulary.txt", tmp_path / "bad.txt", git_sha1="0" * 40)
    assert not list(tmp_path.glob("bad.txt*"))


def _lock(tmp_path: Path, base: str = "https://x") -> Path:
    from packaging.tags import sys_tags

    best = next(iter(sys_tags()))  # this interpreter's most preferred tag
    specific = f"{best.interpreter}-{best.abi}-{best.platform}"

    def pkg(name: str, version: str, wheels: list[str], extra: str = "") -> str:
        files = ", ".join(
            f'{{ url = "{base}/{name}-{version}-{tag}.whl", hash = "sha256:{name}{tag}", '
            "size = 7 }"
            for tag in wheels
        )
        return (
            f'[[package]]\nname = "{name}"\nversion = "{version}"\n'
            f'source = {{ registry = "https://pypi.org/simple" }}\n{extra}wheels = [{files}]\n\n'
        )

    reg = 'source = { registry = "https://pypi.org/simple" }'
    text = (
        'version = 1\nrequires-python = ">=3.10"\n\n'
        '[[package]]\nname = "proj"\nversion = "0.1"\nsource = { editable = "." }\n'
        'dependencies = [{ name = "base" }]\n\n'
        '[package.optional-dependencies]\nasr = [{ name = "alpha" }]\n\n'
        + pkg(
            "alpha",
            "1.0",
            ["py3-none-any", specific, "cp27-cp27mu-linux_i686"],
            "dependencies = [\n"
            f'  {{ name = "beta", version = "2.0", {reg}, marker = "python_version >= \'3\'" }},\n'
            f'  {{ name = "beta", version = "1.0", {reg}, marker = "python_version < \'3\'" }},\n'
            '  { name = "winonly", marker = "sys_platform == \'no-such-platform\'" },\n'
            '  { name = "gamma", extra = ["fast"] },\n'
            '  { name = "have" },\n]\n',
        )
        + pkg("beta", "1.0", ["py2-none-any"])
        + pkg("beta", "2.0", ["cp27-cp27mu-linux_i686", "py3-none-any"])
        + pkg("gamma", "3.0", ["py3-none-any"])
        + '[package.optional-dependencies]\nfast = [{ name = "delta" }]\n\n'
        + pkg("delta", "4.0", ["py3-none-any"])
        + pkg("have", "5.0", ["py3-none-any"], 'dependencies = [{ name = "epsilon" }]\n')
        + pkg("epsilon", "6.0", ["py3-none-any"])
        + pkg("winonly", "7.0", ["py3-none-any"])
        + pkg("base", "8.0", ["py3-none-any"])
    )
    path = tmp_path / "uv.lock"
    path.write_text(text)
    return path


def test_wheels_follow_the_lock_for_this_interpreter(tmp_path: Path) -> None:
    from packaging.tags import sys_tags

    from bench.data import wheels

    lock = _lock(tmp_path)
    got = wheels.wheels_for_extra("asr", lock, installed={"have": "5.0", "epsilon": "5.9"})
    assert [(w.name, w.version) for w in got] == [
        ("alpha", "1.0"),  # the extra's own dependency
        ("beta", "2.0"),  # of two pinned versions, the one whose marker holds
        ("gamma", "3.0"),
        ("delta", "4.0"),  # pulled in by gamma's "fast" extra
        ("epsilon", "6.0"),  # installed, but not at the pinned version
    ]  # not: winonly (marker), have (installed as pinned), base (not in the extra)
    best = next(iter(sys_tags()))
    assert got[0].filename == f"alpha-1.0-{best.interpreter}-{best.abi}-{best.platform}.whl"
    assert got[1].filename == "beta-2.0-py3-none-any.whl" and got[1].size == 7
    with pytest.raises(ValueError, match="no extra"):
        wheels.wheels_for_extra("gpu", lock, installed={})


def test_wheels_refuse_a_package_with_no_usable_wheel(tmp_path: Path) -> None:
    from bench.data import wheels

    lock = _lock(tmp_path)
    text = lock.read_text().replace(
        'name = "delta"\nversion = "4.0"', 'name = "delta"\nversion = "4.0"\n# only py2'
    )
    text = text.replace("delta-4.0-py3-none-any.whl", "delta-4.0-py2-none-any.whl")
    lock.write_text(text)
    with pytest.raises(ValueError, match=r"delta 4\.0: uv\.lock has no wheel"):
        wheels.wheels_for_extra("asr", lock, installed={})


def test_fetch_wheels_downloads_and_verifies(server: tuple[_Server, str], tmp_path: Path) -> None:
    from bench.data import wheels

    srv, base = server
    data = _payload(5_000, 5)
    (srv.root / "solo-1.0-py3-none-any.whl").write_bytes(data)
    lock = tmp_path / "uv.lock"
    lock.write_text(
        'version = 1\n\n[[package]]\nname = "proj"\nversion = "0.1"\n'
        'source = { editable = "." }\n\n'
        '[package.optional-dependencies]\nasr = [{ name = "solo" }]\n\n'
        '[[package]]\nname = "solo"\nversion = "1.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
        f'wheels = [{{ url = "{base}/solo-1.0-py3-none-any.whl", '
        f'hash = "sha256:{hashlib.sha256(data).hexdigest()}", size = {len(data)} }}]\n'
    )
    (path,) = wheels.fetch_wheels("asr", tmp_path / "wheels", lock)
    assert path.read_bytes() == data and path.name == "solo-1.0-py3-none-any.whl"
