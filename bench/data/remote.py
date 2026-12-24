"""HTTP helpers: resumable downloads and single-member extraction from remote zip files.

Benchmark datasets on Hugging Face ship videos inside multi-gigabyte zip archives. Reading the
zip's central directory with a few range requests, then streaming only the bytes of the members
we need, avoids downloading whole archives. Every extracted member is checked against the CRC32
and size recorded in the archive, and every downloaded file can be checked against a SHA-256.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import logging
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

log = logging.getLogger("bench.data")

USER_AGENT = "motus-bench/0.1"
CHUNK = 1 << 20  # local file I/O
NET_CHUNK = 64 * 1024  # network reads: a dropped link loses at most this much
TIMEOUT = 60.0  # seconds without a byte before a connection counts as stalled
T = TypeVar("T")


class IntegrityError(ValueError):
    """Fetched bytes failed a size, CRC-32 or SHA-256 check. Not retried automatically: on a
    metered link a silent re-download loop would be expensive."""


def _request(
    url: str, start: int | None = None, end: int | None = None, method: str = "GET"
) -> urllib.request.Request:
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    return urllib.request.Request(url, headers=headers, method=method)


def retry(
    fn: Callable[[], T], what: str, attempts: int = 6, progress: Callable[[], int] | None = None
) -> T:
    """Call ``fn`` with exponential backoff on network errors.

    With ``progress`` (a count of bytes fetched), a failure after the count moved does not count
    toward ``attempts``: ``fn`` is resumed a second later. Only ``attempts`` failures in a row
    with no byte fetched give up, so a long download over a link that drops every few minutes
    keeps going for as long as each connection makes headway.
    """
    misses = 0
    mark = progress() if progress is not None else 0
    while True:
        try:
            return fn()
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
            if progress is not None and (now := progress()) > mark:
                log.warning("%s dropped (%s) after %d new bytes; resuming", what, e, now - mark)
                mark, misses = now, 0
                time.sleep(1.0)
                continue
            misses += 1
            if misses >= attempts:
                raise
            wait = min(60.0, 2.0 ** (misses - 1))
            log.warning("%s failed (%s); retry %d/%d in %.0fs", what, e, misses, attempts - 1, wait)
            time.sleep(wait)


def resolve(url: str) -> tuple[str, int]:
    """Follow redirects with a HEAD request; return (final URL, content length)."""

    def go() -> tuple[str, int]:
        with urllib.request.urlopen(_request(url, method="HEAD"), timeout=TIMEOUT) as r:
            return r.url, int(r.headers["Content-Length"])

    return retry(go, f"HEAD {url}")


def _open(url: str, start: int | None = None, end: int | None = None) -> http.client.HTTPResponse:
    """Open ``url``, insisting on a 206 reply when a non-zero range start was asked for."""
    r: http.client.HTTPResponse = urllib.request.urlopen(_request(url, start, end), timeout=TIMEOUT)
    if start and r.status != 206:
        r.close()
        raise OSError(f"server ignored the Range header (HTTP {r.status})")
    return r


@dataclass
class _Counter:
    n: int = 0


TOTAL = _Counter()  # every byte any fetch in this process wrote: lets a caller see headway


def _append_range(part: Path, url: str, offset: int, total: int, fetched: _Counter) -> None:
    """Append to ``part`` until it holds bytes ``[offset, offset + total)`` of ``url``.

    Resumes from the current length of ``part`` and adds every byte written to ``fetched``, even
    when the connection drops. Raises ``OSError`` if it ends early, so the caller's retry
    resumes from there.
    """
    have = part.stat().st_size if part.exists() else 0
    if have > total:
        part.unlink()
        have = 0
    if have == total:
        return
    with _open(url, offset + have, offset + total - 1) as r, part.open("ab") as f:
        # no more than was asked for, whatever the server sends
        while have < total and (block := r.read(min(NET_CHUNK, total - have))):
            f.write(block)
            have += len(block)
            fetched.n += len(block)
            TOTAL.n += len(block)
    if have != total:
        raise OSError(f"connection closed at {have} of {total} bytes")


def read_range(url: str, start: int, length: int) -> bytes:
    def go() -> bytes:
        with _open(url, start, start + length - 1) as r:
            data: bytes = r.read(length)
        if len(data) != length:
            raise OSError(f"short read: wanted {length} bytes, got {len(data)}")
        return data

    return retry(go, f"range {start}+{length}")


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, fetched in cached 64 KiB blocks."""

    BLOCK = 64 * 1024
    MOST = 64 << 20  # in one read: the list of an archive with half a million members

    def __init__(self, url: str) -> None:
        super().__init__()
        self.url, self.size = resolve(url)
        self.pos = 0
        self._blocks: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _block(self, b: int) -> bytes:
        if b not in self._blocks:
            start = b * self.BLOCK
            self._blocks[b] = read_range(self.url, start, min(self.BLOCK, self.size - start))
        return self._blocks[b]

    def read(self, n: int | None = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n > self.MOST:
            raise IntegrityError(f"{self.url}: a list of members of {n} bytes")
        out = bytearray()
        while n > 0 and self.pos < self.size:
            block = self._block(self.pos // self.BLOCK)
            off = self.pos % self.BLOCK
            piece = block[off : off + n]
            out += piece
            self.pos += len(piece)
            n -= len(piece)
        return bytes(out)


@dataclass(frozen=True)
class ZipMember:
    """What is needed to extract one member without the rest of the archive."""

    archive: str
    name: str
    header_offset: int
    compress_size: int
    file_size: int
    compress_type: int
    crc: int

    def to_json(self) -> dict[str, object]:
        return self.__dict__.copy()


def list_zip(url: str) -> list[ZipMember]:
    """Read a remote zip's central directory (a handful of range requests)."""
    with zipfile.ZipFile(RangeFile(url)) as z:
        return [
            ZipMember(
                url.rsplit("/", 1)[-1],
                i.filename,
                i.header_offset,
                i.compress_size,
                i.file_size,
                i.compress_type,
                i.CRC,
            )
            for i in z.infolist()
            if not i.is_dir()
        ]


def _crc_of_file(path: Path) -> int:
    crc = 0
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            crc = zlib.crc32(block, crc)
    return crc


def _data_start(url: str, m: ZipMember) -> int:
    header = read_range(url, m.header_offset, 30)
    sig, *_, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", header)
    if sig != 0x04034B50:
        raise OSError(f"{m.name}: bad local header signature {sig:#x}")
    return int(m.header_offset + 30 + name_len + extra_len)


def _finish_member(raw: Path, m: ZipMember, dest: Path, sha256: str | None = None) -> None:
    """Inflate (or adopt) the member's raw bytes locally, verifying size, CRC-32 and SHA-256."""
    crc, size = 0, 0
    if m.compress_type == zipfile.ZIP_STORED:
        crc, size = _crc_of_file(raw), raw.stat().st_size
        out = raw
    else:
        out = dest.with_name(dest.name + ".part")
        inflater = zlib.decompressobj(-15)
        with raw.open("rb") as src, out.open("wb") as f:
            # a megabyte at a time and no further than the size that the archive names
            while size <= m.file_size and (block := inflater.unconsumed_tail or src.read(CHUNK)):
                data = inflater.decompress(block, CHUNK)
                f.write(data)
                crc, size = zlib.crc32(data, crc), size + len(data)
            if size <= m.file_size:
                data = inflater.flush()
                f.write(data)
                crc, size = zlib.crc32(data, crc), size + len(data)
    if size != m.file_size or crc != m.crc:
        out.unlink(missing_ok=True)
        raw.unlink(missing_ok=True)
        raise IntegrityError(
            f"{m.name}: integrity check failed (size {size}/{m.file_size}, "
            f"crc {crc:#010x}/{m.crc:#010x}); partial data discarded"
        )
    if sha256 is not None and (got := sha256_of(out)) != sha256:
        out.unlink(missing_ok=True)
        raw.unlink(missing_ok=True)
        raise IntegrityError(f"{m.name}: sha256 {got} != expected {sha256}; discarded")
    out.rename(dest)
    raw.unlink(missing_ok=True)


def extract_member(zip_url: str, m: ZipMember, dest: Path, sha256: str | None = None) -> int:
    """Fetch one zip member into ``dest``, verified by size and CRC-32, and by SHA-256 when it is
    given. Returns bytes fetched.

    The member's compressed bytes go to ``<dest>.zpart`` with byte-range resume, so a dropped
    connection costs at most one network read, deflated members included; inflation and the
    integrity check then run locally.
    """
    if dest.exists() and dest.stat().st_size == m.file_size:
        return 0
    if m.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"{m.name}: unsupported compression type {m.compress_type}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = dest.with_name(dest.name + ".zpart")
    fetched = _Counter()

    def attempt() -> None:
        url, _ = resolve(zip_url)  # signed CDN URLs expire: resolve again on every attempt
        _append_range(raw, url, _data_start(url, m), m.compress_size, fetched)

    retry(attempt, f"fetch {m.name}", progress=lambda: fetched.n)
    _finish_member(raw, m, dest, sha256)
    return fetched.n


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """The id git gives the file's contents (SHA-1 of ``blob <size>\0`` and the bytes); the
    Hugging Face Hub reports it for files kept in plain git rather than LFS."""
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def download(
    url: str,
    dest: Path,
    sha256: str | None = None,
    size: int | None = None,
    git_sha1: str | None = None,
) -> int:
    """Resumable download of one file, verified by size, SHA-256 and git blob id when given."""

    def good(path: Path) -> bool:
        return (
            (size is None or path.stat().st_size == size)
            and (sha256 is None or sha256_of(path) == sha256)
            and (git_sha1 is None or git_blob_sha1(path) == git_sha1)
        )

    if dest.exists() and good(dest):
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    fetched = _Counter()

    def attempt() -> None:
        final_url, total = resolve(url)
        if size is not None and total != size:
            raise IntegrityError(f"{dest.name}: server reports {total} bytes, expected {size}")
        _append_range(part, final_url, 0, total, fetched)

    retry(attempt, f"download {dest.name}", progress=lambda: fetched.n)
    if sha256 is not None and (got := sha256_of(part)) != sha256:
        part.unlink(missing_ok=True)
        raise IntegrityError(f"{dest.name}: sha256 {got} != expected {sha256}; file discarded")
    if git_sha1 is not None and (got := git_blob_sha1(part)) != git_sha1:
        part.unlink(missing_ok=True)
        raise IntegrityError(f"{dest.name}: git blob {got} != expected {git_sha1}; discarded")
    part.rename(dest)
    return fetched.n
