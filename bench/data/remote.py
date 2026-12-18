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
CHUNK = 1 << 20
T = TypeVar("T")


def _request(
    url: str, start: int | None = None, end: int | None = None, method: str = "GET"
) -> urllib.request.Request:
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    return urllib.request.Request(url, headers=headers, method=method)


def retry(fn: Callable[[], T], what: str, attempts: int = 6) -> T:
    """Call ``fn`` with exponential backoff on network errors."""
    for i in range(attempts):
        try:
            return fn()
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
            if i == attempts - 1:
                raise
            wait = min(60.0, 2.0**i)
            log.warning("%s failed (%s); retry %d/%d in %.0fs", what, e, i + 1, attempts - 1, wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def resolve(url: str) -> tuple[str, int]:
    """Follow redirects with a HEAD request; return (final URL, content length)."""

    def go() -> tuple[str, int]:
        with urllib.request.urlopen(_request(url, method="HEAD"), timeout=60) as r:
            return r.url, int(r.headers["Content-Length"])

    return retry(go, f"HEAD {url}")


def read_range(url: str, start: int, length: int) -> bytes:
    def go() -> bytes:
        with urllib.request.urlopen(_request(url, start, start + length - 1), timeout=120) as r:
            data: bytes = r.read()
        if len(data) != length:
            raise OSError(f"short read: wanted {length} bytes, got {len(data)}")
        return data

    return retry(go, f"range {start}+{length}")


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, fetched in cached 256 KiB blocks."""

    BLOCK = 256 * 1024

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


def extract_member(zip_url: str, m: ZipMember, dest: Path) -> int:
    """Stream one zip member to ``dest``; resumes stored members. Returns bytes fetched."""
    if dest.exists() and dest.stat().st_size == m.file_size:
        return 0
    if m.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"{m.name}: unsupported compression type {m.compress_type}")
    url, _ = resolve(zip_url)
    header = read_range(url, m.header_offset, 30)
    sig, *_, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", header)
    if sig != 0x04034B50:
        raise ValueError(f"{m.name}: bad local header signature {sig:#x}")
    data_start = m.header_offset + 30 + name_len + extra_len
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)

    have = part.stat().st_size if part.exists() else 0
    if m.compress_type != zipfile.ZIP_STORED or have > m.file_size:
        have = 0  # deflated members restart from zero
    crc = _crc_of_file(part) if have else 0
    fetched = 0

    def stream() -> None:
        nonlocal crc, have, fetched
        if have >= m.compress_size:
            return
        inflater = zlib.decompressobj(-15) if m.compress_type == zipfile.ZIP_DEFLATED else None
        req = _request(url, data_start + have, data_start + m.compress_size - 1)
        with urllib.request.urlopen(req, timeout=120) as r, part.open("ab" if have else "wb") as f:
            while block := r.read(CHUNK):
                fetched += len(block)
                out = inflater.decompress(block) if inflater else block
                f.write(out)
                crc = zlib.crc32(out, crc)
                if inflater is None:
                    have += len(block)
            if inflater is not None:
                tail = inflater.flush()
                f.write(tail)
                crc = zlib.crc32(tail, crc)
                have = m.compress_size

    def attempt() -> None:
        nonlocal crc, have
        try:
            stream()
        except Exception:
            if m.compress_type == zipfile.ZIP_STORED and part.exists():
                have = part.stat().st_size  # resume from what reached the disk
                crc = _crc_of_file(part)
            else:
                have, crc = 0, 0
            raise

    retry(attempt, f"extract {m.name}")
    size = part.stat().st_size
    if size != m.file_size or (crc & 0xFFFFFFFF) != m.crc:
        part.unlink(missing_ok=True)
        raise OSError(
            f"{m.name}: integrity check failed (size {size}/{m.file_size}, "
            f"crc {crc & 0xFFFFFFFF:#x}/{m.crc:#x})"
        )
    part.rename(dest)
    return fetched


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, sha256: str | None = None, size: int | None = None) -> int:
    """Resumable download of one file, verified by size and SHA-256 when given."""
    if (
        dest.exists()
        and (size is None or dest.stat().st_size == size)
        and (sha256 is None or sha256_of(dest) == sha256)
    ):
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    fetched = 0

    def attempt() -> None:
        nonlocal fetched
        have = part.stat().st_size if part.exists() else 0
        final_url, total = resolve(url)
        if have >= total:
            return
        with (
            urllib.request.urlopen(_request(final_url, have if have else None), timeout=120) as r,
            part.open("ab" if have else "wb") as f,
        ):
            while block := r.read(CHUNK):
                f.write(block)
                fetched += len(block)

    retry(attempt, f"download {dest.name}")
    if size is not None and part.stat().st_size != size:
        raise OSError(f"{dest.name}: size {part.stat().st_size} != expected {size}")
    if sha256 is not None and (got := sha256_of(part)) != sha256:
        part.unlink(missing_ok=True)
        raise OSError(f"{dest.name}: sha256 {got} != expected {sha256}")
    part.rename(dest)
    return fetched
