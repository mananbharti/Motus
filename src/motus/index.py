"""Index and cache: analyse a video once, then answer many questions from disk.

    <cache>/<video_id>/index.json    facts, change points, transcript, timings, notes
    <cache>/<video_id>/signals.npz   per-frame arrays: time, novelty, spatial detail, keyframe,
                                     hidden, packet size
    <cache>/<video_id>/thumbs.npz    the thumbnails looked at so far
    <cache>/<video_id>/frames/       extracted frames, written on first request

``video_id`` hashes the file's size, its first and last MiB and 16 samples between them, so that
identifying a multi-gigabyte file reads about 3 MB. A file that was moved or renamed keeps its
index. An index is made anew when the file was changed since, by its time of change, since a
small change can miss all the samples, or when another ``INDEX_VERSION`` wrote it. A "full" index
(motion vectors) also serves "fast" requests; not the other way round.

For the cache's location see :mod:`motus.cache`.
"""

from __future__ import annotations

import filecmp
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
import zlib
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from motus import __version__, errors
from motus import asr as speech
from motus.allocator import Allocation, AllocatorConfig, Frame
from motus.audio import ChangePoint, clearest_first, dedupe
from motus.cache import cache_root, private_folder
from motus.fetch import forget
from motus.frames import WORKERS, ExtractedFrame, extract, extract_each
from motus.looks import Looks, at, commonness, read_looks
from motus.packets import VideoPackets, read_tier0
from motus.pipeline import Detail, analyse, choose
from motus.scout import SIDE as LOOK_SIDE
from motus.scout import Scout, ahead
from motus.shares import Shares
from motus.transcript import Transcript, load_transcript, semantic_shifts

INDEX_VERSION = 2  # 2: per-frame spatial detail in signals.npz
HEAD = TAIL = 1 << 20
SAMPLE = 64 << 10
SAMPLES = 16
CLOCK_S = 2.0  # file systems keep times to within this
CHANGES = 8  # listed for each segment of the overview
# what reading a file raises that was cut off, by a power failure for instance
DAMAGED = (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error)
_ID = re.compile(r"[0-9a-f]{16}")

F64 = npt.NDArray[np.float64]
BOOL = npt.NDArray[np.bool_]
I64 = npt.NDArray[np.int64]
U8 = npt.NDArray[np.uint8]


def video_id(path: Path) -> str:
    size = path.stat().st_size
    h = hashlib.sha256(f"motus:{size}:".encode())
    with path.open("rb") as f:
        if size <= HEAD + TAIL + SAMPLES * SAMPLE:
            h.update(f.read())
        else:
            span = size - TAIL - SAMPLE - HEAD
            spots = [(0, HEAD)]
            spots += [(HEAD + k * span // (SAMPLES - 1), SAMPLE) for k in range(SAMPLES)]
            spots.append((size - TAIL, TAIL))
            for offset, n in spots:
                f.seek(offset)
                h.update(f.read(n))
    return h.hexdigest()[:16]


def _points(rows: list[list[Any]]) -> list[ChangePoint]:
    return [ChangePoint(float(t), str(kind), float(s)) for t, kind, s in rows]


def _rows(points: list[ChangePoint]) -> list[list[Any]]:
    return [[round(c.t, 3), c.kind, c.strength] for c in points]


@dataclass
class VideoIndex:
    video_id: str
    root: Path
    meta: dict[str, Any]
    t: F64
    novelty: F64
    spatial: F64
    key: BOOL
    hidden: BOOL
    transcript: Transcript | None
    bytes: F64 | None = None  # packet sizes; None in indexes made before they were kept
    thumbs_s: float = 0.0  # spent on thumbnails since the video was indexed, in any session

    @property
    def source(self) -> Path:
        return Path(self.meta["source"]["path"])

    @property
    def duration_s(self) -> float:
        return float(self.meta["media"]["duration_s"])

    @property
    def detail(self) -> str:
        return str(self.meta["detail"])

    @property
    def long_side(self) -> int:
        v = self.meta["media"]["video"]
        return max(int(v["width"]), int(v["height"]))

    @property
    def audio_points(self) -> list[ChangePoint]:
        audio = self.meta.get("audio")
        return _points(audio["change_points"]) if audio else []

    @property
    def semantic_points(self) -> list[ChangePoint]:
        return _points(self.meta.get("semantic_shifts", []))

    @property
    def change_points(self) -> list[ChangePoint]:
        return dedupe(self.audio_points + self.semantic_points, AllocatorConfig().merge_s)

    @property
    def size(self) -> tuple[int, int]:
        v = self.meta["media"]["video"]
        return int(v["width"]), int(v["height"])

    def allocate(
        self,
        budget: int,
        *,
        t0: float | None = None,
        t1: float | None = None,
        query: str | None = None,
        query_weight: float = 1.0,
        max_side: int | None = None,
        use_audio: bool = True,
        use_transcript: bool = True,
        config: AllocatorConfig = AllocatorConfig(),
        shares: Shares | None = None,
        scout: Scout | None = None,
        seen: Sequence[float] = (),
        notes: list[str] | None = None,
    ) -> Allocation:
        """Choose ``budget`` frames. ``use_audio`` / ``use_transcript`` switch those signals off
        (sound change points; subtitles for semantic change points and the query)."""
        if max_side is not None:
            small, mid, large = (min(x, max_side) for x in config.tiers)
            config = replace(config, tiers=(small, mid, large))
        points = (self.audio_points if use_audio else []) + (
            self.semantic_points if use_transcript else []
        )
        return choose(
            self.t,
            self.novelty,
            budget,
            keyframe=self.key,
            hidden=self.hidden,
            change_points=dedupe(points, config.merge_s),
            transcript=self.transcript if use_transcript else None,
            source_long_side=self.long_side,
            spatial=self.spatial,
            query=query,
            query_weight=query_weight,
            t0=t0,
            t1=t1,
            config=config,
            shares=shares,
            common=self.commonness() if shares is not None and shares.rare > 0 else None,
            scout=scout,
            size=self.packet_bytes() if scout is not None else None,
            look=self.thumbnails,
            seen=seen,
            notes=notes,
        )

    def _video(self) -> Path:
        if not self.source.is_file():
            raise errors.source_missing(str(self.source), self.video_id)
        if not self.describes(self.source):
            raise errors.source_changed(str(self.source), self.video_id)
        return self.source

    def describes(self, video: Path) -> bool:
        """Whether ``video``, which has this index's id, is as it was when it was indexed."""
        return abs(video.stat().st_mtime - float(self.meta["source"]["mtime"])) <= CLOCK_S

    def packet_bytes(self) -> F64:
        """The size of every frame's packet."""
        if self.bytes is None:
            self.bytes = read_tier0(self._video(), audio=False).video.size.astype(np.float64)
            _save(self)
        return self.bytes

    def thumbnails(self, frames: I64) -> U8:
        """Thumbnails of these frames (indices, ascending). Each is decoded once and then kept
        next to the index."""
        out, self.thumbs_s = _thumbnails(self.root, self._video, self.t, frames)
        return out

    def looks(self) -> Looks:
        """Thumbnails of the keyframes, read on first use and kept next to the index."""
        f = self.root / "looks.npz"
        if f.is_file():
            try:
                with np.load(f) as z:
                    return Looks(z["t"], z["thumbs"], float(z["seconds"]))
            except DAMAGED:
                pass  # read them again
        looks = read_looks(self._video(), self.t[self.key & ~self.hidden])
        private_folder(self.root)
        _save_arrays(f, t=looks.t, thumbs=looks.thumbs, seconds=np.array(looks.elapsed_s))
        return looks

    def commonness(self) -> F64 | None:
        """For every frame, the share of the video that looks like it (:mod:`motus.looks`);
        None for a video without keyframes."""
        looks = self.looks()
        if looks.t.size == 0:
            return None
        return at(looks, commonness(looks, self.duration_s), self.t)

    def frame_files(
        self, frames: list[Frame], workers: int = WORKERS, quality: int = 85
    ) -> list[Path]:
        """JPEG files for ``frames``, extracting only those not cached yet."""
        folder = self.root / "frames"
        paths = [folder / f"{round(f.t * 1000):010d}_{f.tier}.jpg" for f in frames]
        todo = [(f, p) for f, p in zip(frames, paths, strict=True) if not p.exists()]
        if todo:
            video = self._video()
            private_folder(folder)

            def keep(k: int, image: ExtractedFrame) -> None:
                _write_atomic(todo[k][1], image.encode("JPEG", quality=quality))

            extract_each(video, [(f.t, f.tier) for f, _ in todo], keep, workers=workers)
        return paths

    def summary(self) -> dict[str, Any]:
        m = self.meta
        return {
            "video_id": self.video_id,
            "path": str(self.source),
            "duration_s": round(self.duration_s, 3),
            "detail": self.detail,
            "created": m["created"],
        }

    def overview(self, rows: int | None = None) -> dict[str, Any]:
        """The text layer: what the video holds, without pixels."""
        m = self.meta
        video = m["media"]["video"]
        n = rows if rows is not None else int(min(16, max(4, round(self.duration_s / 20))))
        alloc = self.allocate(n)
        total = sum(s.mass for s in alloc.segments) or 1.0
        points = self.change_points
        table = []
        for s in alloc.segments:
            changes = [c for c in points if s.t0 <= c.t <= s.t1 + 1e-6]
            shown = sorted(clearest_first(changes)[:CHANGES], key=lambda c: c.t)
            row: dict[str, Any] = {
                "t0": round(s.t0, 2),
                "t1": round(s.t1, 2),
                "activity_share": round(s.mass / total, 3),
                "changes": [[round(c.t, 2), c.kind] for c in shown],
            }
            if len(changes) > CHANGES:
                row["more_changes"] = len(changes) - CHANGES
            if self.transcript is not None:
                text = self.transcript.text(s.t0, s.t1 + 1e-6)
                row["speech"] = text if len(text) <= 240 else text[:237].rsplit(" ", 1)[0] + "..."
            table.append(row)
        peaks: list[float] = []
        for i in np.argsort(-self.novelty, kind="stable"):
            if not self.hidden[i] and all(abs(self.t[i] - p) >= 5.0 for p in peaks):
                peaks.append(float(self.t[i]))
                if len(peaks) == 5:
                    break
        audio = m.get("audio")
        tr = self.transcript
        return {
            "video_id": self.video_id,
            "duration_s": round(self.duration_s, 2),
            "video": f"{video['width']}x{video['height']} {video['codec']} {video['fps']:.3g} fps",
            "signals": f"tier {m['signals']['tier']} ({self.detail})",
            "audio": None
            if audio is None
            else f"{audio['codec']}, sound {audio['active_fraction']:.0%} of the time",
            "transcript": None
            if tr is None
            else {
                "source": tr.source,
                "origin": tr.origin,
                "cues": len(tr.cues),
                "language": tr.language,
            },
            "segments": table,
            "novelty_peaks_s": sorted(round(p, 2) for p in peaks),
            "notes": m.get("notes", []),
        }


def _thumbnails(
    root: Path, video: Callable[[], Path], t: F64, frames: I64, *, timed: bool = True
) -> tuple[U8, float]:
    """See :meth:`VideoIndex.thumbnails`. Also the seconds spent on thumbnails of this video so
    far, leaving out calls that are not ``timed``."""
    f, spent = root / "thumbs.npz", 0.0
    have, thumbs = np.zeros(0, dtype=np.int64), np.zeros((0, 1, 1, 3), dtype=np.uint8)
    if f.is_file():
        try:
            with np.load(f) as z:
                have, thumbs, spent = z["frame"], z["thumbs"], float(z["seconds"])
        except DAMAGED:
            pass  # read them again
    missing = np.setdiff1d(frames, have)
    if missing.size:
        start = time.perf_counter()
        got = extract(video(), [(float(t[k]), LOOK_SIDE) for k in missing])
        new = np.stack([np.asarray(g.image) for g in got])
        thumbs = np.concatenate([thumbs, new]) if have.size else new
        have = np.concatenate([have, missing])
        order = np.argsort(have)
        have, thumbs = have[order], thumbs[order]
        if timed:
            spent += time.perf_counter() - start
        private_folder(root)
        _save_arrays(f, frame=have, thumbs=thumbs, seconds=np.array(spent))
    return thumbs[np.searchsorted(have, frames)], spent


def _write_atomic(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _load(root: Path, video: str) -> VideoIndex | None:
    meta_path, arrays_path = root / "index.json", root / "signals.npz"
    if not (meta_path.is_file() and arrays_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text())
        if meta.get("index_version") != INDEX_VERSION:
            return None
        with np.load(arrays_path) as z:
            t, nov, sp = z["t"], z["novelty"], z["spatial"]
            key, hidden = z["key"], z["hidden"]
            size = z["bytes"] if "bytes" in z.files else None
    except DAMAGED:
        return None  # make it anew
    tr = meta.get("transcript")
    transcript = Transcript.from_json(tr) if tr else None
    return VideoIndex(video, root, meta, t, nov, sp, key, hidden, transcript, size)


def _save_arrays(path: Path, **arrays: npt.NDArray[Any]) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".npz")
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)  # type: ignore[arg-type]
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _save(ix: VideoIndex) -> None:
    private_folder(ix.root)
    arrays = {k: getattr(ix, k) for k in ("t", "novelty", "spatial", "key", "hidden", "bytes")}
    _save_arrays(ix.root / "signals.npz", **{k: v for k, v in arrays.items() if v is not None})
    _write_atomic(ix.root / "index.json", (json.dumps(ix.meta, indent=1) + "\n").encode())


def _set_transcript(ix: VideoIndex, transcript: Transcript | None) -> None:
    ix.transcript = transcript
    ix.meta["transcript"] = transcript.to_json() if transcript is not None else None
    shifts = semantic_shifts(transcript) if transcript is not None else []
    ix.meta["semantic_shifts"] = _rows(shifts)


def _covers(ix: VideoIndex, video: Path) -> bool:
    """Whether ``ix`` is an index of what ``video`` holds now. Their ids are equal, but of a large
    file that covers only parts, so a second file is compared with the indexed one. If that is no
    longer there, it was moved here, which keeps its time."""
    source = ix.source
    if not source.is_file() or source.samefile(video):
        return ix.describes(video)
    return ix.describes(source) and filecmp.cmp(source, video, shallow=False)


def _heard(ix: VideoIndex, model: str) -> bool:
    """Whether speech recognition with ``model`` already ran for this index (or cannot run:
    no audio), so asking again would change nothing."""
    tr, last = ix.transcript, ix.meta.get("asr") or {}
    if tr is not None and tr.source == "asr":
        return tr.origin == f"whisper:{model}"
    return last.get("model") == model and last.get("status") == "no audio"


def _listen(ix: VideoIndex, p: Path, model: str | None) -> bool:
    """Transcribe a cached index that has no subtitles. Returns whether the index changed."""
    if not speech.wanted(model) or model is None:
        return False
    if ix.transcript is not None and ix.transcript.source != "asr":
        return False  # subtitles win
    if _heard(ix, model):
        return False
    tr, status = speech.attempt(p, model)
    ix.meta["asr"] = status
    if tr is not None:
        _set_transcript(ix, tr)
        ix.meta["timings_s"]["asr"] = status["seconds"]
    return True


def index_video(
    path: str | Path,
    *,
    detail: Detail = "fast",
    cache: str | Path | None = None,
    force: bool = False,
    subtitles: str | Path | None = None,
    asr: str | None = None,
    workers: int = 4,
    look_ahead: int = 0,
) -> VideoIndex:
    """Analyse ``path`` (or reuse its cached analysis) and return the index.

    With ``look_ahead``, thumbnails for a choice of that many frames are read while the sound is,
    which on long videos takes about as long; the first choice then hardly has to wait.

    ``asr`` names a Whisper model (or a folder holding one) for videos without subtitles; None
    skips speech recognition. A cached index is transcribed on a later call that asks for it,
    and subtitles found later replace a recognised transcript. Speech recognition that is
    missing or fails is recorded in the index (``meta["asr"]``), never raised.
    """
    p = Path(path).expanduser().absolute()
    if not p.is_file():
        raise errors.input_not_found(str(p))
    vid = video_id(p)
    root = cache_root(cache) / vid
    old = None if force else _load(root, vid)
    if old is not None and not _covers(old, p):
        old = None
    if old is None and (root / "index.json").exists():
        shutil.rmtree(root, ignore_errors=True)  # the frames in it are of another file
    if old is not None and (old.detail == "full" or detail == "fast"):
        ix = old
        changed = False
        if ix.meta["source"]["path"] != str(p):  # moved, renamed or copied: same content
            ix.meta["source"] |= {"path": str(p), "mtime": p.stat().st_mtime}
            changed = True
            if ix.transcript is not None and ix.transcript.source == "sidecar":
                _set_transcript(ix, load_transcript(p))  # what lay beside it there may not here
        if subtitles is not None and (
            ix.transcript is None or ix.transcript.origin != str(Path(subtitles))
        ):
            _set_transcript(ix, load_transcript(p, subtitles))
            changed = True
        elif (ix.transcript is None or ix.transcript.source == "asr") and (
            late := load_transcript(p)
        ) is not None:
            _set_transcript(ix, late)  # subtitles added since the video was indexed
            changed = True
        changed = _listen(ix, p, asr) or changed
        if changed:
            _save(ix)
        return ix

    start = time.perf_counter()
    # A detail upgrade re-reads the picture; speech already recognised is kept, not redone,
    # unless another model is asked for. Subtitles, when the new analysis finds any, still win.
    kept: Transcript | None = None
    kept_status: dict[str, Any] | None = None
    if old is not None and subtitles is None and old.transcript is not None:
        heard = old.transcript
        if heard.source == "asr" and (not speech.wanted(asr) or heard.origin == f"whisper:{asr}"):
            kept, kept_status = heard, old.meta.get("asr")

    def look(packets: VideoPackets) -> None:
        with suppress(Exception):  # they are read again, and fail in the open, when needed
            t, size, shown = packets.t.astype(np.float64), packets.size, ~packets.hidden
            frames = ahead(t, size.astype(np.float64), packets.key, look_ahead, eligible=shown)
            _thumbnails(root, lambda: p, t, frames, timed=False)  # indexing counts the time

    a = analyse(
        p,
        detail=detail,
        workers=workers,
        subtitles=subtitles,
        asr=None if kept else asr,
        meanwhile=look if look_ahead > 0 else None,
    )
    audio = None
    if a.audio is not None:
        audio = {
            "codec": a.audio.codec,
            "sample_rate": a.audio.sample_rate,
            "channels": a.audio.channels,
            "active_fraction": round(float(a.audio.active.mean()), 4) if a.audio.n else 0.0,
            "activity": [[round(s, 3), round(e, 3)] for s, e in a.audio.activity_intervals()],
            "change_points": _rows(a.audio.change_points),
            "x_realtime": round(a.audio.x_realtime, 1),
        }
    st = p.stat()
    meta: dict[str, Any] = {
        "index_version": INDEX_VERSION,
        "motus_version": __version__,
        "video_id": vid,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": {"path": str(p), "size_bytes": st.st_size, "mtime": st.st_mtime},
        "detail": detail,
        "media": a.media.to_dict(),
        "signals": {
            "tier": a.tier,
            "codec": a.packets.codec,
            "frames": int(a.packets.t.size),
            "motion_vectors": bool(a.motion is not None and a.motion.has_motion_vectors),
            "qp": bool(a.motion is not None and a.motion.has_qp),
        },
        "audio": audio,
        "transcript": None,
        "asr": a.asr if a.asr is not None else kept_status,
        "semantic_shifts": [],
        "timings_s": {k: round(v, 4) for k, v in a.timings_s.items()},
        "notes": a.notes,
    }
    ix = VideoIndex(
        vid,
        root,
        meta,
        a.packets.t.astype(np.float64),
        a.novelty.astype(np.float64),
        a.spatial.astype(np.float64),
        a.packets.key.astype(bool),
        a.packets.hidden.astype(bool),
        None,
        a.packets.size.astype(np.float64),
    )
    _set_transcript(ix, a.transcript if a.transcript is not None or kept is None else kept)
    meta["timings_s"]["index"] = round(time.perf_counter() - start, 4)
    _save(ix)
    return ix


def load_index(vid: str, cache: str | Path | None = None) -> VideoIndex:
    if not _ID.fullmatch(vid):
        raise errors.invalid_argument("video_id", "expected 16 lowercase hex characters")
    ix = _load(cache_root(cache) / vid, vid)
    if ix is None:
        raise errors.index_not_found(vid)
    return ix


def list_indices(cache: str | Path | None = None) -> list[dict[str, Any]]:
    root = cache_root(cache)
    out = []
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if _ID.fullmatch(d.name) and (ix := _load(d, d.name)) is not None:
            row = ix.summary()
            row["cache_bytes"] = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            out.append(row)
    return sorted(out, key=lambda r: r["created"], reverse=True)


def delete_index(vid: str, cache: str | Path | None = None) -> bool:
    """Delete an index with its frames, and the video if MOTUS downloaded it itself."""
    if not _ID.fullmatch(vid):
        raise errors.invalid_argument("video_id", "expected 16 lowercase hex characters")
    root = cache_root(cache)
    if not (root / vid).is_dir():
        return False
    ix = _load(root / vid, vid)
    shutil.rmtree(root / vid)
    if ix is not None:
        forget(ix.source, root)
    return True
