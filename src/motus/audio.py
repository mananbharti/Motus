"""Audio signals for allocation: sound activity, spectral flux and acoustic change points.

The first audio stream is decoded once with PyAV, resampled to 16 kHz mono and reduced to 10 ms
features in blocks, several at a time, so memory stays flat on long files. No model is needed:

- activity: log energy against the file's own floor and peak, with hysteresis. It detects
  sound, not speech: music and noise count as active.
- spectral flux: the rectified rise of the log-magnitude spectrum from one hop to the next
  (onset strength).
- change points, on the container timeline that video timestamps use:

  - ``pause_end``: sound resumes after a pause of at least ``min_pause_s``;
  - ``acoustic_change``: the mean log-mel spectrum of the sound in the ``change_window_s``
    before differs from the sound after. This is Foote-style novelty, computed over active
    audio only so that pauses alone do not count, and scored as a robust z within the file;
  - ``sound_event``: a spectral-flux peak far above its local median (a door, a crash, applause).

Change points closer than ``dedupe_s`` collapse to one, preferring the kinds in that order.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_left
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np
import numpy.typing as npt

from motus import errors
from motus.media import DECODE_SOUND, SOUND_S, check_codec, decoded, open_media

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
BOOL = npt.NDArray[np.bool_]

SR = 16_000
HOP = 160  # 10 ms
WIN = 400  # 25 ms
NFFT = 512
N_MELS = 40
COARSE = 10  # hops per coarse step (0.1 s), the resolution of change detection
CENTER = WIN / 2 / SR  # a hop's time is the centre of its window
SILENT_DB = -90.0
STRAY_S = 0.02  # a frame this far from where the last one ended starts a new piece
FRAME_S = 600.0  # the most that one frame may hold; it is resampled in one go
KINDS = ("pause_end", "acoustic_change", "sound_event")


@dataclass(frozen=True)
class AudioConfig:
    min_pause_s: float = 0.8
    min_sound_s: float = 0.15
    change_window_s: float = 2.0
    change_z: float = 4.0
    min_change: float = 0.5  # and at least this far apart, in per-band standard deviations
    event_z: float = 8.0
    event_context_s: float = 5.0  # each side, for the local median of spectral flux
    dedupe_s: float = 1.5  # the allocator's default merge window


@dataclass(frozen=True)
class ChangePoint:
    t: float
    kind: str  # one of KINDS (transcripts add "semantic_shift")
    strength: float  # pause length in seconds for pause_end, else a robust z


@dataclass(frozen=True)
class AudioSignals:
    t0: float  # centre of the first hop's window, on the container timeline
    energy_db: F32  # per 10 ms hop
    flux: F32  # per hop
    active: BOOL  # per hop
    change_points: list[ChangePoint]
    codec: str
    sample_rate: int  # of the source stream
    channels: int
    elapsed_s: float
    notes: list[str] = field(default_factory=list)

    hop_s = HOP / SR

    @property
    def n(self) -> int:
        return int(self.energy_db.size)

    @property
    def duration_s(self) -> float:
        return self.n * self.hop_s

    @property
    def x_realtime(self) -> float:
        return self.duration_s / self.elapsed_s if self.elapsed_s > 0 else math.inf

    @property
    def times(self) -> F64:
        return self.t0 + np.arange(self.n) * self.hop_s

    def activity_intervals(self) -> list[tuple[float, float]]:
        starts, ends, values = _runs(self.active)
        return [
            (self.t0 + a * self.hop_s, self.t0 + b * self.hop_s)
            for a, b, v in zip(starts, ends, values, strict=True)
            if v
        ]

    def boundaries_s(self, kinds: tuple[str, ...] = KINDS) -> F64:
        return np.asarray([c.t for c in self.change_points if c.kind in kinds], dtype=np.float64)


def _mel_bands() -> list[tuple[int, int, F32]]:
    """Triangular mel filters on the rfft bins (HTK mel scale, 60 Hz to 7.6 kHz)."""

    def mel(f: F64) -> F64:
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def hz(m: F64) -> F64:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    freqs = np.arange(NFFT // 2 + 1) * SR / NFFT
    edges = hz(np.linspace(mel(np.asarray(60.0)), mel(np.asarray(7600.0)), N_MELS + 2))
    out = []
    for lo, mid, hi in zip(edges, edges[1:], edges[2:], strict=False):
        rise = (freqs - lo) / (mid - lo)
        fall = (hi - freqs) / (hi - mid)
        w = np.maximum(0.0, np.minimum(rise, fall))
        nz = np.nonzero(w)[0]
        a, b = (int(nz[0]), int(nz[-1]) + 1) if nz.size else (0, 1)
        out.append((a, b, w[a:b].astype(np.float32)))
    return out


class _Features:
    """Streaming 10 ms features, computed in blocks on ``workers`` threads. Results depend on
    neither the pieces the samples come in nor the number of threads."""

    def __init__(self, block: int = 1000, workers: int = 4) -> None:
        if block % COARSE:
            raise ValueError("block must be a multiple of COARSE")
        self.block = block
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)).astype(np.float32)
        self.bands = _mel_bands()
        self.total = 0
        self.lead = 0  # 1 once a block is out: the next one starts a hop early, for its flux
        self.held: list[F32] = []  # samples that do not fill a block yet
        self.waiting = 0  # how many
        self.done: list[tuple[F32, F32, F32]] = []
        self.busy: deque[Future[tuple[F32, F32, F32]]] = deque()
        self.workers = max(1, workers)
        self.pool = ThreadPoolExecutor(self.workers)

    def push(self, x: F32) -> None:
        self.held.append(x)
        self.waiting += x.size
        self.total += x.size
        if self.waiting < self._need():
            return
        buf = np.concatenate(self.held)
        while buf.size >= (need := self._need()):
            self._start(buf[:need], self.block)
            buf = buf[need - WIN :]  # the last hop of this block leads the next one
        self.held, self.waiting = [buf], buf.size

    def _need(self) -> int:
        return (self.lead + self.block - 1) * HOP + WIN

    def _start(self, x: F32, n: int) -> None:
        if len(self.busy) >= 2 * self.workers:  # memory stays flat when decoding is faster
            self.done.append(self.busy.popleft().result())
        self.busy.append(self.pool.submit(self._block, x, n, self.lead))
        self.lead = 1

    def finish(self) -> None:
        # Only whole windows: zero-padding the last one would cut the sound off mid-window and
        # show up as a burst of spectral flux at the end of every file.
        buf = np.concatenate(self.held) if self.held else np.zeros(0, dtype=np.float32)
        n = (buf.size - WIN) // HOP + 1 - self.lead if buf.size >= WIN else 0
        if n > 0:
            self._start(buf[: (self.lead + n - 1) * HOP + WIN], n)
        self.held = []
        self.done += [f.result() for f in self.busy]
        self.busy.clear()
        self.pool.shutdown()

    def _block(self, x: F32, n: int, lead: int) -> tuple[F32, F32, F32]:
        """Energy and flux of ``n`` hops and their coarse log-mel, one row per 0.1 s. ``x``
        starts ``lead`` hops before them."""
        frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][: lead + n]
        energy = 10.0 * np.log10(np.mean(np.square(frames[lead:]), axis=1) + 1e-12)
        mag = np.abs(np.fft.rfft(frames * self.window, n=NFFT, axis=1)).astype(np.float32)
        logmag = np.log1p(10.0 * mag)
        rise = np.diff(logmag if lead else np.concatenate([logmag[:1], logmag]), axis=0)
        flux = np.mean(np.maximum(rise, 0.0), axis=1, dtype=np.float32)
        power = np.square(mag[lead:])
        mel = np.empty((n, N_MELS), dtype=np.float32)
        for j, (a, b, w) in enumerate(self.bands):  # no BLAS: see motion._wsum
            mel[:, j] = np.multiply(power[:, a:b], w).sum(axis=1)
        logmel = np.log(mel + 1e-10)
        groups = math.ceil(n / COARSE)
        pad = groups * COARSE - n
        if pad:  # the last, partial group averages what it has
            counts = np.full(groups, COARSE, dtype=np.float32)
            counts[-1] = COARSE - pad
            logmel = np.concatenate([logmel, np.zeros((pad, N_MELS), dtype=np.float32)])
            coarse = logmel.reshape(groups, COARSE, N_MELS).sum(axis=1) / counts[:, None]
        else:
            coarse = logmel.reshape(groups, COARSE, N_MELS).mean(axis=1, dtype=np.float32)
        return energy.astype(np.float32), flux, coarse

    def arrays(self) -> tuple[F32, F32, F32]:
        """After ``finish``: energy, flux and coarse log-mel of everything pushed."""
        if not self.done:
            none = np.zeros(0, dtype=np.float32)
            return none, none, np.zeros((0, N_MELS), dtype=np.float32)
        energy, flux, mel = (np.concatenate(p) for p in zip(*self.done, strict=True))
        return energy, flux, mel


def _runs(mask: BOOL) -> tuple[list[int], list[int], list[bool]]:
    """Run-length encoding: starts, ends (exclusive) and values."""
    if mask.size == 0:
        return [], [], []
    change = np.nonzero(mask[1:] != mask[:-1])[0] + 1
    starts = [0, *change.tolist()]
    ends = [*change.tolist(), int(mask.size)]
    return starts, ends, [bool(mask[s]) for s in starts]


def _drop_short(mask: BOOL, value: bool, min_len: int) -> BOOL:
    """Flip runs of ``value`` shorter than ``min_len`` hops."""
    out: BOOL = mask.copy()
    for a, b, v in zip(*_runs(mask), strict=True):
        if v == value and b - a < min_len:
            out[a:b] = not value
    return out


def activity(energy_db: F32, config: AudioConfig = AudioConfig()) -> BOOL:
    """Sound on or off per hop, by hysteresis between file-relative energy thresholds."""
    n = energy_db.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    lo, hi = (float(v) for v in np.percentile(energy_db, [5, 95]))
    if hi <= SILENT_DB:
        return np.zeros(n, dtype=bool)
    # A pause must sit well below the loud level, not just in the quiet part of the music.
    on = min(lo + 0.35 * (hi - lo), hi - 15.0)
    off = min(lo + 0.25 * (hi - lo), hi - 20.0)
    state = np.full(n, -1, dtype=np.int8)
    state[energy_db > on] = 1
    state[energy_db < off] = 0
    known = np.where(state >= 0, np.arange(n), -1)
    np.maximum.accumulate(known, out=known)  # carry the last decided state forward
    active = np.where(known >= 0, state[np.maximum(known, 0)], 0) == 1
    active = _drop_short(active, False, round(config.min_pause_s / (HOP / SR)))
    return _drop_short(active, True, round(config.min_sound_s / (HOP / SR)))


def _robust_z(x: F64, floor: float) -> F64:
    """Median/MAD z-score; ``floor`` keeps steady signals from turning noise into outliers."""
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    return (x - med) / max(mad, floor)


def _nms(score: F64, threshold: float, radius: int) -> list[int]:
    """Indices of the highest scores above ``threshold``, at least ``radius`` apart."""
    out: list[int] = []
    taken = np.zeros(score.size, dtype=bool)
    for i in np.argsort(-score, kind="stable"):
        if score[i] < threshold:
            break
        if not taken[max(0, i - radius + 1) : i + radius].any():
            out.append(int(i))
            taken[i] = True
    return sorted(out)


def _acoustic_changes(mel: F32, active_c: BOOL, config: AudioConfig) -> list[tuple[int, float]]:
    """(coarse index, z) where the active sound before differs from the active sound after."""
    m = mel.shape[0]
    w = max(2, round(config.change_window_s / (COARSE * HOP / SR)))
    if m < 2 * w or active_c.sum() < 2 * w:
        return []
    act = active_c.astype(np.float64)
    x = mel.astype(np.float64)
    mu = x[active_c].mean(axis=0)
    sd = x[active_c].std(axis=0) + 1e-6
    x = (x - mu) / sd * act[:, None]
    cx = np.concatenate([np.zeros((1, N_MELS)), np.cumsum(x, axis=0)])
    ca = np.concatenate([[0.0], np.cumsum(act)])
    i = np.arange(w, m - w + 1)
    n_left, n_right = ca[i] - ca[i - w], ca[i + w] - ca[i]
    ok = (n_left >= 0.3 * w) & (n_right >= 0.3 * w)
    left = (cx[i] - cx[i - w]) / np.maximum(n_left, 1)[:, None]
    right = (cx[i + w] - cx[i]) / np.maximum(n_right, 1)[:, None]
    d = np.sqrt(np.mean(np.square(left - right), axis=1))  # in per-band standard deviations
    score = np.full(m + 1, -np.inf)
    ok &= d >= config.min_change
    if not ok.any():
        return []
    z = _robust_z(d, floor=0.05)[ok]
    score[i[ok]] = z
    # Local maxima only, and never at the first or last position a full window allows: there
    # the true peak may lie outside the range, and a change in the first seconds would be pinned
    # to exactly ``change_window_s``. Next to audio too quiet to score (-inf), a peak still counts.
    inner = np.full(m + 1, -np.inf)
    mid = score[1:-1]
    peak = (mid > score[:-2]) & (mid >= score[2:])
    inner[1:-1][peak] = mid[peak]
    inner[[w, m - w]] = -np.inf
    return [(k, float(inner[k])) for k in _nms(inner, config.change_z, w)]


def _sound_events(flux: F32, active: BOOL, config: AudioConfig) -> list[tuple[int, float]]:
    """(hop index, local z) of spectral-flux peaks far above the surrounding median."""
    n = flux.size
    if n < 3 * COARSE:
        return []
    groups = n // COARSE
    coarse = flux[: groups * COARSE].reshape(groups, COARSE)
    peak_at = coarse.argmax(axis=1) + np.arange(groups) * COARSE
    peak = coarse.max(axis=1).astype(np.float64)
    r = max(1, round(config.event_context_s / (COARSE * HOP / SR)))
    padded = np.pad(peak, r, mode="reflect") if groups > r else np.pad(peak, r, mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(padded, 2 * r + 1)[:groups]
    med, mad = np.empty(groups), np.empty(groups)
    for a in range(0, groups, 10_000):  # the windows of a whole day would take gigabytes
        part = slice(a, a + 10_000)
        med[part] = np.median(view[part], axis=1)
        mad[part] = np.median(np.abs(view[part] - med[part, None]), axis=1) * 1.4826
    floor = max(float(np.median(mad)), 0.05)  # steady sound: do not divide by ~0
    z = (peak - med) / np.maximum(mad, floor)
    z[~active[peak_at]] = -np.inf
    radius = max(1, round(2.0 / (COARSE * HOP / SR)))
    return [(int(peak_at[k]), float(z[k])) for k in _nms(z, config.event_z, radius)]


def insert_apart(times: list[float], t: float, window: float) -> bool:
    """Add ``t`` to the ascending ``times`` unless one of them is less than ``window`` away."""
    i = bisect_left(times, t)
    if (i > 0 and t - times[i - 1] < window) or (i < len(times) and times[i] - t < window):
        return False
    times.insert(i, t)
    return True


def clearest_first(points: list[ChangePoint]) -> list[ChangePoint]:
    """By kind as in KINDS (others, such as semantic shifts, after them), then by strength."""
    rank = {k: i for i, k in enumerate(KINDS)}
    return sorted(points, key=lambda c: (rank.get(c.kind, len(KINDS)), -c.strength, c.t))


def dedupe(points: list[ChangePoint], window: float) -> list[ChangePoint]:
    """Within ``window`` seconds keep one point, the clearest."""
    times: list[float] = []
    kept = [c for c in clearest_first(points) if insert_apart(times, c.t, window)]
    return sorted(kept, key=lambda c: c.t)


def change_points(
    t0: float, flux: F32, mel: F32, active: BOOL, config: AudioConfig = AudioConfig()
) -> list[ChangePoint]:
    hop = HOP / SR
    points: list[ChangePoint] = []
    starts, ends, values = _runs(active)
    for a, b, v in zip(starts, ends, values, strict=True):
        if not v and b < active.size and (b - a) * hop >= config.min_pause_s:
            points.append(ChangePoint(t0 + b * hop, "pause_end", round((b - a) * hop, 3)))
    # acoustic changes sit between coarse steps: at the first hop of step k
    groups = mel.shape[0]
    pad = groups * COARSE - active.size
    act = np.concatenate([active, np.zeros(max(0, pad), dtype=bool)])[: groups * COARSE]
    active_c = act.reshape(groups, COARSE).mean(axis=1) >= 0.5
    for k, z in _acoustic_changes(mel, active_c, config):
        points.append(ChangePoint(t0 + k * COARSE * hop, "acoustic_change", round(z, 2)))
    for i, z in _sound_events(flux, active, config):
        points.append(ChangePoint(t0 + i * hop, "sound_event", round(z, 2)))
    return dedupe(points, config.dedupe_s)


def _decoded(
    container: av.container.InputContainer,
    stream: av.AudioStream,
    origin: float,
    max_seconds: float | None,
) -> Iterator[tuple[float, F32]]:
    """(start time, samples) of 16 kHz mono float32 audio, gaps filled with silence, up to
    ``SOUND_S`` in all: how long the sound goes on is only what the file says, whatever its size.

    It comes in pieces of a second, because handing over every few milliseconds on their own
    took longer than decoding them. A piece has one time, so none may reach across a gap."""

    def resampler() -> av.AudioResampler:
        rs: av.AudioResampler = av.AudioResampler("flt", "mono", SR, frame_size=SR)
        return rs

    rs = resampler()
    start: float | None = None
    written = 0
    # a second more than asked for, so that nothing at the end lacks what follows it
    most = round((SOUND_S if max_seconds is None else min(SOUND_S, max_seconds + 1)) * SR)
    due: float | None = None  # when the next frame should start
    kind: tuple[str, str, int] | None = None  # in a broadcast, stereo may follow on mono

    def place(frame: av.AudioFrame) -> Iterator[tuple[float, F32]]:
        nonlocal start, written
        x = np.frombuffer(frame.planes[0], dtype=np.float32, count=frame.samples)
        if frame.time is None:
            t = (start if start is not None else 0.0) + written / SR
        else:
            t = frame.time - origin
        if start is None:
            start = t
        offset = round((t - start) * SR)
        if offset > written + SR // 20:  # a gap of more than 50 ms: silence
            while written < min(offset, most):  # a minute at a time
                n = min(offset - written, 60 * SR)
                yield start + written / SR, np.zeros(n, dtype=np.float32)
                written += n
        elif offset < written - SR // 20:  # overlap: drop what was already written
            x = x[written - offset :]
        if x.size and written < most:
            yield start + written / SR, x
            written += x.size

    stream.codec_context.options = dict(DECODE_SOUND)
    for frame in decoded(container, stream, container.name):
        if frame.samples > FRAME_S * frame.sample_rate:
            why = f"{frame.samples} samples in one piece of sound, at {frame.sample_rate} a second"
            raise errors.unreadable(container.name, why)
        before, kind = kind, (frame.format.name, frame.layout.name, frame.sample_rate)
        stray = frame.time is not None and due is not None and abs(frame.time - due) > STRAY_S
        if stray or before not in (None, kind):
            for out in rs.resample(None):
                yield from place(out)
            rs, due = resampler(), None
        if frame.time is not None:
            due = (frame.time if due is None else due) + frame.samples / frame.sample_rate
        for out in rs.resample(frame):
            yield from place(out)
        if written >= most or (max_seconds is not None and written >= max_seconds * SR):
            return
    for out in rs.resample(None):
        yield from place(out)


def read_audio(
    path: str | Path,
    *,
    max_seconds: float | None = None,
    config: AudioConfig = AudioConfig(),
    workers: int = 4,
) -> AudioSignals | None:
    """Audio signals for the first audio stream of ``path``; ``None`` when it has none.

    A stream that fails part-way keeps what was decoded and says so in ``notes``."""
    start = time.perf_counter()
    notes: list[str] = []
    feats = _Features(workers=workers)
    t0: float | None = None
    with open_media(path) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        check_codec(stream, path)
        cc = stream.codec_context
        origin = container.start_time / 1e6 if container.start_time is not None else 0.0
        try:
            for t, x in _decoded(container, stream, origin, max_seconds):
                if t0 is None:
                    t0 = t
                feats.push(x)
        except (av.FFmpegError, errors.MotusError) as e:
            why = e.message if isinstance(e, errors.MotusError) else e
            notes.append(f"audio decoding stopped at {feats.total / SR:.1f} s: {why}")
        if feats.total >= SOUND_S * SR:
            notes.append(f"sound after the first {SOUND_S / 3600:.0f} hours is left out")
        feats.finish()
        codec, rate = cc.name, int(cc.sample_rate or 0)
        channels = int(getattr(cc, "channels", 0) or 0)
    energy, flux, mel = feats.arrays()
    if max_seconds is not None:
        keep = round(max_seconds * SR / HOP)
        energy, flux = energy[:keep], flux[:keep]
        mel = mel[: math.ceil(keep / COARSE)]
    if energy.size == 0:
        notes.append("the audio stream decoded to no samples")
    active = activity(energy, config)
    base = (t0 if t0 is not None else 0.0) + CENTER
    points = change_points(base, flux, mel, active, config)
    return AudioSignals(
        t0=base,
        energy_db=energy,
        flux=flux,
        active=active,
        change_points=points,
        codec=codec,
        sample_rate=rate,
        channels=channels,
        elapsed_s=time.perf_counter() - start,
        notes=notes,
    )
