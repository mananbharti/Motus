"""Transcripts: timed text for the text layer, semantic change points and query relevance.

Sources, first found wins:

1. a subtitle file the caller names;
2. a sidecar next to the video: ``name.srt`` / ``name.vtt``, or ``name.<lang>.srt`` as yt-dlp
   writes them;
3. a text subtitle stream in the container (SubRip, WebVTT, ASS/SSA, mov_text).

Speech recognition is the fallback when none of these exist; it is not part of this module.

Semantic change points use lexical cohesion (TextTiling): TF-IDF vectors of the words spoken in
the ``window_s`` before and after each cue; where their similarity dips, the topic likely
changed. Unlike sentence embeddings this needs no model. Query relevance and search are BM25 over
~5 s windows (``WINDOW_S``): short enough to point at the moment, long enough to hold a sentence.
"""

from __future__ import annotations

import html
import itertools
import math
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import av
import numpy as np
import numpy.typing as npt

from motus import errors
from motus.audio import ChangePoint, insert_apart
from motus.media import SUBTITLES, codec, open_media

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]

WINDOW_S = 5.0
CELLS = 2_000_000_000  # cues times words that semantic_shifts goes through: a day of speech has
HELD = 16_000_000  # fewer, and of these it holds so many at once
BLOCK = 256  # cues that it compares at a time
TEXT_CODECS = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}
_TS = r"(?:\d{1,4}:)?\d{1,2}:\d{2}[,.]\d{1,3}"
_CUE_TIMES = re.compile(rf"^\s*({_TS})\s*-->\s*({_TS})")
# Up to the next opening bracket at most, or a line of nothing but "<" would take hours.
_TAG = re.compile(r"<[^<>]*>|\{\\[^{}]*\}")
_LANGUAGE = re.compile(
    r"[a-z]{2,3}(?:[-_][a-z]{4})?(?:[-_](?:[a-z]{2}|\d{3}))?(?![a-z0-9])", re.ASCII | re.IGNORECASE
)
_SENTENCE_END = re.compile(r"(?<=[.!?\u3002\uff01\uff1f])\s+(?=\S)")
_WORD = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)?")
_STOPWORDS = """a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each few for
    from further get got had has have having he her here hers herself him himself his how i if in
    into is it its itself just know let like me more most my myself no nor not now of off oh ok
    okay on once only or other our ours ourselves out over own really right same she should so
    some such than that the their theirs them themselves then there these they this those
    through to too um uh under until up us very was we were what when where which while who whom
    why will with would yeah yes you your yours yourself yourselves going gonna want one two
    thing things way well see said say look"""
STOPWORDS = frozenset(_STOPWORDS.split())


@dataclass(frozen=True)
class Cue:
    t0: float
    t1: float
    text: str


@dataclass(frozen=True)
class Transcript:
    cues: tuple[Cue, ...]
    source: str  # "file" | "sidecar" | "embedded" | "asr"
    origin: str  # the file, or the stream, it came from
    language: str | None = None  # a tag such as "en" or "pt-BR"
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Files and file names can call anything a language: only a plain tag is kept."""
        tag = _LANGUAGE.match(self.language or "")
        object.__setattr__(self, "language", tag.group() if tag else None)

    def between(self, t0: float | None = None, t1: float | None = None) -> list[Cue]:
        """Cues overlapping ``[t0, t1)``."""
        lo = -math.inf if t0 is None else t0
        hi = math.inf if t1 is None else t1
        return [c for c in self.cues if c.t1 > lo and c.t0 < hi]

    def text(self, t0: float | None = None, t1: float | None = None) -> str:
        return " ".join(c.text for c in self.between(t0, t1))

    def to_json(self) -> dict[str, object]:
        out = asdict(self)
        out["cues"] = [[round(c.t0, 3), round(c.t1, 3), c.text] for c in self.cues]
        return out

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Transcript:
        cues = tuple(Cue(float(a), float(b), str(t)) for a, b, t in d["cues"])
        lang = d.get("language")
        notes = tuple(str(n) for n in d.get("notes", ()))
        return cls(
            cues, str(d["source"]), str(d["origin"]), None if lang is None else str(lang), notes
        )


def by_sentence(tr: Transcript) -> Iterator[Cue]:
    """The same words, with a cue for every sentence where a cue holds several, each timed by its
    share of the letters. Speech recognition joins sentences into cues of ten seconds and more,
    and what is on the screen often changes between two of them."""
    for c in tr.cues:
        parts = _SENTENCE_END.split(c.text)
        each = (c.t1 - c.t0) / max(1, sum(len(p) for p in parts))
        t = c.t0
        for p in parts[:-1]:
            end = t + each * len(p)
            yield Cue(t, end, p)
            t = end
        yield Cue(t, c.t1, parts[-1]) if len(parts) > 1 else c


def _seconds(ts: str) -> float:
    parts = ts.replace(",", ".").split(":")
    return sum(float(p) * 60**i for i, p in enumerate(reversed(parts)))


def clean(text: str) -> str:
    """Strip markup (HTML-like tags, VTT inline timestamps, ASS overrides) and entities."""
    text = _TAG.sub("", text.replace("\\N", " ").replace("\\n", " "))
    with suppress(ValueError):  # "&#" and thousands of digits: no character
        text = html.unescape(text)
    return " ".join(text.split())


def parse_subtitles(text: str) -> list[Cue]:
    """SubRip or WebVTT to cues, in time order.

    Auto-generated captions (YouTube's rolling style) repeat the previous line in each cue; when
    most cues do that, repeated lines are dropped so every word appears once."""
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿"))
    raw: list[tuple[float, float, list[str]]] = []
    for block in blocks:
        lines = block.strip("\n").split("\n")
        for k, line in enumerate(lines):
            m = _CUE_TIMES.match(line)
            if m:
                body = [clean(x) for x in lines[k + 1 :]]
                raw.append((_seconds(m.group(1)), _seconds(m.group(2)), [b for b in body if b]))
                break
    raw.sort(key=lambda r: r[0])
    repeats = sum(1 for prev, cur in itertools.pairwise(raw) if set(prev[2]) & set(cur[2]))
    rolling = len(raw) > 2 and repeats > 0.3 * (len(raw) - 1)
    out: list[Cue] = []
    prev_lines: set[str] = set()
    for t0, t1, lines in raw:
        keep = [x for x in lines if x not in prev_lines] if rolling else lines
        prev_lines = set(lines)
        if keep and t1 > t0:
            out.append(Cue(t0, t1, " ".join(keep)))
    return out


def find_sidecar(video: Path) -> tuple[Path, str | None] | None:
    """``name.srt``/``name.vtt`` first, then ``name.<lang>.srt``/``.vtt`` with English preferred;
    returns the file and its language tag."""
    stem = video.name[: -len(video.suffix)] if video.suffix else video.name
    found = []
    for p in video.parent.glob(re.sub(r"([*?\[\]])", r"[\1]", stem) + ".*"):
        if p.suffix.lower() not in (".srt", ".vtt") or not p.is_file():
            continue
        middle = p.name[len(stem) + 1 : -len(p.suffix)]
        if "." in middle:
            continue  # name.part2.srt belongs to another video, name.part2.mp4
        lang = middle or None
        rank = 0 if lang is None else 1 if lang.lower().startswith("en") else 2
        found.append((rank, p.name, p, lang))
    if not found:
        return None
    _, _, path, lang = min(found)
    return path, lang


def read_subtitle_file(path: Path, source: str = "file", language: str | None = None) -> Transcript:
    if not path.is_file():
        raise errors.input_not_found(str(path))
    if path.stat().st_size > SUBTITLES:
        raise _too_long(path)
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    cues = parse_subtitles(text)
    notes = () if cues else (f"{path.name}: no cues found",)
    return Transcript(tuple(cues), source, str(path), language, notes)


def _too_long(path: Path) -> errors.MotusError:
    return errors.too_large(str(path), f"over {SUBTITLES >> 20} MB of subtitles")


def read_embedded(video: Path) -> Transcript | None:
    """The first text subtitle stream (English preferred), or None."""
    with open_media(video) as container:
        streams = [s for s in container.streams.subtitles if codec(s) in TEXT_CODECS]
        if not streams:
            return None
        streams.sort(key=lambda s: 0 if (s.language or "").lower().startswith("en") else 1)
        stream = streams[0]
        origin = container.start_time / 1e6 if container.start_time is not None else 0.0
        rows: list[tuple[float, float | None, str]] = []
        size = 0
        with suppress(av.error.FFmpegError):  # damaged from there on: what came before it counts
            for pkt in container.demux(stream):
                if not pkt.size or pkt.pts is None or pkt.time_base is None:
                    continue
                size += pkt.size + 32  # what its times would take in a file
                if size > SUBTITLES:
                    raise _too_long(video)
                start = float(pkt.pts * pkt.time_base) - origin
                dur = float(pkt.duration * pkt.time_base) if pkt.duration else None
                parts = []
                for rect in pkt.decode():
                    raw = getattr(rect, "dialogue", b"") or getattr(rect, "text", b"")
                    parts.append(raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw)
                text = clean(" ".join(parts))
                if text:
                    rows.append((start, dur, text))
        rows.sort(key=lambda r: r[0])
        cues = []
        for k, (start, dur, text) in enumerate(rows):
            end = start + dur if dur else rows[k + 1][0] if k + 1 < len(rows) else start + 2.0
            cues.append(Cue(start, end, text))
        name = f"stream {stream.index} ({codec(stream)})"
        return Transcript(tuple(cues), "embedded", name, stream.language)


def load_transcript(video: str | Path, subtitles: str | Path | None = None) -> Transcript | None:
    """The best transcript available without speech recognition, or None."""
    v = Path(video)
    if subtitles is not None:
        return read_subtitle_file(Path(subtitles))
    if not v.is_file():
        raise errors.input_not_found(str(v))
    side = find_sidecar(v)
    if side is not None:
        return read_subtitle_file(side[0], "sidecar", side[1])
    return read_embedded(v)


def tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if len(w) > 1 and w not in STOPWORDS]


@dataclass(frozen=True)
class Window:
    t0: float
    t1: float
    text: str
    words: list[str] = field(repr=False)


def windows(tr: Transcript, size_s: float = WINDOW_S) -> list[Window]:
    """Consecutive cues grouped into windows of about ``size_s``."""
    out: list[Window] = []
    group: list[Cue] = []
    for c in tr.cues:
        if group and c.t1 - group[0].t0 > size_s:
            text = " ".join(g.text for g in group)
            out.append(Window(group[0].t0, group[-1].t1, text, tokens(text)))
            group = []
        group.append(c)
    if group:
        text = " ".join(g.text for g in group)
        out.append(Window(group[0].t0, group[-1].t1, text, tokens(text)))
    return out


def bm25(docs: list[list[str]], query: list[str], k1: float = 1.2, b: float = 0.75) -> F64:
    n = len(docs)
    if n == 0 or not query:
        return np.zeros(n)
    df = Counter(w for d in docs for w in set(d))
    avg = max(1e-9, sum(len(d) for d in docs) / n)
    scores = np.zeros(n)
    for i, d in enumerate(docs):
        tf = Counter(d)
        for w in set(query):
            if tf[w]:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                scores[i] += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
    return scores


@dataclass(frozen=True)
class Moment:
    t0: float
    t1: float
    score: float
    text: str


def search(tr: Transcript, query: str, top_k: int = 5, size_s: float = WINDOW_S) -> list[Moment]:
    """Transcript windows ranked by BM25 against ``query``; only windows that match."""
    ws = windows(tr, size_s)
    scores = bm25([w.words for w in ws], tokens(query))
    order = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0][:top_k]
    return [Moment(ws[i].t0, ws[i].t1, round(float(scores[i]), 4), ws[i].text) for i in order]


def relevance(tr: Transcript, query: str, times: F64, size_s: float = WINDOW_S) -> F64:
    """Per time (ascending), the BM25 score of the transcript window around it against ``query``,
    scaled so the best window is 1 (0 everywhere when nothing matches)."""
    ws = windows(tr, size_s)
    scores = bm25([w.words for w in ws], tokens(query))
    best = float(np.max(scores)) if ws else 0.0
    if best <= 0:
        return np.zeros(times.size)
    hit = np.flatnonzero(scores > 0)
    # the frames around the words
    start = np.searchsorted(times, np.array([ws[i].t0 for i in hit]) - 1.0)
    end = np.searchsorted(times, np.array([ws[i].t1 for i in hit]) + 1.0)
    return _highest(times.size, start, end, scores[hit] / best)


def _highest(n: int, start: I64, end: I64, value: F64) -> F64:
    """For each of ``n`` places, the largest value of the ranges ``[start, end)`` that hold it,
    or 0. Two stretches as long as a power of two cover a range, and each of those is handed down
    to its halves, so that a million ranges cost no more than writing them down."""
    held = end > start
    start, end, value = start[held], end[held], value[held]
    power = np.frexp((end - start).astype(np.float64))[1] - 1
    out = np.zeros(n)
    for k in range(int(power.max(initial=0)), -1, -1):
        # so far out[i] is for the 2 ** (k + 1) places from i on
        half = 1 << k
        if out.size > half:
            out[half:] = np.maximum(out[half:], out[:-half])
        now = power == k
        np.maximum.at(out, start[now], value[now])
        np.maximum.at(out, end[now] - half, value[now])
    return out


def semantic_shifts(
    tr: Transcript,
    *,
    window_s: float = 30.0,
    depth_z: float = 3.5,
    min_tokens: int = 15,
) -> list[ChangePoint]:
    """Cue starts where the vocabulary before and after diverges more than usual (TextTiling).

    For each cue start ``b``, cosine similarity of TF-IDF vectors of the words in
    ``[b - window_s, b)`` and ``[b, b + window_s)``. At local minima, depth is how far similarity
    climbs back on both sides. Every transcript has dips from word choice alone, so a shift is a
    dip that is an outlier among all of them: robust z (median / MAD) of at least ``depth_z``,
    kept at least ``window_s`` apart. On synthetic text, a real topic change scored 8 to 33 and
    the deepest dip of single-topic text 1.3 to 2.0 (tests/test_transcript.py). None are looked
    for in a transcript of more than ``CELLS``."""
    cues = [c for c in tr.cues if tokens(c.text)]
    n = len(cues)
    if n < 4:
        return []
    toks = [tokens(c.text) for c in cues]
    vocab = {w: i for i, w in enumerate(sorted({w for t in toks for w in t}))}
    ntok = np.concatenate([[0], np.cumsum([len(words) for words in toks])])
    starts = np.asarray([c.t0 for c in cues])
    ends = np.maximum.accumulate(np.asarray([c.t1 for c in cues]))  # overlaps: keep it sorted
    i = np.arange(1, n)
    b = starts[i]
    lo = np.searchsorted(ends, b - window_s, side="right")
    lo = np.minimum(lo, i - 1)
    hi = np.maximum(np.searchsorted(starts, b + window_s, side="left"), i + 1)
    if n * len(vocab) > CELLS or int(np.max(hi - lo) + BLOCK) * len(vocab) > HELD:
        return []
    sim = _similar([Counter(vocab[w] for w in words) for words in toks], len(vocab), lo, hi)
    ok = (ntok[i] - ntok[lo] >= min_tokens) & (ntok[hi] - ntok[i] >= min_tokens)
    if ok.sum() < 3:
        return []
    s = sim[ok]
    pos = i[ok]
    depth = np.zeros(s.size)
    for k in range(1, s.size - 1):
        if s[k] < s[k - 1] and s[k] <= s[k + 1]:  # local minimum: climb both ways
            a = k
            while a > 0 and s[a - 1] >= s[a]:
                a -= 1
            c = k
            while c < s.size - 1 and s[c + 1] >= s[c]:
                c += 1
            depth[k] = (s[a] - s[k]) + (s[c] - s[k])
    dips = depth[depth > 0]
    if dips.size < 3:
        return []  # too little text to tell a shift from word choice
    med = float(np.median(dips))
    mad = float(np.median(np.abs(dips - med))) * 1.4826
    z = (depth - med) / max(mad, 0.1 * med, 1e-3)
    out: list[ChangePoint] = []
    kept: list[float] = []
    for k in np.argsort(-z, kind="stable"):
        if depth[k] <= 0 or z[k] < depth_z:
            break
        at = float(starts[pos[k]])
        if insert_apart(kept, at, window_s):
            out.append(ChangePoint(at, "semantic_shift", round(float(z[k]), 2)))
    return sorted(out, key=lambda c: c.t)


def _similar(cues: list[Counter[int]], words: int, lo: I64, hi: I64) -> F64:
    """For every cue but the first, the cosine similarity of the TF-IDF sums over the cues from
    ``lo`` up to it and from it up to ``hi``. The running sums are kept only for the cues that
    are being compared: for those of a day of speech they would fill the memory."""
    n = len(cues)
    df = np.zeros(words, dtype=np.int64)
    for c in cues:
        df[list(c)] += 1
    weight = np.log((1 + n) / (1 + df)) + 1.0
    sums, base = np.zeros((1, words)), 0  # sums[k]: of all cues before the cue base + k
    since = np.minimum.accumulate(lo[::-1])[::-1]
    sim = np.zeros(n - 1)
    for a in range(1, n, BLOCK):
        i = np.arange(a, min(a + BLOCK, n))
        first, last = int(since[a - 1]), int(np.max(hi[i - 1]))
        top = base + len(sums) - 1
        new = np.zeros((max(0, last - top) + 1, words))
        new[0] = sums[-1]
        for row, c in enumerate(cues[top:last], 1):
            new[row, list(c)] = list(c.values())
        new[1:] *= weight
        np.cumsum(new, axis=0, out=new)
        sums, base = np.concatenate([sums[first - base : -1], new]), first
        here = sums[i - base]
        left, right = here - sums[lo[i - 1] - base], sums[hi[i - 1] - base] - here
        dot = np.multiply(left, right).sum(axis=1)  # no BLAS: see motion._wsum
        norm = np.sqrt(np.square(left).sum(axis=1) * np.square(right).sum(axis=1))
        sim[i - 1] = np.where(norm > 0, dot / np.maximum(norm, 1e-12), 0.0)
    return sim
