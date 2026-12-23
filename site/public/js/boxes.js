// How large every frame of a video is, read from its file without decoding anything: MP4 and MOV
// (whole or in fragments), WebM and MKV. Only the parts that say so are read from the file.

/** ``file`` is a File or Blob. Returns {seconds, width, height, fps, t, bytes, key}: the frames in
 *  the order they are shown. Throws an Error that can be shown if there are none. */
export async function sizes(file) {
  const head = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  let found = null;
  if (head[0] === 0x1a && head[1] === 0x45 && head[2] === 0xdf && head[3] === 0xa3) found = await matroska(file);
  else if (/^(ftyp|moov|mdat|free|skip|wide|moof|styp)$/.test(String.fromCharCode(...head.slice(4, 8)))) found = await mp4(file);
  else throw new Error("That isn't a file this page can read. It knows MP4, MOV, WebM and MKV.");
  const { frames, width, height } = found;
  if (frames.length < 2) throw new Error("There is no video in that file.");
  frames.sort((a, b) => a[0] - b[0]);
  const t = frames.map((f) => f[0]), length = t[t.length - 1] - t[0];
  const fps = length > 0 ? (t.length - 1) / length : 25;
  return { seconds: length + 1 / fps, width, height, fps, t, bytes: frames.map((f) => f[1]), key: frames.map((f) => (f[2] ? 1 : 0)) };
}

// --- MP4 -------------------------------------------------------------------------------------

const name = (v, at) => String.fromCharCode(v.getUint8(at), v.getUint8(at + 1), v.getUint8(at + 2), v.getUint8(at + 3));
const long = (v, at) => v.getUint32(at) * 2 ** 32 + v.getUint32(at + 4);

/** The boxes between two places of a view, as [name, start of contents, end]. */
function* inside(v, at, end) {
  while (at + 8 <= end) {
    let size = v.getUint32(at), head = 8;
    if (size === 1 && at + 16 <= end) [size, head] = [long(v, at + 8), 16];
    if (size === 0) size = end - at;
    if (size < head) return;
    yield [name(v, at + 4), at + head, Math.min(at + size, end)];
    at += size;
  }
}
const first = (v, [, at, end], ...path) => {
  let here = [null, at, end];
  for (const want of path) {
    here = [...inside(v, here[1], here[2])].find(([n]) => n === want);
    if (!here) return null;
  }
  return here;
};

async function mp4(file) {
  let track = null, movie = 1000;
  const usual = new Map(), pieces = [];
  for (let at = 0; at + 8 <= file.size; ) {
    const head = new DataView(await file.slice(at, at + 16).arrayBuffer());
    let size = head.getUint32(0);
    if (size === 1 && head.byteLength === 16) size = long(head, 8);
    if (size === 0) size = file.size - at;
    if (size < 8) break;
    const what = name(head, 4);
    if (what === "moov" || what === "moof") {
      const v = new DataView(await file.slice(at, at + size).arrayBuffer());
      const box = [what, size >= 2 ** 32 ? 16 : 8, v.byteLength];
      if (what === "moof") pieces.push([v, box]);
      else ({ track, movie } = whole(v, box, usual));
    }
    at += size;
  }
  if (!track) throw new Error("There is no video in that file.");
  const { id, scale, edit, width, height } = track, frames = [...track.frames];
  let clock = track.clock;
  for (const [v, moof] of pieces)
    for (const traf of inside(v, moof[1], moof[2])) if (traf[0] === "traf") clock = fragment(v, traf, id, usual.get(id), frames, clock);
  // the file may say to start a little into the track, or to wait before it
  const [skip, wait, last] = [edit.from, edit.wait / movie, edit.length > 0 ? edit.length / movie : Infinity];
  const shown = frames.map(([t, bytes, key]) => [(t - skip) / scale + wait, bytes, key]).filter(([t]) => t > -1e-6 && t < wait + last + 1e-6);
  return { frames: shown.length > 1 ? shown : frames.map(([t, b, k]) => [t / scale, b, k]), width, height };
}

function whole(v, moov, usual) {
  let track = null;
  const mvhd = first(v, moov, "mvhd");
  const movie = mvhd ? v.getUint32(mvhd[1] + (v.getUint8(mvhd[1]) === 1 ? 20 : 12)) || 1000 : 1000;
  for (const trex of inside(v, ...(first(v, moov, "mvex")?.slice(1) ?? [0, 0])))
    if (trex[0] === "trex") usual.set(v.getUint32(trex[1] + 4), [12, 16, 20].map((o) => v.getUint32(trex[1] + o)));
  for (const trak of inside(v, moov[1], moov[2])) {
    if (trak[0] !== "trak") continue;
    const hdlr = first(v, trak, "mdia", "hdlr");
    if (!hdlr || name(v, hdlr[1] + 8) !== "vide") continue;
    const [tkhd, mdhd, stbl] = [first(v, trak, "tkhd"), first(v, trak, "mdia", "mdhd"), first(v, trak, "mdia", "minf", "stbl")];
    if (!tkhd || !mdhd || !stbl) continue;
    const id = v.getUint32(tkhd[1] + (v.getUint8(tkhd[1]) === 1 ? 20 : 12));
    const scale = v.getUint32(mdhd[1] + (v.getUint8(mdhd[1]) === 1 ? 20 : 12)) || 1;
    const [width, height] = [v.getUint32(tkhd[2] - 8) / 65536, v.getUint32(tkhd[2] - 4) / 65536];
    const { frames, clock } = samples(v, stbl);
    if (!track || frames.length > track.frames.length) track = { id, scale, width, height, frames, clock, edit: edits(v, first(v, trak, "edts", "elst")) };
  }
  return { track, movie };
}

function edits(v, elst) {
  const out = { from: 0, wait: 0, length: 0 };
  if (!elst) return out;
  const wide = v.getUint8(elst[1]) === 1, step = wide ? 20 : 12;
  for (let i = 0, at = elst[1] + 8; i < v.getUint32(elst[1] + 4) && at + step <= elst[2]; i++, at += step) {
    const length = wide ? long(v, at) : v.getUint32(at);
    const none = v.getInt32(at + (wide ? 8 : 4)) === -1;
    if (none) out.wait += length;
    else return { ...out, from: wide ? long(v, at + 8) : v.getInt32(at + 4), length };
  }
  return out;
}

function samples(v, stbl) {
  const box = Object.fromEntries([...inside(v, stbl[1], stbl[2])].map((b) => [b[0], b]));
  const frames = [];
  let clock = 0;
  const { stsz, stts, ctts, stss } = box;
  if (!stsz || !stts) return { frames, clock };
  const [same, many] = [v.getUint32(stsz[1] + 4), v.getUint32(stsz[1] + 8)];
  const count = same ? many : Math.min(many, (stsz[2] - stsz[1] - 12) >> 2);
  for (let i = 0; i < count; i++) frames.push([0, same || v.getUint32(stsz[1] + 12 + i * 4), !stss]);
  const runs = function* (b) {
    for (let i = 0, at = b[1] + 8; i < v.getUint32(b[1] + 4) && at + 8 <= b[2]; i++, at += 8) yield [v.getUint32(at), at + 4];
  };
  let k = 0;
  for (const [n, at] of runs(stts)) for (let i = 0; i < n && k < count; i++, clock += v.getUint32(at)) frames[k++][0] = clock;
  k = 0;
  if (ctts) for (const [n, at] of runs(ctts)) for (let i = 0; i < n && k < count; i++) frames[k++][0] += v.getInt32(at);
  if (stss) for (let i = 0, at = stss[1] + 8; i < v.getUint32(stss[1] + 4) && at + 4 <= stss[2]; i++, at += 4) if (frames[v.getUint32(at) - 1]) frames[v.getUint32(at) - 1][2] = true;
  return { frames, clock };
}

/** Adds one fragment's frames, and returns where the clock stands after it. */
function fragment(v, traf, id, usual = [0, 0, 0], frames, clock) {
  const tfhd = first(v, traf, "tfhd");
  if (!tfhd || v.getUint32(tfhd[1] + 4) !== id) return clock;
  let [length, size, flags] = usual, at = tfhd[1] + 8;
  const has = v.getUint32(tfhd[1]) & 0xffffff;
  if (has & 0x1) at += 8;
  if (has & 0x2) at += 4;
  if (has & 0x8) [length, at] = [v.getUint32(at), at + 4];
  if (has & 0x10) [size, at] = [v.getUint32(at), at + 4];
  if (has & 0x20) flags = v.getUint32(at);
  const tfdt = first(v, traf, "tfdt");
  if (tfdt) clock = v.getUint8(tfdt[1]) === 1 ? long(v, tfdt[1] + 4) : v.getUint32(tfdt[1] + 4);
  for (const [what, start, end] of inside(v, traf[1], traf[2])) {
    if (what !== "trun") continue;
    const say = v.getUint32(start) & 0xffffff, n = v.getUint32(start + 4);
    let p = start + 8, opening = null;
    if (say & 0x1) p += 4;
    if (say & 0x4) [opening, p] = [v.getUint32(p), p + 4];
    for (let i = 0; i < n && p <= end; i++) {
      let [l, s, f, late] = [length, size, i === 0 && opening !== null ? opening : flags, 0];
      if (say & 0x100) [l, p] = [v.getUint32(p), p + 4];
      if (say & 0x200) [s, p] = [v.getUint32(p), p + 4];
      if (say & 0x400) [f, p] = [v.getUint32(p), p + 4];
      if (say & 0x800) [late, p] = [v.getInt32(p), p + 4];
      frames.push([clock + late, s, !(f & 0x10000)]);
      clock += l;
    }
  }
  return clock;
}

// --- WebM and MKV ----------------------------------------------------------------------------

const ENTER = new Set([0x18538067, 0x1549a966, 0x1654ae6b, 0xae, 0xe0, 0x1f43b675, 0xa0]); // segment, info, tracks, track, its picture, cluster, group

async function matroska(file) {
  const WINDOW = 2 ** 21;
  let from = 0, bytes = new Uint8Array(0);
  const need = async (at, n) => { // makes sure that n bytes from there are at hand
    if (at >= from && at + n <= from + bytes.length) return at - from;
    [from, bytes] = [at, new Uint8Array(await file.slice(at, at + Math.max(WINDOW, n)).arrayBuffer())];
    return 0;
  };
  const number = (i, n) => {
    let x = 0;
    for (let k = 0; k < n; k++) x = x * 256 + (bytes[i + k] ?? 0);
    return x;
  };
  const length = (i) => Math.clz32(bytes[i] || 0) - 23; // of a number that says its own length,
  const value = (i, n) => { // which is what is left without the bit that says so
    let x = bytes[i] & (0xff >> n);
    for (let k = 1; k < n; k++) x = x * 256 + (bytes[i + k] ?? 0);
    return x;
  };
  const frames = [], tracks = [];
  let scale = 1e6, clock = 0, last = null, video = null, track = null;
  for (let at = 0; at < file.size; ) {
    let i = await need(at, 12);
    if (i + 2 > bytes.length) break;
    const idLong = length(i), id = number(i, idLong), sizeLong = length(i + idLong);
    if (idLong > 4 || sizeLong > 8) throw new Error("That file is damaged, or not a WebM or MKV file.");
    const start = at + idLong + sizeLong;
    let size = value(i + idLong, sizeLong);
    if (size === 2 ** (7 * sizeLong) - 1) size = Infinity; // written live: ends where the next one starts
    if (id === 0xae) tracks.push((track = { height: 0, width: 0 }));
    if (ENTER.has(id)) {
      at = start;
      continue;
    }
    if (size === Infinity) throw new Error("That file is damaged, or not a WebM or MKV file.");
    if (size <= 8 && [0x2ad7b1, 0xe7, 0xd7, 0x83, 0xb0, 0xba].includes(id)) {
      i = await need(start, size);
      const x = number(i, size);
      if (id === 0x2ad7b1) scale = x;
      else if (id === 0xe7) clock = x;
      else if (track) track[{ 0xd7: "number", 0x83: "kind", 0xb0: "width", 0xba: "height" }[id]] = x;
    } else if (id === 0x86 && track && size < 64) {
      i = await need(start, size);
      track.codec = String.fromCharCode(...bytes.slice(i, i + size));
    } else if (id === 0xa3 || id === 0xa1) {
      i = await need(start, 12);
      const n = length(i), of = value(i, n);
      video ??= tracks.find((x) => x.kind === 1);
      if (video && of === video.number) {
        const late = (number(i + n, 2) << 16) >> 16;
        last = [((clock + late) * scale) / 1e9, size - n - 3, id === 0xa1 || (bytes[i + n + 2] & 0x80) !== 0];
        // VP8 and VP9 store frames that others build on and that are never shown themselves
        const opening = bytes[i + n + 3];
        let hidden = video.codec === "V_VP8" && !(opening & 0x10);
        if (video.codec === "V_VP9" && !(opening & 0x0a)) { // unless there is a second one in the same block
          i = await need(start + size - 1, 1);
          hidden = (bytes[i] & 0xe0) !== 0xc0;
        }
        if (!hidden) frames.push(last);
      } else last = null;
    } else if (id === 0xfb && last) last[2] = false; // it builds on another frame
    at = start + size;
  }
  return { frames, width: video?.width ?? 0, height: video?.height ?? 0 };
}
