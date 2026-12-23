// MOTUS's way of choosing frames, for a video in the browser: src/motus/scout.py in JavaScript,
// without the sound and the question. Given the same numbers it makes the same choice, but for
// ties between two frames that are equally far away (tests/test_site.py).

export const SIDE = 64; // longer side of a thumbnail
const BLOCK = 4, CLEAR = 24, BLANK = 2, BIG = 100;
const MOST_KEYS = 128, BURSTS = 32, PER_FRAME = 2, WINDOW = 0.4, APART = 1, SETTLE = 0.6;
const ALIKE = 5, USUAL = 50, GAP = 2.5, BURST = 0.5;

// --- as numpy does it ------------------------------------------------------------------------

const lower = (a, x) => { // where x goes among ascending a, before its equals
  let [lo, hi] = [0, a.length];
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (a[m] < x) lo = m + 1;
    else hi = m;
  }
  return lo;
};
const upper = (a, x) => { // and after its equals
  let [lo, hi] = [0, a.length];
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (a[m] <= x) lo = m + 1;
    else hi = m;
  }
  return lo;
};
const percentile = (values, p) => {
  const a = Float64Array.from(values).sort();
  const at = ((a.length - 1) * p) / 100, i = Math.floor(at);
  return i + 1 < a.length ? a[i] + (a[i + 1] - a[i]) * (at - i) : a[i];
};
const median = (values) => {
  const a = Float64Array.from(values).sort(), m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
};
const round = (x) => { // halves to the even neighbour
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 ? r - 1 : r;
};
const evenly = (size, n) => { // the middles of n steps
  const k = Math.min(n, size), all = Array.from({ length: k }, (_, i) => round(((size - 1) * (2 * i + 1)) / (2 * k)));
  return [...new Set(all)];
};

// --- the choice ------------------------------------------------------------------------------

/** The sizes with every keyframe, which repeats the whole picture, weighing what its neighbours do. */
export function evened(size, key) {
  const s = Float64Array.from(size), plain = [];
  for (let i = 0; i < s.length; i++) if (!key[i]) plain.push(i);
  if (plain.length < 3) return s;
  const usual = median(plain.map((i) => s[i]));
  let next = 0;
  for (let i = 0; i < s.length; i++) {
    if (!key[i]) continue;
    while (next < plain.length && plain[next] < i) next++;
    const [a, b] = [plain[next - 1], plain[next]];
    const [va, vb] = [a, b].map((k) => (k === undefined ? undefined : Math.min(size[k], usual)));
    s[i] = va === undefined ? vb : vb === undefined ? va : va + ((vb - va) * (i - a)) / (b - a);
  }
  return s;
}

/** The moments at which unusually much data arrives, largest first. */
export function bursts(t, size, key, most = 1000) {
  const n = t.length;
  if (n - key.reduce((a, b) => a + (b ? 1 : 0), 0) < 3) return [];
  const s = evened(size, key);
  const total = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) total[i + 1] = total[i] + s[i];
  const from = new Int32Array(n), to = new Int32Array(n), spent = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    from[i] = lower(t, t[i] - WINDOW / 2);
    to[i] = upper(t, t[i] + WINDOW / 2);
    spent[i] = total[to[i]] - total[from[i]];
  }
  const middle = median(spent);
  const wide = 1.4826 * median(spent.map((x) => Math.abs(x - middle))) + 0.05 * middle + 1;
  const z = spent.map((x) => (x - middle) / wide);
  const free = new Uint8Array(n).fill(1), out = [];
  const largest = (a, b) => {
    let m = 0;
    for (let i = a; i < Math.min(b, n); i++) if (s[i] > m) m = s[i];
    return m;
  };
  for (const i of Array.from(z.keys()).sort((a, b) => z[b] - z[a] || a - b)) {
    if (z[i] < 2 || out.length === most) break;
    if (!free[i]) continue;
    free.fill(0, lower(t, t[i] - APART), lower(t, t[i] + APART));
    const calm = 0.2 * largest(from[i], to[i]), end = lower(t, t[i] + SETTLE);
    let after = -1;
    for (let k = i; k < end && after < 0; k++) if (largest(k + 1, k + 4) < calm) after = k;
    out.push({ peak: t[i], after: t[Math.max(after, i)], size: z[i], settled: after >= 0 });
  }
  return out;
}

/** The frames worth a look when n are wanted: keyframes, the outcomes of bursts that no keyframe
 *  shows, and something in every even step. */
export function shortlist(t, key, found, n) {
  let keys = [];
  for (let i = 0; i < t.length; i++) if (key[i]) keys.push(i);
  if (keys.length > MOST_KEYS) {
    const all = keys;
    keys = Array.from({ length: MOST_KEYS }, (_, i) => all[round((i * (all.length - 1)) / (MOST_KEYS - 1))]);
  }
  const shown = keys.map((k) => t[k]), hidden = [];
  for (const b of found) {
    if (hidden.length === Math.max(BURSTS, PER_FRAME * n)) break;
    let until = Infinity;
    for (const c of found) if (c.peak > b.peak && c.size >= 0.3 * b.size && c.peak < until) until = c.peak;
    if (!shown.some((x) => x >= b.after && x < until)) hidden.push(b.after);
  }
  const out = new Set(keys);
  for (const x of hidden) out.add(lower(t, x));
  const length = t[t.length - 1] - t[0];
  for (let i = 0; i < n; i++) {
    const x = t[0] + ((0.5 + i) / n) * length, reach = length / n / 2;
    if (![...out].some((k) => Math.abs(t[k] - x) <= reach)) out.add(Math.max(0, upper(t, x + 1e-3) - 1));
  }
  return [...out].sort((a, b) => a - b);
}

/** How strongly a burst that settled there stands out, for each time, from 0 to 1. */
function stir(at, found) {
  return at.map((x) => {
    let most = 0;
    for (const b of found) {
      const since = x - b.peak;
      if (b.settled && since >= -WINDOW / 2 && since <= APART) most = Math.max(most, Math.min(1, Math.log1p(b.size) / Math.log1p(BIG)));
    }
    return most;
  });
}

/** The mean colours of a thumbnail's blocks, in units of a full change. ``rgb``: 3 bytes a pixel. */
function blocks(rgb, w, h) {
  const [cols, rows] = [Math.ceil(w / BLOCK), Math.ceil(h / BLOCK)], out = new Float32Array(cols * rows * 3);
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      const [x1, y1] = [Math.min(w, (c + 1) * BLOCK), Math.min(h, (r + 1) * BLOCK)];
      const many = (x1 - c * BLOCK) * (y1 - r * BLOCK);
      for (let k = 0; k < 3; k++) {
        let sum = 0;
        for (let y = r * BLOCK; y < y1; y++) for (let x = c * BLOCK; x < x1; x++) sum += rgb[(y * w + x) * 3 + k];
        out[(r * cols + c) * 3 + k] = sum / many / CLEAR;
      }
    }
  return out;
}

/** How much of the picture differs between any two thumbnails, in %. */
export function difference(thumbs, w, h) {
  const parts = thumbs.map((p) => blocks(p, w, h)), n = parts.length;
  const out = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      const [a, b] = [parts[i], parts[j]];
      let sum = 0;
      for (let k = 0; k < a.length; k += 3)
        sum += Math.min(1, Math.max(Math.abs(a[k] - b[k]), Math.abs(a[k + 1] - b[k + 1]), Math.abs(a[k + 2] - b[k + 2])));
      out[i][j] = out[j][i] = (100 * sum) / (a.length / 3);
    }
  return out;
}

/** n of the moments t: one after another, the one farthest from all taken before, in time and
 *  looks, as long as enough frames are left to keep every stretch short. */
export function spread(t, apart, n, span, weight, blank) {
  const many = t.length;
  n = Math.min(n, many);
  if (n < 1) return [];
  const step = Math.max(span[1] - span[0], 1e-9) / n;
  const usual = many > 1 ? percentile(t.slice(1).map((_, i) => apart[i][i + 1]), USUAL) : 0;
  const scale = Math.max(ALIKE, usual);
  const sums = apart.map((row) => row.reduce((a, b) => a + b, 0));
  const typical = sums.indexOf(Math.min(...sums));
  const near = t.map((x, i) => Math.hypot(apart[typical][i] / scale, Math.max((2 * Math.min(x - span[0], span[1] - x)) / step, 0)));
  const free = new Uint8Array(many).fill(1), reach = GAP * step;
  const wanting = (stretch) => Math.max(Math.ceil(stretch / reach - 1e-9) - 1, 0);
  const marks = [span[0] - reach / 2, span[1] + reach / 2], taken = [];
  for (let left = n - 1; left >= 0; left--) {
    let among = t.map((_, i) => free[i] && !blank[i]);
    if (!among.some(Boolean)) among = t.map((_, i) => Boolean(free[i]));
    let all = 0;
    for (let i = 1; i < marks.length; i++) all += wanting(marks[i] - marks[i - 1]);
    const need = t.map((x) => {
      const k = Math.min(Math.max(upper(marks, x), 1), marks.length - 1), [a, b] = [marks[k - 1], marks[k]];
      return all - wanting(b - a) + wanting(x - a) + wanting(b - x);
    });
    const least = Math.min(...need.filter((_, i) => among[i]));
    let [best, far] = [0, -Infinity];
    for (let i = 0; i < many; i++) {
      const d = among[i] && need[i] <= Math.max(left, least) ? near[i] * weight[i] : -1;
      if (d > far) [best, far] = [i, d];
    }
    taken.push(best);
    free[best] = 0;
    marks.splice(lower(marks, t[best]), 0, t[best]);
    for (let i = 0; i < many; i++) near[i] = Math.min(near[i], Math.hypot(apart[best][i] / scale, (t[i] - t[best]) / step));
  }
  return taken.sort((a, b) => a - b);
}

const flat = (rgb) => { // the thumbnail shows nothing
  let [sum, squares] = [0, 0];
  for (const x of rgb) [sum, squares] = [sum + x, squares + x * x];
  return Math.sqrt(Math.max(0, squares / rgb.length - (sum / rgb.length) ** 2)) < BLANK;
};

/** What to look at first: the shortlist for n frames, and the bursts it is based on. */
export function scout(video, n) {
  const { t, bytes, key } = video, found = bursts(t, bytes, key);
  let listed = shortlist(t, key, found, n);
  if (listed.length < n) listed = [...new Set([...listed, ...evenly(t.length, n)])].sort((a, b) => a - b);
  return { found, listed };
}

/** n frames out of those listed, given a thumbnail of each. */
export function choose(video, n, { found, listed }, thumbs, w, h) {
  const { t } = video, at = listed.map((k) => t[k]);
  const weight = stir(at, found).map((x) => 1 + BURST * x);
  const picked = spread(at, difference(thumbs, w, h), n, [t[0], t[t.length - 1]], weight, thumbs.map(flat));
  return picked.map((k) => listed[k]);
}

/** The frames that even sampling would send: those nearest to the middles of n steps. */
export function even(t, n) {
  const length = t[t.length - 1] - t[0], out = new Set();
  for (let i = 0; i < n; i++) {
    const x = t[0] + ((i + 0.5) * length) / n, k = Math.min(lower(t, x), t.length - 1), before = Math.max(k - 1, 0);
    out.add(Math.abs(t[before] - x) <= Math.abs(t[k] - x) ? before : k);
  }
  return [...out].sort((a, b) => a - b);
}

/** What Claude charges for a picture, by its published rule: one token for every 28 pixels
 *  across and down, or part of them. */
export const tokens = (w, h) => Math.ceil(w / 28) * Math.ceil(h / 28);
