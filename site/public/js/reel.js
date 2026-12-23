// The stage behind the page: one tile for every frame of the recording.
//
// The tiles spell a word, then press together into a block (the whole video, start at the near
// end), whose slices then take the height of what each frame weighs in the file. Frames that are
// taken out of it are cards of their own, which fly to wherever the page has a place for them.
//
// Tiles in the word are moved by springs here on the processor; everything else is a matter of
// a few numbers from 0 to 1 that the page sets as it is scrolled, and is worked out in the shader.

const VIEW = 10; // height of the picture in world units, at the distance of the word
const FOV = (30 * Math.PI) / 180;
const FAR = VIEW / 2 / Math.tan(FOV / 2);
const BLOCK = { long: 15, high: 3.3, cut: 0.72 }; // the block, and where its side is cut open
const DEEP = BLOCK.high * (16 / 9) * BLOCK.cut;

const TILES_VERTEX = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
layout(location=0) in vec3 corner;
layout(location=1) in vec3 normal;
layout(location=2) in vec4 tile;   // place in the word, and how far it is turned over
layout(location=3) in vec4 chance; // its number, and three random ones
uniform sampler2D facts; // of every frame: height, picture, looked at, size
uniform mat4 view, proj;
uniform vec2 shift;
uniform vec3 inWord;
uniform float count, drift, block, sky, look, sink, scan, mirror, ground, time;
out vec3 at, face;
out vec2 on;
flat out vec4 fact;
flat out float when, settled, side;
const float PI = 3.14159265;

mat3 turn(float yaw, float pitch) {
  float a = cos(yaw), b = sin(yaw), c = cos(pitch), d = sin(pitch);
  return mat3(a, 0., -b, 0., 1., 0., b, 0., a) * mat3(1., 0., 0., 0., c, d, 0., -d, c);
}

void main() {
  float f = mod(chance.x + drift, count);
  int i = int(f);
  fact = texelFetch(facts, ivec2(i % 60, i / 60), 0);
  when = f / count;
  float k = clamp(block * 1.75 - .75 * (.6 * when + .4 * chance.y), 0., 1.);
  k = k * k * (3. - 2. * k);
  settled = k;
  float away = sin(PI * k);

  // the reading head: turns the word's tiles over as it passes
  float since = scan - when - chance.y * .02;
  float over = max(tile.w, smoothstep(0., .03, since) * (1. - smoothstep(.16, .22, since)));

  float tall = mix(1., .03 + 1.32 * fact.r, sky);
  vec3 slice = vec3(${DEEP.toFixed(4)}, ${BLOCK.high.toFixed(4)} * tall, ${BLOCK.long.toFixed(1)} / count * 1.7);
  mat3 r = turn(mix(over * PI, -PI / 2., k) + away * (chance.z - .5) * 5., away * (chance.w - .5) * 5.);
  vec3 p = r * (corner * mix(inWord, slice, k));
  face = r * normal;

  vec3 there = vec3((when - .5) * ${BLOCK.long.toFixed(1)}, ${(BLOCK.high / 2).toFixed(4)} * (tall - 1.), 0.);
  there.y -= sink * (4.5 + 2. * chance.y);
  vec3 word = tile.xyz;
  word.z += .13 * sin(tile.x * .9 + tile.y * .5 - time * 1.3) + .05 * sin(tile.x * 2.3 + time * 2.1);
  vec3 place = mix(word, there, k);
  place += away * vec3((chance.y - .5) * 5., (chance.z - .35) * 4.5, 1. + chance.w * 6.);
  p += place;
  if (mirror > .5) { p.y = 2. * ground - p.y; face.y = -face.y; }
  at = p;
  on = vec2(corner.x + .5, .5 - corner.y);
  if (abs(normal.x) > .5) on.x = corner.z + .5;
  if (abs(normal.y) > .5) on.y = normal.y > 0. ? .015 : .985;
  // which side of the tile this is: 0 picture, 1 back, 2 cut open, 3 any other
  gl_Position = proj * view * vec4(p, 1.);
  gl_Position.xy += shift * gl_Position.w;
  side = normal.z > .5 ? 0. : normal.z < -.5 ? 1. : normal.x > .5 ? 2. : 3.;
}`;

const TILES_FRAGMENT = `#version 300 es
precision highp float; precision highp int;
in vec3 at, face;
in vec2 on;
flat in float side, when, settled;
flat in vec4 fact;
uniform sampler2D pictures, slit;
uniform vec3 ground3; // the colour of the page behind
uniform float sky, look, sink, mirror, ground, lod;
out vec4 colour;

vec3 picture(vec2 p) {
  float k = fact.g;
  vec2 cell = vec2(mod(k, 16.), floor(k / 16.));
  p = clamp(p, vec2(.012, .024), vec2(.988, .976));
  return textureLod(pictures, (cell + p) / 16., min(lod, 4.)).rgb;
}
vec3 heat(float x) { // what the file knows of a frame: its size
  vec3 c = mix(vec3(.135, .135, .15), vec3(.95, .16, .08), smoothstep(.12, .5, x));
  return mix(c, vec3(1., .86, .72), smoothstep(.62, 1., x));
}
void main() {
  vec3 c;
  if (side < .5) c = picture(vec2(on.x * mix(1., ${BLOCK.cut}, settled), on.y));
  else if (side < 1.5) c = mix(heat(fact.a), picture(vec2(1. - on.x, on.y)), smoothstep(0., .08, settled));
  else if (side < 2.5) c = mix(picture(vec2(.97, on.y)) * .55, textureLod(slit, vec2(when, on.y), 0.).rgb, settled);
  else c = picture(vec2(on.x * ${BLOCK.cut}, on.y)) * mix(.55, 1., settled);
  vec3 n = normalize(face);
  float light = .80 + .24 * max(n.y, 0.) + .10 * max(-n.x, 0.) - .22 * max(-n.y, 0.);
  c *= mix(1., light, settled);
  // in the skyline the quiet stretches go dark, and then all that is not looked at
  c *= mix(1., .16 + .84 * smoothstep(.1, .7, fact.r), sky * settled);
  c *= mix(1., mix(.2, 1., fact.b), look * settled);
  float gone = sink * settled;
  if (mirror > .5) gone = 1. - (1. - gone) * .30 * exp(-1.1 * (ground - at.y)) * settled;
  c = mix(c, ground3, clamp(gone, 0., 1.));
  colour = vec4(c, 1.);
}`;

const CARD_VERTEX = `#version 300 es
precision highp float;
layout(location=0) in vec3 corner;
layout(location=1) in vec3 normal;
uniform mat4 model, proj;
uniform vec2 shift;
uniform vec4 part;
out vec2 on, uv;
out float light;
flat out float front;
void main() {
  gl_Position = proj * model * vec4(corner, 1.);
  gl_Position.xy += shift * gl_Position.w;
  on = vec2(corner.x + .5, .5 - corner.y);
  uv = mix(part.xy, part.zw, on);
  front = normal.z > .5 ? 1. : 0.;
  light = normal.y > .5 ? .8 : .5;
}`;

const CARD_FRAGMENT = `#version 300 es
precision highp float;
in vec2 on, uv;
in float light;
flat in float front;
uniform sampler2D picture;
uniform float alpha, aspect, corners;
out vec4 colour;
void main() {
  vec3 c = texture(picture, uv).rgb * mix(light, 1., front);
  vec2 q = (abs(on - .5) - .5) * vec2(aspect, 1.) + corners;
  float d = length(max(q, 0.)) - corners;
  float w = fwidth(d) + 1e-5;
  float a = front > .5 && corners > 0. ? 1. - smoothstep(-w, w, d) : 1.;
  a *= alpha;
  colour = vec4(c * a, a);
}`;

// --- a little arithmetic -------------------------------------------------------------------

export const ease = (k) => (k <= 0 ? 0 : k >= 1 ? 1 : k * k * (3 - 2 * k));
const mix = (a, b, k) => a + (b - a) * k;

function perspective(aspect) {
  const f = 1 / Math.tan(FOV / 2), [near, far] = [0.5, 120];
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, (2 * far * near) / (near - far), 0];
}

/** Looking at ``to`` from ``away`` units off, turned ``yaw`` to the side and ``up``. */
function orbit(yaw, up, away, to) {
  const [cy, sy, cu, su] = [Math.cos(yaw), Math.sin(yaw), Math.cos(up), Math.sin(up)];
  const x = [cy, 0, -sy], z = [sy * cu, su, cy * cu]; // to the right, towards the eye
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  const eye = to.map((t, i) => t + z[i] * away);
  const dot = (a) => -(a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2]);
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, dot(x), dot(y), dot(z), 1];
}

const through = (m, [x, y, z]) => [0, 1, 2, 3].map((i) => m[i] * x + m[4 + i] * y + m[8 + i] * z + m[12 + i]);

/** The turn of a view matrix as a quaternion, after a turn of ``yaw`` about the upright. */
function turnOf(m, yaw) {
  const [c, s] = [Math.cos(yaw), Math.sin(yaw)];
  const col = (a, b) => [0, 1, 2].map((i) => m[i] * a + m[8 + i] * b);
  const [x, y, z] = [col(c, -s), [m[4], m[5], m[6]], col(s, c)];
  const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = [...x, ...y, ...z];
  const t = xx + yy + zz;
  let q;
  if (t > 0) {
    const r = Math.sqrt(1 + t) * 2;
    q = [(yz - zy) / r, (zx - xz) / r, (xy - yx) / r, r / 4];
  } else if (xx > yy && xx > zz) {
    const r = Math.sqrt(1 + xx - yy - zz) * 2;
    q = [r / 4, (xy + yx) / r, (zx + xz) / r, (yz - zy) / r];
  } else if (yy > zz) {
    const r = Math.sqrt(1 + yy - xx - zz) * 2;
    q = [(xy + yx) / r, r / 4, (yz + zy) / r, (zx - xz) / r];
  } else {
    const r = Math.sqrt(1 + zz - xx - yy) * 2;
    q = [(zx + xz) / r, (yz + zy) / r, r / 4, (xy - yx) / r];
  }
  return q;
}

/** From turn ``a`` to none, ``k`` of the way, as a matrix with size and place put in. */
function pose(a, k, size, place) {
  let q = a[3] < 0 ? a.map((v) => -v) : a;
  q = [q[0] * (1 - k), q[1] * (1 - k), q[2] * (1 - k), mix(q[3], 1, k)];
  const l = Math.hypot(...q) || 1;
  const [x, y, z, w] = q.map((v) => v / l);
  const [sx, sy, sz] = size;
  return [
    (1 - 2 * (y * y + z * z)) * sx, 2 * (x * y + z * w) * sx, 2 * (x * z - y * w) * sx, 0,
    2 * (x * y - z * w) * sy, (1 - 2 * (x * x + z * z)) * sy, 2 * (y * z + x * w) * sy, 0,
    2 * (x * z + y * w) * sz, 2 * (y * z - x * w) * sz, (1 - 2 * (x * x + y * y)) * sz, 0,
    ...place, 1,
  ];
}

const CUBE = (() => {
  const out = [];
  for (const [axis, sign] of [[2, 1], [2, -1], [0, 1], [0, -1], [1, 1], [1, -1]]) {
    const [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
    const corner = (a, b) => {
      const p = [0, 0, 0], n = [0, 0, 0];
      p[axis] = sign / 2;
      p[u] = a * sign;
      p[v] = b;
      n[axis] = sign;
      return [...p, ...n];
    };
    const [a, b, c, d] = [corner(-0.5, -0.5), corner(0.5, -0.5), corner(0.5, 0.5), corner(-0.5, 0.5)];
    out.push(...a, ...b, ...c, ...a, ...c, ...d);
  }
  return new Float32Array(out);
})();

// --- the word --------------------------------------------------------------------------------

export const STAR = "★"; // drawn here, because the page's fonts have none

/** ``n`` places that spell ``text`` as large as fits a box of ``wide`` x ``high``, in reading
 *  order from left to right, and the size of one tile. A word is never broken; where a line
 *  leaves much of the box empty, as on a phone, its letters are drawn up to 1.4 times as tall. */
export function spell(text, wide, high, n, face = "Red Hat Display") {
  const star = text === STAR, size = star ? 500 : 200, gap = 0.79 * size;
  const canvas = document.createElement("canvas");
  let g = canvas.getContext("2d", { willReadFrequently: true });
  const font = `900 ${size}px "${face}", "Arial Black", sans-serif`;
  g.font = font;
  const tight = -0.045 * size;
  const measure = (s) => (star ? 0.76 * size : [...s].reduce((x, c) => x + g.measureText(c).width + tight, -tight));
  const lines = split(text, (line) => wide / measure(line), high / gap);
  const widest = Math.max(...lines.map(measure), 1);
  const empty = (high / wide) * (widest / (0.72 * size)); // lines of capitals that the box has room for
  const tall = star || lines.length > 1 ? 1 : Math.min(1.4, Math.max(1, empty / 2));
  canvas.width = Math.ceil(widest + 24);
  canvas.height = Math.ceil((gap * lines.length + 24) * tall);
  g = canvas.getContext("2d", { willReadFrequently: true });
  g.font = font;
  g.textBaseline = "alphabetic";
  g.scale(1, tall);
  if (star) {
    for (let i = 0; i < 10; i++) {
      const far = (i % 2 ? 0.17 : 0.4) * size, turn = (i * Math.PI) / 5;
      g.lineTo(12 + 0.38 * size + far * Math.sin(turn), 12 + 0.4 * size - far * Math.cos(turn));
    }
    g.fill();
  } else lines.forEach((line, row) => {
    let x = 12;
    for (const c of line) {
      g.fillText(c, x, 12 + gap * row + 0.735 * size);
      x += g.measureText(c).width + tight;
    }
  });
  const { data, width: W, height: H } = g.getImageData(0, 0, canvas.width, canvas.height);
  const ink = (x, y) => x >= 0 && y >= 0 && x < W && y < H && data[((y | 0) * W + (x | 0)) * 4 + 3] > 127;
  let [left, right, top, bottom] = [W, 0, H, 0];
  for (let y = 0; y < H; y += 2)
    for (let x = 0; x < W; x += 2)
      if (ink(x, y)) [left, right, top, bottom] = [Math.min(left, x), Math.max(right, x + 2), Math.min(top, y), Math.max(bottom, y + 2)];
  if (right <= left) return null;
  const scan = (w) => { // cells that the letters cover at least half of
    const h = (w * 9) / 16, found = [];
    const [ox, oy] = [((right - left) % w) / 2, ((bottom - top) % h) / 2];
    for (let x = left + ox; x < right; x += w)
      for (let y = top + oy; y < bottom; y += h) {
        let full = 0;
        for (const u of [0.17, 0.5, 0.83]) for (const v of [0.17, 0.5, 0.83]) full += ink(x + u * w, y + v * h);
        if (full > 4) found.push([x + w / 2, y + h / 2, full]);
      }
    return found;
  };
  let [lo, hi] = [2, 80];
  for (let i = 0; i < 18; i++) {
    const mid = (lo + hi) / 2;
    if (scan(mid).length >= n) lo = mid;
    else hi = mid;
  }
  let cells = scan(lo);
  // a few too many: leave out those that the letters cover least
  const spare = new Set([...cells].sort((a, b) => a[2] - b[2]).slice(0, Math.max(0, cells.length - n)));
  cells = cells.filter((c) => !spare.has(c));
  if (lines.length > 1) cells.sort((a, b) => Math.floor(a[1] / gap) - Math.floor(b[1] / gap) || a[0] - b[0] || a[1] - b[1]);
  while (cells.length < n) cells.push(cells[(Math.random() * cells.length) | 0]);
  const scale = Math.min(wide / (right - left), high / (bottom - top));
  const [mx, my] = [(left + right) / 2, (top + bottom) / 2];
  return {
    places: cells.slice(0, n).map(([x, y]) => [(x - mx) * scale, (my - y) * scale]),
    tile: [lo * scale, (lo * 9 * scale) / 16],
    height: (bottom - top) * scale,
    width: (right - left) * scale,
  };
}

/** The words on one line, or on more where each further line makes the letters a third larger.
 *  ``fits(line)``: how large a line's letters can be; ``most``: how large on one line at best. */
function split(text, fits, most) {
  const words = text.split(" ").filter(Boolean), best = [];
  for (let breaks = 0; breaks < 2 ** Math.max(0, words.length - 1); breaks++) {
    const lines = [words[0] ?? ""];
    words.slice(1).forEach((w, i) => (breaks & (1 << i) ? lines.push(w) : (lines[lines.length - 1] += ` ${w}`)));
    const large = Math.min(most / lines.length, ...lines.map(fits));
    if (!(best[lines.length]?.large >= large)) best[lines.length] = { lines, large };
  }
  return best.reduce((a, b) => (b.large > 1.33 * a.large ? b : a)).lines;
}

// --- the stage -------------------------------------------------------------------------------

function program(gl, vertex, fragment) {
  const p = gl.createProgram();
  for (const [kind, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const s = gl.createShader(kind);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const at = {};
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    const { name } = gl.getActiveUniform(p, i);
    at[name] = gl.getUniformLocation(p, name);
  }
  return { p, at };
}

export function unrun(pairs) {
  const out = [];
  for (let i = 0; i < pairs.length; i += 2) for (let k = 0; k < pairs[i + 1]; k++) out.push(pairs[i]);
  return out;
}

export class Reel {
  /** ``film`` is film/data.json, ``pictures`` the images {frames, slit, start, motus, even}. */
  constructor(canvas, film, pictures) {
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: true });
    if (!gl) throw new Error("no WebGL 2");
    Object.assign(this, { canvas, gl, film, n: film.frames });
    this.set = { block: 0, lower: 0, even: 0, sky: 0, look: 0, keep: 0, pick: 0, lit: 0 };
    this.tiles = program(gl, TILES_VERTEX, TILES_FRAGMENT);
    this.card = program(gl, CARD_VERTEX, CARD_FRAGMENT);
    this.like = unrun(film.like);
    this.weigh();
    this.buffers();
    this.pictures = pictures;
    this.sheet = this.texture(pictures.frames, true);
    this.slit = this.texture(pictures.slit);
    this.start = this.texture(pictures.start, true);
    this.motus = pictures.motus.map((p) => this.texture(p, true));
    this.even = pictures.even.map((p) => this.texture(p, true));
    this.drift = 0;
    this.scan = -0.3;
    this.nextScan = 2.2;
    this.pointer = null;
    this.sharp = 2; // at most so many pixels to a CSS pixel
    this.lean = [0, 0]; // where the pointer is, from -1 to 1 across the page and down it
    this.leant = [0, 0];
  }

  /** What the shader needs to know of every frame. */
  weigh() {
    const { bytes, looked } = this.film, n = this.n;
    const sorted = [...bytes].sort((a, b) => a - b);
    const [lo, hi] = [Math.log(sorted[n >> 1]), Math.log(sorted[n - 1])];
    this.size = bytes.map((b) => Math.min(1, Math.max(0, (Math.log(b) - lo) / (hi - lo))));
    // A slice is thinner than a pixel: give each the height of the largest near it.
    this.high = this.size.map((_, i) => Math.max(...this.size.slice(Math.max(0, i - 4), i + 5)));
    const facts = new Float32Array(60 * 60 * 4);
    const seen = new Float32Array(n);
    for (const i of looked) for (let k = -5; k <= 5; k++) if (seen[i + k] === 0) seen[i + k] = 1;
    for (let i = 0; i < n; i++) facts.set([this.high[i], this.like[i], seen[i], this.size[i]], i * 4);
    this.facts = facts;
  }

  buffers() {
    const { gl, n } = this;
    const [corner, chance] = [gl.createBuffer(), gl.createBuffer()];
    this.moving = gl.createBuffer();
    this.array = gl.createVertexArray();
    gl.bindVertexArray(this.array);
    gl.bindBuffer(gl.ARRAY_BUFFER, corner);
    gl.bufferData(gl.ARRAY_BUFFER, CUBE, gl.STATIC_DRAW);
    for (const [i, off] of [[0, 0], [1, 12]]) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, off);
    }
    const luck = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) luck.set([i, Math.random(), Math.random(), Math.random()], i * 4);
    this.luck = luck;
    this.now = new Float32Array(n * 4); // x, y, z, turned
    this.speed = new Float32Array(n * 4);
    this.goal = new Float32Array(n * 2);
    this.hold = new Float32Array(n); // until when a tile stays turned over
    for (const [i, buffer, data] of [[2, this.moving, this.now], [3, chance, luck]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, i === 2 ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 16, 0);
      gl.vertexAttribDivisor(i, 1);
    }
    this.lone = gl.createVertexArray(); // for cards
    gl.bindVertexArray(this.lone);
    gl.bindBuffer(gl.ARRAY_BUFFER, corner);
    for (const [i, off] of [[0, 0], [1, 12]]) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, off);
    }
    this.table = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.table);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 60, 60, 0, gl.RGBA, gl.FLOAT, this.facts);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
  }

  texture(image, small = false) {
    const { gl } = this, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, small ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    if (small) gl.generateMipmap(gl.TEXTURE_2D);
    return t;
  }

  /** Fits the drawing to the canvas's place on the page. */
  measure(places) {
    const r = this.canvas.getBoundingClientRect();
    if (!r.width || !r.height) return false;
    const dense = Math.min(window.devicePixelRatio || 1, this.sharp);
    const [w, h] = [Math.round(r.width * dense), Math.round(r.height * dense)];
    if (this.canvas.width !== w || this.canvas.height !== h) [this.canvas.width, this.canvas.height] = [w, h];
    Object.assign(this, { box: r, aspect: r.width / r.height, unit: VIEW / r.height, places });
    this.proj = perspective(this.aspect);
    return true;
  }

  /** A rectangle on the page as centre and size in world units, seen from the word's distance. */
  spot(rect) {
    const { box, unit } = this;
    return {
      x: (rect.left + rect.width / 2 - box.left - box.width / 2) * unit,
      y: -(rect.top + rect.height / 2 - box.top - box.height / 2) * unit,
      w: rect.width * unit,
      h: rect.height * unit,
    };
  }

  /** Sends the tiles off to spell something else, from all over if ``first``. */
  write(text, first = false) {
    const at = this.spot(this.places.word);
    const made = spell(text, at.w, at.h, this.n);
    if (!made) return;
    [this.text, this.tile] = [text, made.tile];
    made.places.forEach(([x, y], i) => {
      this.goal[i * 2] = at.x + x;
      this.goal[i * 2 + 1] = at.y + y;
      if (first) {
        const far = 3 + 5 * this.luck[i * 4 + 1], turn = 6.28 * this.luck[i * 4 + 2];
        this.now[i * 4] = at.x + x + Math.cos(turn) * far * 1.6;
        this.now[i * 4 + 1] = at.y + y + Math.sin(turn) * far;
        this.now[i * 4 + 2] = 4 + 9 * this.luck[i * 4 + 3];
        this.now[i * 4 + 3] = 1;
      }
    });
  }

  resized() {
    if (this.text === undefined) return;
    const text = this.text;
    this.write(text);
    for (let i = 0; i < this.n; i++) {
      this.now[i * 4] = this.goal[i * 2];
      this.now[i * 4 + 1] = this.goal[i * 2 + 1];
    }
  }

  /** The pointer passed over the canvas: page coordinates. */
  stroke(x, y, t) {
    const p = this.spot({ left: x, top: y, width: 0, height: 0 });
    this.pointer = { x: p.x, y: p.y, fromX: this.pointer?.x ?? p.x, fromY: this.pointer?.y ?? p.y, t };
  }

  /** A press: tiles turn over in a ring that runs outwards. */
  ring(x, y, t) {
    const p = this.spot({ left: x, top: y, width: 0, height: 0 });
    this.rung = { x: p.x, y: p.y, t };
  }

  springs(t, dt) {
    const { now, speed, goal, hold, luck, n, pointer: p, rung } = this;
    const reach = 0.9, still = 1 - this.set.block;
    if (still <= 0) return;
    const [px, py] = p ? [p.x, p.y] : [1e9, 1e9];
    const [dx, dy] = p ? [(p.x - p.fromX) / dt, (p.y - p.fromY) / dt] : [0, 0];
    const quick = Math.min(1, Math.hypot(dx, dy) / 12);
    const front = rung ? (t - rung.t) * 9 : -1;
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      const stiff = 34 + 60 * luck[j + 1], drag = 2 * Math.sqrt(stiff) * 0.74;
      const [x, y, z] = [now[j], now[j + 1], now[j + 2]];
      let ax = (goal[i * 2] - x) * stiff - speed[j] * drag;
      let ay = (goal[i * 2 + 1] - y) * stiff - speed[j + 1] * drag;
      let az = -z * stiff - speed[j + 2] * drag;
      const [ox, oy] = [x - px, y - py];
      const d2 = ox * ox + oy * oy;
      if (d2 < reach * reach) {
        const near = 1 - Math.sqrt(d2) / reach;
        hold[i] = t + 0.35 + 0.8 * luck[j + 2];
        ax += (dx * 5 + ox * 40) * near * (0.15 + quick);
        ay += (dy * 5 + oy * 40) * near * (0.15 + quick);
        az += (40 + 120 * quick) * near * (luck[j + 3] + 0.2);
      }
      if (rung) {
        const off = Math.abs(Math.hypot(x - rung.x, y - rung.y) - front);
        if (off < 0.5) {
          hold[i] = t + 0.45;
          az += 90 * (0.5 - off);
        }
      }
      speed[j] += ax * dt;
      speed[j + 1] += ay * dt;
      speed[j + 2] += az * dt;
      now[j] += speed[j] * dt;
      now[j + 1] += speed[j + 1] * dt;
      now[j + 2] += speed[j + 2] * dt;
      const turned = hold[i] > t ? 1 : 0;
      now[j + 3] += (turned - now[j + 3]) * Math.min(1, dt * (turned ? 14 : 6));
    }
    if (p) [p.fromX, p.fromY] = [p.x, p.y];
    if (p && t - p.t > 0.12) this.pointer = null;
    if (rung && front > 14) this.rung = null;
  }

  /** The view onto the block, such that it fills the place the page has for it. */
  aim() {
    const { aspect } = this, { block, sky, look } = this.set;
    const slim = Math.min(1, Math.max(0, (1.7 - aspect) / 1.2)); // upright screens see it from the end
    const yaw = mix(mix(-0.5, -1.02, slim), mix(-0.32, -0.86, slim), sky);
    const up = mix(mix(0.3, 0.42, slim), mix(0.2, 0.34, slim), sky) + 0.05 * look;
    const high = BLOCK.high * mix(1, 1.35, sky);
    const ends = [];
    for (const x of [-0.5, 0.5]) for (const y of [0, 1]) for (const z of [-0.5, 0.5]) ends.push([x * BLOCK.long, -BLOCK.high / 2 + y * high, z * DEEP]);
    const at = this.spot(between(this.places.block, this.places.low, this.set.lower));
    const seen = (away) => {
      const m = orbit(yaw, up, away, [0, 0, 0]);
      const f = 1 / Math.tan(FOV / 2);
      const on = ends.map((p) => {
        const q = through(m, p);
        return [(q[0] * f) / aspect / -q[2], (q[1] * f) / -q[2]];
      });
      const [xs, ys] = [on.map((p) => p[0]), on.map((p) => p[1])];
      return [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    };
    const [wide, tall] = [(at.w / VIEW / aspect) * 2, (at.h / VIEW) * 2];
    let [lo, hi] = [11, 90];
    for (let i = 0; i < 16; i++) {
      const mid = (lo + hi) / 2, [a, b, c, d] = seen(mid);
      if (b - a > wide || d - c > tall) lo = mid;
      else hi = mid;
    }
    const [a, b, c, d] = seen(hi);
    const to = [(at.x / VIEW / aspect) * 2 - (a + b) / 2, (at.y / VIEW) * 2 - (c + d) / 2];
    const k = ease(block), sway = mix(0.11, 0.07, k) * (1 - ease(this.set.pick));
    const [left, down] = this.leant;
    return {
      view: orbit(yaw * k + left * sway, up * k + down * sway * 0.8, mix(FAR, hi, k), [0, 0, 0]),
      shift: [to[0] * k, to[1] * k],
    };
  }

  /** Where on the page the top of the block is at a frame, in pixels of the canvas's box. */
  tip(frame, lift = 0) {
    const tall = mix(1, 0.03 + 1.32 * this.high[frame], this.set.sky);
    const p = [(frame / this.n - 0.5) * BLOCK.long, BLOCK.high * (tall - 0.5) + lift, DEEP / 2];
    const q = through(this.view, p);
    const f = 1 / Math.tan(FOV / 2);
    const x = (q[0] * f) / this.aspect / -q[2] + this.shift[0], y = (q[1] * f) / -q[2] + this.shift[1];
    return [((x + 1) / 2) * this.box.width, ((1 - y) / 2) * this.box.height];
  }

  draw(t, dt) {
    const { gl, set } = this;
    const steps = Math.min(12, Math.ceil(dt * 60)); // the same motion on slow machines
    for (let k = 1; k <= steps; k++) this.springs(t - dt + (dt * k) / steps, dt / steps);
    this.drift = (this.drift + dt * this.film.fps * (1 - ease(set.block * 3))) % this.n;
    if (this.scan > 1.3 && t > this.nextScan) this.scan = -0.05;
    this.scan += dt * 0.42;
    if (this.scan > 1.3 && this.nextScan < t) this.nextScan = t + 5;
    this.time = t % 1000;
    this.leant = this.leant.map((v, i) => v + (this.lean[i] - v) * (1 - Math.exp(-dt * 3)));
    const { view, shift } = this.aim();
    Object.assign(this, { view, shift });

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    if (set.pick < 1) this.drawTiles();
    this.drawCards();
  }

  drawTiles() {
    const { gl, set, tile } = this, { p, at } = this.tiles;
    gl.useProgram(p);
    gl.bindVertexArray(this.array);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.moving);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.now);
    [this.table, this.sheet, this.slit].forEach((texture, i) => {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, texture);
    });
    gl.uniform1i(at.facts, 0);
    gl.uniform1i(at.pictures, 1);
    gl.uniform1i(at.slit, 2);
    gl.uniformMatrix4fv(at.view, false, this.view);
    gl.uniformMatrix4fv(at.proj, false, this.proj);
    gl.uniform2fv(at.shift, this.shift);
    gl.uniform3f(at.inWord, tile[0] * 0.9, tile[1] * 0.86, tile[1] * 0.3);
    const page = this.paper();
    gl.uniform3fv(at.ground3, page);
    const ground = -BLOCK.high / 2 - 0.03;
    const wide = (tile[0] / this.unit) * (this.canvas.width / this.box.width);
    const numbers = {
      count: this.n, drift: this.drift, block: set.block, sky: ease(set.sky), look: ease(set.look), sink: ease(set.pick),
      scan: this.scan, time: this.time, ground, lod: Math.max(0, Math.log2(128 / Math.max(wide, 1))) * (1 - set.block),
    };
    for (const [k, v] of Object.entries(numbers)) if (at[k]) gl.uniform1f(at[k], v);
    if (set.block > 0.4) {
      gl.uniform1f(at.mirror, 1);
      gl.frontFace(gl.CW);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, this.n);
      gl.frontFace(gl.CCW);
      gl.clear(gl.DEPTH_BUFFER_BIT);
    }
    gl.uniform1f(at.mirror, 0);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, this.n);
  }

  /** The page's colour behind the stage: dark, until the light goes on under it. */
  paper() {
    const k = ease(this.set.lit);
    return [mix(0.039, 1, k), mix(0.039, 1, k), mix(0.043, 1, k)];
  }

  /** A card on its way from its slice of the block to a rectangle on the page. */
  fly(frame, rect, k, ahead = 0) {
    const tall = mix(1, 0.03 + 1.32 * this.high[frame], this.set.sky);
    const world = [(frame / this.n - 0.5) * BLOCK.long - ahead, BLOCK.high * (tall / 2 - 0.5), 0];
    const from = through(this.view, world);
    // the page's place, at the distance of the word, under the same shift of the picture
    const at = this.spot(rect);
    const to = [at.x - this.shift[0] * (VIEW / 2) * this.aspect, at.y - this.shift[1] * (VIEW / 2), -FAR];
    const e = ease(k), up = Math.sin(Math.PI * e) * 0.9;
    const place = [mix(from[0], to[0], e), mix(from[1], to[1], e) + up, mix(from[2], to[2], e)];
    const size = [mix(DEEP, at.w, e), mix(BLOCK.high * tall, at.h, e), 0.02];
    return pose(turnOf(this.view, -Math.PI / 2), e, size, place);
  }

  drawCards() {
    const { gl, set, places } = this, { p, at } = this.card;
    const cards = [];
    const n = this.film.motus.length;
    const late = (k, i, spread = 0.45) => Math.min(1, Math.max(0, k * (1 + spread) - (spread * i) / n));
    // the first frame, sharp, on the near end of the block
    const cap = Math.min(1, Math.max(0, (set.block - 0.96) * 25)) * (1 - Math.min(1, set.sky * 3));
    if (cap > 0) cards.push([this.fly(0, places.block, 0, 0.012), this.start, [0, 0, BLOCK.cut, 1], cap, 0]);
    if (set.even > 0 && places.even) {
      this.film.even.forEach((frame, i) => {
        const k = late(set.even, i);
        if (k > 0 && places.even[i]) cards.push([this.fly(frame, places.even[i], k), this.even[i], [0, 0, 1, 1], Math.min(1, k * 6)]);
      });
    }
    if (set.look > 0 && places.look) {
      const chosen = new Map(this.film.motus.map((f, i) => [f, i]));
      this.film.looked.forEach((frame, i) => {
        const k = late(set.look, (i * n) / this.film.looked.length, 0.7);
        if (k <= 0) return;
        const mine = chosen.get(frame);
        const c = this.like[frame], x = (c % 16) / 16, y = Math.floor(c / 16) / 16;
        const part = [x + 0.0006, y + 0.0009, x + 1 / 16 - 0.0006, y + 1 / 16 - 0.0009];
        const small = places.look[i];
        if (mine === undefined) {
          const stays = mix(1, 0.22, ease(set.keep)) * (1 - ease(set.pick * 1.6));
          if (stays > 0) cards.push([this.fly(frame, small, k), this.sheet, part, Math.min(1, k * 6) * stays]);
          return;
        }
        const go = ease(late(set.pick, mine));
        const big = places.pick[mine];
        const rect = go > 0 ? between(small, big, go) : small;
        cards.push([this.fly(frame, rect, k), go > 0.02 ? this.motus[mine] : this.sheet, go > 0.02 ? [0, 0, 1, 1] : part, Math.min(1, k * 6)]);
      });
    }
    if (!cards.length) return;
    gl.useProgram(p);
    gl.bindVertexArray(this.lone);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(at.picture, 0);
    gl.uniformMatrix4fv(at.proj, false, this.proj);
    gl.uniform2fv(at.shift, this.shift);
    gl.uniform1f(at.aspect, 16 / 9);
    gl.depthMask(false);
    gl.disable(gl.DEPTH_TEST);
    cards.sort((a, b) => a[0][14] - b[0][14]);
    for (const [model, texture, part, alpha, corners = 0.035] of cards) {
      gl.uniform1f(at.corners, corners);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.uniformMatrix4fv(at.model, false, model);
      gl.uniform4fv(at.part, part);
      gl.uniform1f(at.alpha, alpha);
      gl.drawArrays(gl.TRIANGLES, 0, 36);
    }
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
  }
}

function between(a, b, k) {
  const out = {};
  for (const s of ["left", "top", "width", "height"]) out[s] = mix(a[s], b[s], k);
  return out;
}
