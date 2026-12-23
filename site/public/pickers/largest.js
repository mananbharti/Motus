// The largest frames. Keyframes don't count:
// they repeat the whole picture anyway.
function pick(frames, n, gap) {
  return frames
    .filter((f) => !f.key)
    .sort((a, b) => b.bytes - a.bytes)
    .slice(0, n)
    .map((f) => f.t);
}
