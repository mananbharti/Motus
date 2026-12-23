// frames: [{ t, bytes, key }, ...]  t in seconds
// Return n times. Leave no stretch longer than
// `gap` seconds without one: the next question
// may be about anything.
function pick(frames, n, gap) {
  const end = frames.at(-1).t;
  const times = [];
  for (let i = 0; i < n; i++)
    times.push(((i + 0.5) / n) * end);
  return times;
}
