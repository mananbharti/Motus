// The n frames with the most bytes in total that
// leave no gap too long: dynamic programming.
function pick(frames, n, gap) {
  const end = frames.at(-1).t, apart = 5;
  const plain = frames.filter((f) => !f.key);
  // The 500 largest, and one a second to fill in.
  const some = new Set(
    [...plain].sort((a, b) => b.bytes - a.bytes).slice(0, 500));
  let last = -1;
  for (const f of plain)
    if (f.t >= last + 1) some.add(f), (last = f.t);
  const all = [...some].sort((a, b) => a.t - b.t);

  // best[i]: the most bytes with all[i] as the last pick
  let best = all.map((f) => (f.t <= gap ? f.bytes : -Infinity));
  const steps = [];
  for (let k = 1; k < n; k++) {
    const from = all.map((f, i) => {
      let j = -1;
      for (let h = i - 1; h >= 0 && f.t - all[h].t <= gap; h--)
        if (f.t - all[h].t >= apart && !(best[h] <= best[j])) j = h;
      return j;
    });
    best = all.map((f, i) => (from[i] < 0 ? -Infinity : best[from[i]] + f.bytes));
    steps.push(from);
  }
  let i = -1;
  all.forEach((f, k) => {
    if (end - f.t <= gap && !(best[k] <= best[i])) i = k;
  });
  const times = [all[i].t];
  for (const from of steps.reverse()) times.push(all[(i = from[i])].t);
  return times;
}
