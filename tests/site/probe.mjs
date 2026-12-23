// What the website's own code makes of files and numbers, as JSON for tests/test_site.py.
//   node probe.mjs sizes FILE...     node probe.mjs picks CASES.json

import { openAsBlob, readFileSync } from "node:fs";
import { sizes } from "../../site/public/js/boxes.js";
import { choose, even, scout, tokens } from "../../site/public/js/pick.js";

const [what, ...given] = process.argv.slice(2);
const out = [];
if (what === "sizes")
  for (const file of given)
    try {
      const { t, bytes, key, ...rest } = await sizes(await openAsBlob(file));
      out.push({ t: [...t], bytes: [...bytes], key: [...key].map(Number), ...rest });
    } catch (e) {
      out.push({ error: e.message });
    }
else
  for (const { t, bytes, key, n, thumbs, w, h } of JSON.parse(readFileSync(given[0]))) {
    const plan = scout({ t, bytes, key }, n), listed = [...plan.listed];
    const stamps = listed.map((k) => new Uint8Array(Buffer.from(thumbs[k % thumbs.length], "base64")));
    out.push({ listed, picked: [...choose({ t, bytes, key }, n, plan, stamps, w, h)], even: [...even(t, n)], tokens: tokens(320, 180) });
  }
console.log(JSON.stringify(out));
