// The website on this computer: node site/dev.mjs [port]
//
// Runs worker.js as Cloudflare would, with the files in public/ and an SQLite file (dev.db, or
// what WAITLIST_DB names) in place of the D1 database.

import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { readFileSync } from "node:fs";
import { extname, join, normalize } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = fileURLToPath(new URL(".", import.meta.url));
const PUBLIC = join(HERE, "public");
const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json",
  ".woff2": "font/woff2",
  ".webp": "image/webp",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".svg": "image/svg+xml",
  ".mp4": "video/mp4",
  ".txt": "text/plain; charset=utf-8",
};

/** The part of D1's interface that worker.js uses, over an SQLite database. */
export function d1(file = ":memory:") {
  const db = new DatabaseSync(file);
  db.exec(readFileSync(join(HERE, "schema.sql"), "utf8"));
  return {
    db,
    prepare(sql) {
      const made = db.prepare(sql);
      const bound = (values) => ({
        bind: (...v) => bound(v),
        first: async () => made.get(...values) ?? null,
        all: async () => ({ results: made.all(...values) }),
        run: async () => ({ success: true, meta: { changes: Number(made.run(...values).changes) } }),
      });
      return bound([]);
    },
  };
}

/** Headers from public/_headers, for the paths they name. */
async function extra(path) {
  const out = {};
  let on = false;
  for (const line of (await readFile(join(PUBLIC, "_headers"), "utf8").catch(() => "")).split("\n")) {
    if (/^\//.test(line)) on = new RegExp("^" + line.trim().replaceAll("*", ".*") + "$").test(path);
    else if (on && line.includes(":")) {
      const at = line.indexOf(":");
      out[line.slice(0, at).trim().toLowerCase()] = line.slice(at + 1).trim();
    }
  }
  return out;
}

async function asset(request) {
  const path = decodeURIComponent(new URL(request.url).pathname);
  const name = normalize(path.endsWith("/") ? path + "index.html" : path);
  let body, status = 200, type = TYPES[extname(name)] ?? "application/octet-stream";
  try {
    if (/^[\\/]_/.test(name)) throw new Error("for Cloudflare, not for visitors");
    body = await readFile(join(PUBLIC, name));
  } catch {
    [body, status, type] = [await readFile(join(PUBLIC, "404.html")).catch(() => "Not found"), 404, TYPES[".html"]];
  }
  const headers = { "content-type": type, "accept-ranges": "bytes", ...(await extra(path)), "cache-control": "no-store" };
  const range = /^bytes=(\d+)-(\d*)$/.exec(request.headers.get("range") ?? "");
  if (status === 200 && range) {  // browsers ask for videos in pieces
    const [from, to] = [Number(range[1]), range[2] ? Number(range[2]) : body.length - 1];
    headers["content-range"] = `bytes ${from}-${to}/${body.length}`;
    return new Response(body.subarray(from, to + 1), { status: 206, headers });
  }
  return new Response(body, { status, headers });
}

export async function serve(port, env) {
  const { default: worker } = await import(pathToFileURL(join(HERE, "worker.js")));
  const server = createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const request = new Request(`http://${req.headers.host}${req.url}`, {
      method: req.method,
      headers: Object.entries(req.headers).filter(([, v]) => typeof v === "string"),
      body: ["GET", "HEAD"].includes(req.method) ? undefined : Buffer.concat(chunks),
    });
    const api = new URL(request.url).pathname.startsWith("/api/");
    const answer = await (api ? worker.fetch(request, env) : asset(request)).catch((e) => {
      console.error(e);
      return new Response("Something broke; see the terminal", { status: 500 });
    });
    res.writeHead(answer.status, Object.fromEntries(answer.headers));
    res.end(req.method === "HEAD" ? undefined : Buffer.from(await answer.arrayBuffer()));
  });
  await new Promise((ready) => server.listen(port, "127.0.0.1", ready));
  return server;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const port = Number(process.argv[2] ?? 8787);
  await serve(port, { DB: d1(process.env.WAITLIST_DB ?? join(HERE, "dev.db")) });
  console.log(`http://localhost:${port}`);
}
