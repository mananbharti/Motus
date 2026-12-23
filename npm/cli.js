#!/usr/bin/env node
// `npx motus-mcp` does what `uvx motus-mcp` does: it starts the MOTUS server, which is written in
// Python, in the version of this package. Standard output belongs to the agent that is listening,
// so everything said here goes to standard error.

import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";

const { version } = JSON.parse(readFileSync(new URL("package.json", import.meta.url), "utf8"));
// npm writes 0.1.0-alpha.1 where Python writes 0.1.0a1
const python = version.replace(
  /-(alpha|beta|rc|dev)\.(\d+)$/,
  (_, kind, n) => ({ alpha: "a", beta: "b", rc: "rc", dev: ".dev" })[kind] + n,
);

const server = spawn("uvx", [`motus-mcp@${python}`, ...process.argv.slice(2)], { stdio: "inherit" });
server.on("error", (e) => {
  console.error(
    e.code === "ENOENT"
      ? "MOTUS is written in Python and starts through uv, which is not on this computer yet.\n" +
          "Install it from https://docs.astral.sh/uv/getting-started/installation/, then try again."
      : `uvx did not start: ${e.message}`,
  );
  process.exit(1);
});
for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(signal, () => server.kill(signal));
server.on("exit", (code) => process.exit(code ?? 1));
