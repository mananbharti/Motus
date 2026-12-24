#!/usr/bin/env node
// `npx motus-mcp` does what `uvx motus-mcp` does: it starts the MOTUS server, which is written in
// Python, in the version of this package. Standard output belongs to the agent that is listening,
// so everything said here goes to standard error.

import { spawn } from "node:child_process";
import { accessSync, constants, readFileSync, realpathSync } from "node:fs";
import { delimiter, isAbsolute, join } from "node:path";

const { version } = JSON.parse(readFileSync(new URL("package.json", import.meta.url), "utf8"));
// npm writes 0.1.0-alpha.1 where Python writes 0.1.0a1
const python = version.replace(
  /-(alpha|beta|rc|dev)\.(\d+)$/,
  (_, kind, n) => ({ alpha: "a", beta: "b", rc: "rc", dev: ".dev" })[kind] + n,
);

// Windows and npm look for programs in the folder that this was started in before any other, and in
// a project from a stranger anything can lie there under that name.
function installed(program) {
  const file = process.platform === "win32" ? `${program}.exe` : program;
  for (const folder of (process.env.PATH ?? "").split(delimiter)) {
    if (!isAbsolute(folder) || folder.split(/[\\/]/).includes("node_modules")) continue;
    try {
      if (realpathSync(folder) === realpathSync(process.cwd())) continue;
      accessSync(join(folder, file), constants.X_OK);
      return join(folder, file);
    } catch {
      // not in this folder
    }
  }
}

function stop(why) {
  console.error(why);
  process.exit(1);
}

const uvx =
  installed("uvx") ??
  stop(
    "MOTUS is written in Python and starts through uv, which is not on this computer yet.\n" +
      "Install it from https://docs.astral.sh/uv/getting-started/installation/, then try again.",
  );
const server = spawn(uvx, [`motus-mcp@${python}`, ...process.argv.slice(2)], { stdio: "inherit" });
server.on("error", (e) => stop(`uvx did not start: ${e.message}`));
for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(signal, () => server.kill(signal));
server.on("exit", (code) => process.exit(code ?? 1));
