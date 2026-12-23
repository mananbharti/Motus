# motus-mcp

**Video input for AI agents, for few tokens.** An MCP server that picks the moments of a video that
a model should see, before any model sees it, on the CPU.

MOTUS is written in Python. This package only starts it, through
[uv](https://docs.astral.sh/uv/getting-started/installation/), which has to be installed:

```
claude mcp add motus -- npx -y motus-mcp
```

or, for hosts with a configuration file:

```json
{ "mcpServers": { "motus": { "command": "npx", "args": ["-y", "motus-mcp"] } } }
```

`uvx motus-mcp` does the same without Node.js. What it does, how well, and what has not been tested:
[github.com/mananbharti/Motus](https://github.com/mananbharti/Motus).
