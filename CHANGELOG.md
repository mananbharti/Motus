# Changelog

What changed for those who use MOTUS. Before 1.0, anything may still change.

## Unreleased

- `npx -y motus-mcp` starts MOTUS as well: a small launcher is on
  [npm](https://www.npmjs.com/package/motus-mcp).
- New documentation: [how MOTUS chooses](docs/how-it-works.md), and a page for the
  [benchmark](bench/README.md).

## 0.1.0a1 (2026-12-23)

The first pre-release.

- MCP server over stdio with eight tools: index a video, read its overview, get frames for a question,
  a range or a token budget, ask again without repeats, read and search the transcript.
- Command line: `motus frames`, `index`, `overview`, `probe`, `tier0`, `tier1`.
- A frame picker that shortlists by packet size, looks at thumbnails of the shortlist, and spreads
  frames over time and appearance. The first design, on codec statistics alone, stays available as
  `--picker segments`.
- Speech that matches the question is printed between the frames it was said at.
- Token budgets in the target model's own prices, from published rules or from measurement.
- A benchmark on Video-MME, EgoSchema and synthetic recordings, against even sampling, FFmpeg recipes
  and the frame pickers of two published tools, at equal tokens.
