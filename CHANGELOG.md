# Changelog

## 0.1.0 (in the making)

First version. A pre-release, 0.1.0a1, is on PyPI since 2026-12-23. The release itself follows
when the held-out test has finished.

- MCP server over stdio with eight tools: index a video, read its overview, get frames for a
  question, a range or a token budget, ask again without repeats, read and search the transcript.
- A small package for npm (`npm/`), so that `npx motus-mcp` starts the same server through uv.
- Command line: `motus frames`, `index`, `overview`, `probe`, `tier0`, `tier1`.
- Frame picker that shortlists by packet size, looks at thumbnails of the shortlist, and spreads
  frames over time and appearance. The first design, an allocator on codec statistics alone, stays
  available as `--picker segments`.
- Speech that matches the question is printed between the frames it was said at.
- Token budgets in the target model's own prices, from published rules or from measurement.
- Benchmark on Video-MME, EgoSchema and synthetic recordings with even sampling, FFmpeg recipes
  and the frame pickers of two published tools, at equal tokens.
- Website (`site/`, not online yet) with a waitlist, a demo that runs MOTUS on your own video in the
  browser, and a challenge: write a better frame picker.
