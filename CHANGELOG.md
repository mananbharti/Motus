# Changelog

What changed for those who use MOTUS. Before 1.0, anything may still change.

## 0.1.0a2 (2026-12-24)

- Safer with videos, subtitles and addresses from people you don't know: only formats that hold their
  own pictures are opened, only common decoders are used, and size, length and memory have
  [limits][limits]. **Updating is recommended**: `uvx motus-mcp@latest --version`, or
  `npx -y motus-mcp@latest --version`. [SECURITY.md][security] says what MOTUS can reach.
- Damaged files end in an error that says why, or in what can still be read. Recorded broadcasts work
  when their sound changes between mono and stereo on the way.
- Needs PyAV 19.1 (18.1.1 on Python 3.11) and Pillow 13: older versions have known holes.
- The held-out test is done, with two models. On brief events in screen recordings, MOTUS is ahead of
  even sampling and of videoctx's way of choosing frames. Its lead over claude-real-video's is smaller
  and clear in one case of four. On films and everyday clips it makes no difference.
  [The benchmark][bench] has all results, [how long it takes][time], and where MOTUS loses.
- Fewer tokens for text, too: answers come without line breaks and indents, which had made a transcript
  half as long again.
- Long transcripts come in parts: `get_transcript` gives `next_t0` when there is more.
- `get_video_overview` lists the clearest eight changes of a segment and says how many more there are.
  Its `transcript` is now an object with the source, the origin, the number of cues and the language.
- Speech recognition takes an hour of sound at a time. Agents name a Whisper model; a folder with a
  model of your own goes into `$MOTUS_WHISPER_DIR` or, on the command line, into `--whisper-model`,
  as a path with a `/`.
- An index belongs to a file as it was: a file that has changed is indexed anew.
- The cache is readable for its user only, and `delete_index` also deletes what MOTUS downloaded.
- `npx -y motus-mcp` starts MOTUS as well: a small launcher is on
  [npm](https://www.npmjs.com/package/motus-mcp).
- New documentation [on the website](https://motus-mcp.pages.dev/docs), and a page about
  [how MOTUS chooses][how].

[limits]: https://github.com/mananbharti/Motus/blob/main/docs/how-it-works.md#limits
[security]: https://github.com/mananbharti/Motus/blob/main/SECURITY.md
[bench]: https://github.com/mananbharti/Motus/blob/main/bench/README.md
[time]: https://github.com/mananbharti/Motus/blob/main/bench/README.md#how-long-it-takes
[how]: https://github.com/mananbharti/Motus/blob/main/docs/how-it-works.md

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
