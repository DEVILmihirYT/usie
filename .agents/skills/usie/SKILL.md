---
name: usie
description: Analyze local video/audio files with zero disk frame extraction using USIE's single-decode dual-pipe engine, cross-modal sync timeline, probabilistic audio prosody cues, SQLite memory, and 9-tool stdio MCP server.
---

# USIE Skill

Use `usie` when you need synchronized audiovisual perception (motion direction, scene cuts, color mood, SFX impacts, speech segments, pitch/arousal/tension cues, AV hit-sync, mismatch, J-cuts, smash cuts, dramatic pauses) **without** extracting JPEG/PNG frame files.

## Workflow
1. Ensure installed: `command -v usie || pip install -e .`
2. Open: `usie open "<media-file>" --profile balanced`
3. Inspect: `usie overview <sid>`, `usie scan <sid>`, `usie find <sid> --types smash_cut,av_hit_sync,av_mismatch,dramatic_pause`
4. Zoom when needed: `usie inspect <sid> <start_ms> <end_ms> --detail detailed`
5. Audio prosody cues: `usie affect <sid> --start-ms <s_ms> --end-ms <e_ms>`
6. Report measured timestamps & `limitations` honestly; never claim definitive hidden emotions from acoustic prosody alone.
