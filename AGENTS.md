# USIE Agent Instructions

When the user shares a local video or audio file and asks about pacing, scene cuts, movement direction, audio delivery/prosody cues, audiovisual sync, hits, pauses, or cross-modal moments:

1. Check `command -v usie` (install with `pip install -e .` if inside this repo).
2. Run `usie open <path> --profile balanced` (zero extracted frame files; cached by content fingerprint + profile + version).
3. Use `overview`, `scan`, `inspect <sid> <start_ms> <end_ms>`, `affect`, `find`, and `query_memory` — or connect via MCP (`usie mcp`).
4. Always cite exact timestamps, distinguish measured cues from inference, keep `valence` as uninferred from prosody alone, and surface `limitations`.
5. Never write `.jpg`/`.png` frame folders unless the user explicitly asks for `video-eye` image frames.
