# CLAUDE.md

When this repo is opened or USIE is used, follow [AGENTS.md](AGENTS.md):
- Run `usie doctor` immediately.
- If `brain_ready` is `false`, **immediately ask the user** to add a FREE Gemini (`usie auth set gemini`) or Groq (`usie auth set groq`) API key (hidden terminal input — never paste keys in chat!), or confirm skipping to local-only mode.
- Zero-key, zero-AI bridge for images & videos: `show_media_to_agent` / `usie show "<image-or-video>"` (0 disk frames!).
- Timestamped captions with tone/emotion cues: `generate_captions` / `usie captions "<url-or-file>" --format srt`.
- If `brain_ready` is `true`, use `usie watch "<url-or-file>"` / MCP `watch_any_video` universally, or `watch_visual_atlas` (full `0:00→end` in-memory Atlas + 4-key Groq Whisper straight to your vision!). Add up to 4 free Groq keys via `usie auth setup-groq`, or any custom platform URL+key via `usie auth set custom`.
