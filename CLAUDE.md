# CLAUDE.md

When this repo is opened or USIE is used, follow [AGENTS.md](AGENTS.md):
- Run `usie doctor` immediately.
- If `brain_ready` is `false`, **immediately ask the user** to add a FREE Gemini (`usie auth set gemini`) or Groq (`usie auth set groq`) API key (hidden terminal input — never paste keys in chat!), or confirm skipping to local-only mode.
- If `brain_ready` is `true`, use `usie understand` / MCP `understand_media` for full zero-disk-frame video+audio understanding, and `usie live` / `usie youtube-info` / MCP `watch_live_stream` for zero-download live streams & YouTube Live.
