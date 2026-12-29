# CLAUDE.md

When this repo is opened or USIE is used, follow [AGENTS.md](AGENTS.md):
- Run `usie doctor` immediately.
- If `brain_ready` is `false`, **immediately ask the user** to add a FREE Gemini (`usie auth set gemini`) or Groq (`usie auth set groq`) API key (hidden terminal input — never paste keys in chat!), or confirm skipping to local-only mode.
- If `brain_ready` is `true`, use `usie watch "<url-or-file>"` / MCP `watch_any_video` universally (YouTube Live/VOD/Shorts, Instagram public, WhatsApp/local files, HLS/RTSP/RTMP), or `usie understand` / `understand_media` for deep chunked local memory.
