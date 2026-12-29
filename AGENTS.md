# USIE Agent Instructions

**FIRST STEP — Always check USIE's brain key right away!**

When the user hands you USIE, installs this repo, or asks you to analyze a video/audio file:

1. Check `command -v usie` (if missing, run `./install.sh` or `pip install -e .`).
2. Run `usie doctor` immediately.
3. **If `brain_ready` is `false`, ask the user STRAIGHT AWAY for a FREE API key (OR use zero-key `watch_visual_atlas` visual Atlas):**
   - **Groq Free 4-Key Fallback (recommended for exact Hindi/English words + visual Atlas):** https://console.groq.com → tell user to run `usie auth setup-groq` (prompts for up to 4 free keys; auto-switches on 429/error!).
   - **Custom Platform URL + API Key:** `usie auth set custom` (user enters their own API base URL + key + optional model).
   - **Gemini Free (all-in-one):** https://aistudio.google.com → `usie auth set gemini` (or `--from-clipboard` on Termux).
   - **OpenRouter Free (free Omni video+audio models):** https://openrouter.ai/keys → `usie auth set openrouter`.
   - **Security rule:** NEVER ask the user to paste an API key into chat. All commands use hidden input and save securely to `~/.config/usie/.env` (`0600`).
   - **Skip option:** If the user explicitly chooses to skip, use `show_media_to_agent` (zero-key, zero-AI image/video bridge in RAM!) or `watch_visual_atlas` (full-timeline in-memory visual Atlas straight to the host AI!) or local zero-key analysis (`usie open`, `overview`, `scan`, `affect`, `find`, `similar`).
4. **If `brain_ready` is `true`:**
   - Use **`usie captions "<url-or-file>" --format srt`** (or MCP **`generate_captions`**) for timestamped Hindi/English captions with tone & acoustic cues!
   - Use **`usie show "<image-or-video>"`** (or MCP **`show_media_to_agent`**) as a zero-key, zero-AI bridge straight to host AI vision!
   - Use **`usie watch "<any-url-or-file>"`** (or MCP **`watch_any_video`**) universally for **YouTube Live, YouTube old/new VOD & Shorts, Instagram public Reels/Posts, downloaded/WhatsApp local files, and direct HLS/RTSP/RTMP**!
   - Use `usie understand --path "<video>"` (or MCP `understand_media`) for deep chunked local memory, and `usie live "<url>"` (`watch_live_stream`) for lightweight gated stream monitoring.
   - Use `usie open`, `overview`, `scan`, `inspect`, `affect`, `find`, `similar`, and `query_memory` for timestamped evidence.
5. Always cite exact timestamps, distinguish measured cues from inference, keep `valence` uninferred in local-only mode, surface `limitations`, and never write `.jpg`/`.png` frame folders.
