---
name: usie
description: Universal zero-disk-frame video+audio+image perception engine (CLI + 16-tool stdio MCP). One install (`yt-dlp` bundled) watches YouTube Live/VOD/Shorts, Instagram public, 1000+ sites, HLS/RTSP/RTMP, and downloaded/WhatsApp files. Includes zero-key/zero-AI `show_media_to_agent` (`usie show`), tone-tagged `generate_captions` (`usie captions` SRT/VTT/TXT/JSON), Visual Atlas (`watch_visual_atlas`), 4-key Groq fallback, and `custom` URL+key.
---

# USIE Skill

## First Step (ALWAYS)
1. Ensure installed: `command -v usie || pip install -e .`
2. Run `usie doctor` immediately.
3. If `brain_ready` is `false`, **ask the user RIGHT AWAY** for a FREE API key (never ask them to paste it in chat — tell them to run it in terminal with hidden input):
   - **Gemini Free (all-in-one: characters + words + emotion/sarcasm):** `usie auth set gemini` (https://aistudio.google.com)
   - **Groq Free (exact Hindi/English words + USIE tone/cuts):** `usie auth set groq` (https://console.groq.com)
   - **OpenRouter Free (Omni video+audio):** `usie auth set openrouter` (https://openrouter.ai/keys)
   - If the user says **skip**, proceed immediately with local zero-key analysis below.

## Workflow
- **Zero-key image/video bridge (0 disk frames):** MCP `show_media_to_agent` (or CLI `usie show "<image-or-video>"`).
- **Tone-tagged captions (SRT/VTT/TXT/JSON):** MCP `generate_captions` (or CLI `usie captions "<url-or-file>" --format srt`).
- **Visual Atlas Mode (host AI sees full video with its own vision + 4-key Groq words, 0 disk frames):** MCP `watch_visual_atlas` (or CLI `usie atlas "<url-or-file>"`).
- **Setup 4 free Groq keys (auto-fallback) or custom URL+key:** `usie auth setup-groq` / `usie auth set custom` (hidden terminal input — never paste keys in chat!).
- **Universal (any video — YouTube Live/VOD/Shorts, Instagram public, WhatsApp/downloaded local files, HLS/RTSP/RTMP):** `usie watch "<url-or-file>"` (or MCP `watch_any_video`).
- Deep chunked local memory (`brain_ready: true`): `usie understand --path "<media-file>"` (or MCP `understand_media`), then `usie query_memory` / `overview` / `find`.
- Lightweight gated live monitoring: `usie live "<url>" --seconds 20 --fps 4` (or MCP `watch_live_stream`).
- Local zero-key mode: `usie open "<media-file>" --profile balanced`, `overview`, `scan`, `inspect <sid> <start_ms> <end_ms>`, `affect`, `find`, `similar`.
- Zero `.jpg`/`.png` frame folders; cite exact timestamps & `limitations` honestly.
