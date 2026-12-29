---
name: usie
description: Universal zero-disk-frame video+audio perception engine (CLI + 13-tool stdio MCP). One install (`yt-dlp` bundled) watches YouTube Live/VOD/Shorts, Instagram public Reels/Posts, 1000+ sites, HLS/RTSP/RTMP, and downloaded/WhatsApp files via `usie watch` / `watch_any_video`. IMMEDIATELY checks `usie doctor` and asks the user for a FREE Gemini or Groq API key when `brain_ready` is false.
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
- **Universal (any video — YouTube Live/VOD/Shorts, Instagram public, WhatsApp/downloaded local files, HLS/RTSP/RTMP):** `usie watch "<url-or-file>"` (or MCP `watch_any_video`).
- Deep chunked local memory (`brain_ready: true`): `usie understand --path "<media-file>"` (or MCP `understand_media`), then `usie query_memory` / `overview` / `find`.
- Lightweight gated live monitoring: `usie live "<url>" --seconds 20 --fps 4` (or MCP `watch_live_stream`).
- Local zero-key mode: `usie open "<media-file>" --profile balanced`, `overview`, `scan`, `inspect <sid> <start_ms> <end_ms>`, `affect`, `find`, `similar`.
- Zero `.jpg`/`.png` frame folders; cite exact timestamps & `limitations` honestly.
