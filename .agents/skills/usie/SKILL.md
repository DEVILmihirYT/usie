---
name: usie
description: Zero-disk-frame video+audio perception engine (CLI + 12-tool stdio MCP). IMMEDIATELY checks `usie doctor` and asks the user for a FREE Gemini or Groq API key when `brain_ready` is false so USIE can recognize characters, exact Hindi/English words, and emotion/sarcasm. Supports zero-download live streams & YouTube Live via `usie live` / `watch_live_stream`.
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
- With free brain key (`brain_ready: true`): run `usie understand --path "<media-file>"` (or MCP `understand_media`), then `usie query_memory` / `overview` / `find`.
- Live streams / YouTube Live (zero download): `usie youtube-info "<url>" --captions` or `usie live "<url>" --seconds 20 --fps 5` (or MCP `watch_live_stream`).
- Local zero-key mode: `usie open "<media-file>" --profile balanced`, `overview`, `scan`, `inspect <sid> <start_ms> <end_ms>`, `affect`, `find`, `similar`.
- Zero `.jpg`/`.png` frame folders; cite exact timestamps & `limitations` honestly.
