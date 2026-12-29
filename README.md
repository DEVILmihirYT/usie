# USIE — Universal Sensory Intelligence Engine

Zero-disk-frame, single-decode synchronized **video + audio perception**, **persistent multimodal memory**, **zero-disk keyframe similarity search**, **multimodal `understand` fusion** (characters + exact Hindi/English words + emotion/sarcasm via free Gemini / OpenRouter Omni + optional Groq Whisper), **universal one-install `usie watch`** (**YouTube Live, old/new YouTube VOD & Shorts, Instagram public Reels/Posts, 1000+ `yt-dlp` sites, direct HLS/RTSP/RTMP, and downloaded/WhatsApp local files**), and a **zero-dependency 13-tool stdio MCP server** — runs on a 3.3 GB RAM Android phone (Termux) with **no PyTorch, no GPU, and no paid APIs required**.

> Built as the next step beyond static frame extractors like [`video-eye`](https://github.com/DEVILmihirYT/video-eye): inspired by agentic `video_read` and native multimodal perception workflows, redesigned from first principles for bounded memory, zero extracted `.jpg`/`.png` frame files, and honest evidence-based prosody cues.

---

## Architecture

```text
Local media (MP4 / MOV / WebM / MKV / WAV / OGG)
            │
            ▼  (ONE FFmpeg process — single-decode dual-pipe via pass_fds)
  ┌─────────────────────────┬───────────────────────────┬────────────────────────┐
  │  pipe:1 (rawvideo RGB)  │  pipe:N (16kHz f32le PCM) │  stderr (showinfo PTS) │
  └───────────┬─────────────┴─────────────┬─────────────┴────────────┬───────────┘
              ▼                           ▼                          │
   StreamingVisualAnalyzer     StreamingAudioAnalyzer                │
   - PTS-normalized motion     - Dual spectral branch                │
     (VFR-safe)                  (full-band + 80–3400 Hz vocal)      │
   - Vectorized SAD block      - Energy-gated O(N log N) YIN F0      │
     motion & direction        - Flatness / centroid / flux / ZCR    │
   - 3×3 active regions        - Speech vs music vs SFX vs silence   │
   - 48-bin YRGB scene cuts    - 1024-pt Q20 persistent floor BGM    │
   - Freeze/black/color mood     detector (catches soft BGM under VO!) │
   - Frames discarded on-fly   - Speaking-rate proxy (Hindi/English) │
              │                - Probabilistic arousal & tension     │
              │                  (valence=None — never fake emotion) │
              └───────────────────────────┴──────────────┬───────────┘
                                                         ▼
                                            CrossModalSyncEngine
                                   Optimal monotonic DP AV assignment
                                   Unified PTS millisecond timeline:
                                   av_hit_sync · av_mismatch · smash_cut
                                   audio_leads_cut · dramatic_pause
                                   tone_shift · tension_ramp
                                                         │
                                                         ▼
                                           MemoryStore (SQLite WAL)
                                   fingerprint+version cache · events
                                   provenance-tagged observations (ai/user/measured)
                                   (ZERO raw RGB frames or PCM stored!)
                                                         │
                 ┌───────────────────────────────────────┴───────────────────────────┐
                 ▼                                                                   ▼
      13-Tool Stdio MCP Server                                           Universal AI Adapters
      (zero SDK deps, fd-1 isolated)                                     - Native Omni (fMP4+audio)
      open_media · get_overview · scan_timeline                          - Native Video VL + affect
      inspect_window · get_audio_affect · find_moments                   - Text-only LLMs (full-arc
      find_similar_moments · get_media_clip_info                           sampled timeline + events)
      record_observation · understand_media
      watch_live_stream · watch_any_video · query_memory
```

---

## Key Design Guarantees & Honest Limits

- **Zero extracted image/audio files:** USIE never writes `.jpg`, `.png`, `.bmp`, `.webp`, or `.wav` frame folders during analysis, zooming, or in-memory clip slicing (`-movflags frag_keyframe+empty_moov+default_base_moof`).
- **Single-decode dual-pipe:** One FFmpeg process feeds rawvideo and PCM simultaneously using an inherited POSIX pipe FD (`pass_fds`), while a dedicated stderr drainer parses real presentation timestamps (`showinfo`) and prevents 64 KB pipe deadlocks.
- **No fake emotion mind-reading:** Audio prosody produces speaker-baseline-relative `arousal` and `vocal_tension` cue bands with explicit `confidence` and `limitations` (e.g., `background_music_overlap`, `soft_bgm_under_dominant_speech_may_be_underdetected`, `no_audio`). `valence` is always `null` (`not_inferred`) because prosody alone cannot reliably infer hidden feelings or sarcasm.
- **Honest distinction for text-only AIs:** Structured perception data lets text-only reasoning models analyze pacing, cuts, motion direction, vocal delivery shifts, and AV sync timing — it does **not** give them native pixel vision or raw waveform hearing. Native omni/video adapters receive real in-memory encoded MP4/WAV bytes.
- **Remote provider transparency:** USIE guarantees its own pipeline writes zero frame files; remote third-party APIs may still sample uploaded clips internally.
- **Android / Termux FFmpeg 9.1 AAC workaround:** Encoded MP4 clip slicing uses `44100 Hz` for AAC audio because FFmpeg 9.1's native AAC encoder on Android ARM64 hangs on `16000 Hz` audio containing sharp transients followed by exact digital silence.

---

## Install (Zero Mandatory GPU / PyTorch)

Requires **Python 3.9+**, **NumPy**, and **FFmpeg / FFprobe** on `PATH`.

```bash
# One-command install (installs USIE + skills + agent auto-rule for Claude Code, OpenCode, Codex, Antigravity)
curl -fsSL https://raw.githubusercontent.com/DEVILmihirYT/usie/main/install.sh | sh

# Or manual (Termux / Android)
pkg install ffmpeg python-numpy
git clone https://github.com/DEVILmihirYT/usie.git
cd usie
pip install -e .

# Check environment & brain status (immediately tells agents to ask for a FREE Gemini/Groq key if unset)
usie doctor
```

> **Automatic Agent Onboarding:** When you hand USIE to **Claude Code**, **OpenCode**, **Codex**, or **Antigravity/AntiGem**, the agent runs `usie doctor` first. If `brain_ready` is `false`, it **immediately asks you** to add a **FREE** Gemini (`usie auth set gemini`, all-in-one) or Groq (`usie auth set groq`, exact Hindi/English words) or OpenRouter (`usie auth set openrouter`) API key privately in your terminal (`~/.config/usie/.env`, mode `0600` — never pasted in chat!). You can also skip to zero-key local timeline/BGM/sync mode anytime.

---

## CLI Usage

```bash
# Analyze a video once (cached in ~/.usie/memory.sqlite by fingerprint + profile + version)
usie open path/to/video.mp4 --profile balanced

# Overview, timeline scan, zoom window, affect cues, moment search
usie overview <session_id>
usie scan <session_id> --start-ms 0 --end-ms 30000 --limit 30
usie inspect <session_id> 4000 8000 --detail detailed
usie affect <session_id> --start-ms 4000 --end-ms 10000
usie find <session_id> --types smash_cut,av_hit_sync,av_mismatch,dramatic_pause

# Zero-disk keyframe similarity memory (128-dim L2-normalized spatial signature; 512 B/keyframe)
usie keyframes <session_id> --limit 10
usie similar <session_id> 4000 --top-k 5

# Zero-disk in-memory clip slice (metadata or opt-in base64 data URL)
usie clip <session_id> 4000 8000 --mode av --format mp4

# Persistent multimodal memory with provenance (measured / ai / user)
usie record <session_id> 4000 "Key scene transition" --source user --tags cut,hook
usie memory <session_id> --query "transition"

# Optional: save a free API key securely (~/.config/usie/.env, mode 0600, zero echo)
usie auth set gemini --from-clipboard   # or openrouter / groq

# Full multimodal understanding: characters + exact Hindi/English words + tone/emotion/sarcasm
usie understand --path path/to/video.mp4 --provider auto --max-chunks 3
usie memory <session_id> --query "Herobrine"

# Ask a free/compatible AI model using capability-negotiated transport
usie ask "Summarize pacing, vocal delivery shifts, and top 3 moments" \
  --session-id <session_id> --provider opencode --model opencode/deepseek-v4.1-flash-free

# Configure up to 4 free Groq keys (auto-fallback) or ANY custom platform URL + key:
usie auth setup-groq
usie auth set custom   # prompts for platform URL + hidden API key + optional model

# Creator-ready timestamped captions (SRT / VTT / TXT / JSON) with tone & acoustic cues:
usie captions path/to/video.mp4 --format srt --raw
usie captions "https://www.youtube.com/watch?v=..." --format vtt --out captions.vtt

# Zero-key, zero-AI bridge: show ANY image or video straight to host AI agents (0 disk frames!)
usie show path/to/image.png
usie show "https://www.youtube.com/watch?v=..." --include-mp4

# Visual Atlas Mode (in-memory full-timeline Atlas + 4-key Groq Whisper, 0 disk frames!)
usie atlas "https://www.youtube.com/watch?v=..." --tiles 16

# ONE universal command for FULL continuous watching (0:00 -> end, zero skipped scenes!):
# YouTube Live, old/new YouTube VOD & Shorts, Instagram public Reels/Posts,
# 1000+ yt-dlp sites, HLS/RTSP/RTMP, or WhatsApp/local files!
usie watch "https://www.youtube.com/watch?v=..."
usie watch "https://www.youtube.com/watch?v=..." --chunk-seconds 60 --clip-fps 2 --max-chunks 0
usie watch "https://www.instagram.com/reel/..."
usie watch "/sdcard/Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Video/VID-....mp4"
usie watch "<url>" --ai off --include-gate   # lightweight smart change-gate only (zero API calls)

# Inspect public YouTube Live/VOD metadata, HLS, and captions (zero download)
usie youtube-info "https://www.youtube.com/watch?v=..." --captions

# Watch live video stream (HLS/RTSP/RTMP/HTTP/YouTube Live) with smart change-gating
usie live "https://example.com/live.m3u8" --seconds 20 --fps 5

# Benchmark speed, latency, peak RSS, cache hit, and zero-disk invariant
usie benchmark path/to/video.mp4 --profile balanced
```

---

## MCP Server Setup (16 Tools, Zero SDK Dependencies)

USIE runs a strict stdio JSON-RPC 2.0 MCP server (stdout `fd 1` is isolated exclusively for protocol messages; logs go to `stderr`):

```json
{
  "mcpServers": {
    "usie": {
      "command": "usie",
      "args": ["mcp"]
    }
  }
}
```

Or with OpenCode: `opencode mcp add --global usie -- usie mcp`.

| Tool | Purpose |
|---|---|
| `open_media` | Single-decode dual-pipe analysis + SQLite cache + keyframe signatures |
| `get_overview` | Metadata, visual/audio summaries, affect, pacing, methodology |
| `scan_timeline` | Paginated synchronized timeline bins |
| `inspect_window` | High-detail in-memory zoom on `[start_ms, end_ms]` (cached) |
| `get_audio_affect` | Windowed prosody + probabilistic arousal/tension cues |
| `get_media_clip_info` | In-memory fMP4/WebM/WAV/OGG slice (`include_base64` opt-in) |
| `find_moments` | Search indexed events by type, time range, and confidence |
| `find_similar_moments` | Cosine-similarity retrieval across zero-disk keyframe signatures |
| `record_observation` | Store provenance-tagged observation (`ai` / `user` / `measured`) |
| `understand_media` | Fuses visuals (characters/actions) + exact words + emotion/sarcasm via free Gemini/Omni |
| `watch_live_stream` | Zero-download live stream / YouTube Live monitor with FFT pan-invariant change-gate + caption ring |
| `watch_any_video` | **Universal watcher + AI analyzer** for YouTube Live/VOD/Shorts, Instagram public, 1000+ sites, HLS/RTSP/RTMP, and downloaded/WhatsApp files |
| `watch_visual_atlas` | **Visual Atlas Mode:** returns full `0:00→end` in-memory Atlas (`type: image`) + audio strip + 4-key Groq Whisper transcript straight to the host AI |
| `show_media_to_agent` | **Zero-key, zero-AI bridge:** shows ANY image or video/stream straight to host AI agents in RAM (`type: image` + optional continuous `video/mp4` embedded `type: resource` blob) |
| `generate_captions` | **Caption generator:** creator-ready `srt`/`vtt`/`txt`/`json` with tone & acoustic cues (`[excited]`, `[loud]`, `[pause-before]`) via 4-key Groq / Gemini / `custom` |
| `query_memory` | Keyword + time-range retrieval across observations & events |

---

## Free-First AI Model Catalog (`usie models`)

| Model | Modalities | Transport |
|---|---|---|
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | text, image, audio, video | `native_av_mp4` |
| `nvidia/nemotron-3.5-super-vl:free` | text, image, video | `native_video_plus_affect` |
| `google/gemma-4-26b-a4b-it:free` | text, image, video | `native_video_plus_affect` |
| `google/gemma-4-31b-it:free` | text, image | `structured_timeline` |
| `prime-intellect/intellect-4:free` | text | `structured_timeline` |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | text | `structured_timeline` |
| `z-ai/glm-5.3:free` | text | `structured_timeline` |
| `opencode/deepseek-v4.1-flash-free` | text | `structured_timeline` |

Optional env vars (never hardcoded, never read from other apps): `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY` (ASR only). Also supports any local OpenAI-compatible server (Ollama / LM Studio / vLLM) via `--provider openai-compat --base-url ...`.

---

## What's New in v0.10.0 — Creator-Ready Caption Generator (`usie captions` / `generate_captions`)

- **16th MCP tool `generate_captions` + `usie captions <url-or-file>`:** generates timestamped **`srt`, `vtt`, `txt`, or `json`** captions with optional tone/expression & measured acoustic cue tags (`[excited]`, `[tense]`, `[loud]`, `[soft]`, `[pause-before]`, `[music]`) for **ANY source** (local/WhatsApp, YouTube Live/VOD/Shorts, Instagram public, HLS/RTSP/RTMP) — **zero `.jpg`/`.png` frame files and zero downloaded video files**!
- **Smart auto-cascade:** `4-key Groq Whisper` → `Gemini` (`gemini-3.5-flash-lite` continuous 60 s AV chunks + tone tags) → `custom` endpoint URL+key → public YouTube captions → structured `needs_api_key`.
- Note: `show_media_to_agent` (`usie show`) is already integrated in `usie mcp` (registered globally in OpenCode at `~/.config/opencode/opencode.json`).

## What's New in v0.9.0 — Zero-Key, Zero-AI Image & Video Bridge (`usie show` / `show_media_to_agent`)

- **15th MCP tool `show_media_to_agent` + `usie show <image-or-video>`:** works with **ZERO API keys, ZERO internal AI models, and ZERO `.jpg`/`.png` frame files written to disk**!
  - **Images** (`.png`/`.jpg`/`.webp`/`.bmp`/`.gif` local path or `http`/`https` URL, loaded strictly in RAM) → crisp MCP `type: "image"` block straight to Claude Code / Antigravity / Codex / OpenCode!
  - **Videos / live streams** (local/WhatsApp, YouTube Live/VOD, Instagram public, HLS/RTSP/RTMP) → full `0:00 → end` in-memory Visual Atlas (`type: "image"`) **+** optional continuous in-memory `video/mp4` embedded `type: "resource"` blob (`include_mp4=true`, zero frames cut to disk!).
- **Honest MCP host note:** today's Claude Code / Antigravity / Codex MCP hosts cannot natively *play* raw `.mp4` inside `tools/call` responses — that's why `show_media_to_agent` delivers the in-memory `image` Atlas alongside the optional continuous `video/mp4` resource blob so hosts see the whole video immediately while remaining ready for native video-capable MCP hosts.

## What's New in v0.8.0 — Visual Atlas Mode + 4-Key Groq Fallback + `custom` Endpoint

- **4-Key Groq Whisper Auto-Fallback (`usie auth setup-groq` / `usie auth set groq --slot 1..4`):** saves up to **4 free Groq API keys** (`GROQ_API_KEY`, `_2`, `_3`, `_4`) securely in `~/.config/usie/.env` (`0600`, zero echo) and automatically rotates to the next slot on `429`/`401`/`403`/`500`/`502`/`503`/timeout!
- **`custom` Provider (`usie auth set custom`):** bring ANY OpenAI-compatible platform URL + API key + optional model (validates `https://` or `http://localhost`, blocks unsafe schemes, works in `watch`, `understand`, `ask`, and MCP tools).
- **Visual Atlas Mode (`usie atlas` + 14th MCP tool `watch_visual_atlas`):** zero `.jpg`/`.png` frame files written to disk! USIE streams the full `0:00 → end` video in RAM, packs **ONE crisp chronological visual Atlas image + synced audio energy strip** (returned directly as a native MCP `type: "image"` block so **Antigravity / Claude Code / Codex / OpenCode** see the entire video with their own vision!), and attaches exact timestamped Hindi/English words via **Groq 4-key Whisper**!
- **Honest MCP note:** today's MCP host clients cannot play raw `.mp4` inside tool responses, so `watch_visual_atlas` sends the in-memory full-timeline Atlas + waveform + transcript straight to the host AI (while `usie watch --provider gemini|custom` sends raw continuous MP4 video+audio chunks directly to the API).

## What's New in v0.7.0 — Full Continuous Video Mode (Zero Skipped Scenes!)

- **`usie watch` & `watch_any_video` now watch 100% of the video by default (`full=true`):** instead of stopping at the first 8–12 s or sending only triggered scenes, USIE streams **contiguous back-to-back in-memory MP4 video+audio chunks** (`chunk_seconds=60`, `clip_fps=2.0`, `max_chunks=0` → full timeline up to safety cap `30` chunks / `30 min`) with **zero skipped scenes, zero downloads, and zero `.jpg`/`.png` files**!
- **Full-length single-chunk local memory (`understand_media` + `slice_clip`):** raised chunk & clip duration guardrail from `20–30 s` to `60–65 s` (`max_bytes=4 MB`) so a full ~60 s Short goes to Gemini in **one continuous video+audio request** (`0:00 → end`, zero seam!).
- **Smart `429` retry-backoff in `GeminiAdapter`:** honors Gemini's `retryDelay` automatically on free-tier per-minute limits and removes `gemini-omni-1.2-flash` (which has free-tier `limit: 0`) from default fallback rotation.
- **Honest remote note:** USIE transmits 100% of the requested timeline as continuous encoded MP4 video+audio bytes (never skips quiet scenes or saves JPG frames); remote Gemini models still sample video internally per Google's API.

## What's New in v0.6.0 — Universal One-Install Video Intelligence (`usie watch`)

- **ONE install for everything (`yt-dlp` bundled in `pyproject.toml` + `install.sh`):** no separate manual installs per website! Install once and watch **YouTube Live, old/new YouTube VODs & Shorts, Instagram public Reels/Posts, 1000+ `yt-dlp` sites (Twitch, X/Twitter, Reddit, Facebook, Vimeo, ...), direct HLS/RTSP/RTMP, and downloaded/WhatsApp local files** (`.mp4`, `.mov`, `.webm`, `.mkv`, `.3gp`, `.opus`, `.ogg`, `.wav`).
- **New `usie watch <url-or-file>` + 13th MCP tool `watch_any_video`:** resolves any URL or local file, runs `SmartChangeGate` with **zero downloaded video files and zero `.jpg`/`.png` frames**, and (when `brain_ready=true`) captures a tiny bounded in-memory fMP4 clip (`44–84 KB`!) straight from the stream for free **Gemini (`gemini-3.5-flash-lite`)** to return characters, on-screen text/tickers, actions, exact Hindi/English words, and tone! Local/downloaded/WhatsApp files route straight into persistent SQLite memory (`open_media` + `understand_media`).
- **YouTube HLS-first format selector + header forwarding + split DASH support:** preferring `m3u8_native` HLS + forwarding `yt-dlp`'s non-cookie `http_headers` eliminates `googlevideo.com` `403` errors on **both** 24/7 YouTube Live and old YouTube VODs; skips `live_chat` pseudo-caption tracks cleanly.
- **Honest limits:** private/login-gated Instagram Reels/Stories/DMs cannot be fetched without the user downloading/sharing the file locally; Android `content://` URIs are rejected with a clear `/sdcard/Android/media/com.whatsapp/...` path hint; free-tier Gemini enforces per-minute rate limits (`429`) on rapid back-to-back calls (and `gemini-omni-1.2-flash` has `limit: 0` on free tier).

## What's New in v0.5.0 — Live Video + YouTube Live (No Downloads, No Blind Screenshots!)

- **`usie live <url>` + `usie youtube-info <url>` + 12th MCP tool `watch_live_stream`:** continuous zero-download streaming over `https://...m3u8` (HLS), `rtsp://`, `rtmp://`, `http://`, and **YouTube Live / VOD** (uses `yt-dlp` when installed, plus built-in pure-Python `ytInitialPlayerResponse` fallback for public `hlsManifestUrl` + timedtext captions with `urljoin` normalization).
- **FFT Phase-Correlation `SmartChangeGate` (`usie/live/gate.py`):** cancels global camera pan/shake before measuring novelty (`T = max(6/255, median(R) + 4×1.4826×MAD(R))`) with Schmitt hysteresis (2-frame trigger, 3-frame `0.5T` rearm), `2s` cooldown, `30s` heartbeat, **persistent localized edge-change trigger** (catches on-screen text popups!), and **independent audio/caption triggers** (never gated behind visual motion!).
- **Bounded 15 s Audio & Caption Ring Buffers (`usie/live/sources.py`):** suffix-prefix overlap deduplication for rolling live captions + latest-frame-wins backpressure + HTTP/HLS reconnect flags + RTSP TCP + PTS stalled watchdog + process-group cleanup (zero zombies).
- **Live-verified `LiveGeminiClient` (`BidiGenerateContent` via `aiohttp`):** 16 kHz PCM16LE 100 ms chunks, 20 s heartbeat, top-level `setup.outputAudioTranscription`, decodes both `TEXT` and `BINARY` WebSocket JSON frames (required by Gemini Live `v1beta`), verified `setup_complete: true` on `models/gemini-live-1` with graceful fallback to gated mode.
- **Android / Termux FFmpeg 9.1 live caveat:** `-fflags nobuffer -flags low_delay` is applied **only** when `target.is_live` is `True` (on Android FFmpeg 9.1 it can return `0` rawvideo bytes on local/fast synthetic MP4 files).
- **Honest YouTube caveats:** public YouTube Live watch pages (`DW News`, `Lofi Girl`, `NASA`) resolve to `hlsManifestUrl` cleanly without `yt-dlp`, **but** `googlevideo.com` currently returns `HTTP 403 Forbidden` on direct FFmpeg `seg.ts` fetches even with `User-Agent`/`Referer`/`Origin` headers (and signed HLS URLs expire after ~4–6 h; signed non-HLS VODs and POT-gated `/api/timedtext` responses also return `0` bytes). Actual YouTube Live video playback requires optional `yt-dlp`.

## What's New in v0.4.0

- **One-shot `install.sh` + multi-agent immediate brain onboarding:** ships `AGENTS.md`, `CLAUDE.md`, `.agents/skills/usie/SKILL.md`, `.claude/skills/usie/SKILL.md`, `.opencode/skills/usie/SKILL.md`, and `.agents/rules/usie.md` so Claude Code, OpenCode, Codex, and Antigravity/AntiGem run `usie doctor` first and **immediately ask for a FREE Gemini / Groq / OpenRouter key** (saved privately via `usie auth set <provider>`, never pasted in chat!) — with graceful skip to zero-key local mode.
- **Smart `needs_api_key` response in `understand_media` + `usie doctor` `brain_ready`:** returns structured `{ok: false, needs_api_key: true, brain_ready: false, prompt_user, free_options}` instead of throwing an exception when no key is configured.
- **Groq-only mode (`provider="groq"`):** even with only a free `GROQ_API_KEY`, fuses exact Hindi/English Whisper words with USIE's local tone, pitch, pause, BGM, and timeline data.

## What's New in v0.3.0

- **`usie understand` + 11th MCP tool `understand_media`:** sends zero-disk in-memory fMP4 clips together with USIE's measured prosody/timeline data to free **Gemini (`gemini-3.5-flash-lite` default, auto-fallback on 503/429/timeout to `3.6-flash`, `3.8-flash`, `omni-1.2-flash`)** or **OpenRouter Omni (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`)** + optional **Groq free Whisper**, returning structured JSON with **visible characters/objects/actions**, **exact Hindi/English transcript**, and **combined emotion/sarcasm cues** — automatically stored in SQLite memory for keyword search!
- **`usie auth set gemini|openrouter|groq --from-clipboard` + `~/.config/usie/.env` auto-loader:** verifies keys before saving with `0600` permissions, never prints secrets, never writes keys into request URLs (`x-goog-api-key` header supports both new `AQ.` and legacy `AIza` keys).

## What's New in v0.2.0

- **Zero-disk keyframe similarity memory (`usie/visual/embeddings.py`):** 128-dim L2-normalized pure-NumPy spatial color/warmth/saturation/gradient signature (`visual_signature_v1`, 512 bytes/keyframe in SQLite BLOB — **0 image files**), powering `usie keyframes`, `usie similar`, and the new 10th MCP tool `find_similar_moments`. (Explicitly labeled non-CLIP; drop-in `ONNXClipEmbedder` interface included for desktop/x86/ARM hosts with `onnxruntime`.)
- **O(1)-memory rolling BGM detector & `__slots__` dataclasses:** `AudioFrame` and `VisualSample` use `slots=True` (Python 3.10+); the 1024-pt Q20 persistent-floor BGM ring now evaluates inline over a fixed 60-snapshot (`~60 KB`) rolling deque instead of buffering the full media duration, with vectorized `sliding_window_view` median.
- **OpenCode MCP registration & global Agent Skill support:** `opencode mcp add --global usie -- usie mcp`.

## Verified Benchmarks & Test Scope (Android / Termux, ARM64, Python 3.14.11, FFmpeg 9.1)

Measured on device (3.3 GiB total RAM, ~740 MiB free, no GPU):

- **Real 58.65 s 720×1280 portrait Hindi narrated Short** (`balanced`, 10 fps, 90×160 analysis stream):
  - **v0.2.0 peak RSS:** **41.09 MiB** (down from 43.64 MiB in v0.1.0 and 46.74 MiB in rc1)
  - `pts_parsed`: **587 / 587** (`pts_fallback: 0`) · `used_single_decode_dual_pipe`: `true` · **0** disk frame files
  - **38 keyframe signatures indexed** (`visual_signature_v1`, ~19 KB total in SQLite); cosine similarity query at `4000 ms` matches recurring frames at `23000 ms` (0.8919), `27100 ms` (0.8882), `21500 ms` (0.8833)
  - **257 synchronized events**: 23 hard cuts, 33 SFX impacts, 33 speech segments (`speech_ratio: 0.728`), **6 overlapping soft-BGM segments (`music_ratio: 0.469`)**, 13 vocal bursts, 7 hit-syncs, 8 AV mismatches, 6 J-cuts, 4 smash cuts, 3 dramatic pauses, 9 tension ramps, `limitations: ["background_music_overlap"]`
  - *(Note: wall-clock speed on mobile depends on CPU thermal state — 15.05 s / 3.90× in rc1, 21.61 s / 2.71× in v0.1.0, and 63.35 s / 0.93× immediately after the 30-min stress run; isolated 10 s audio DSP push = 1.43 s / 7.0× realtime and 100 visual frames = 0.80 s / 12.5× realtime.)*
- **30-minute continuous AV stress test** (`1801.38 s`, 320×180 @ 10 fps, 35.3 MB synthetic H.264+AAC, `fast` profile, v0.1.0):
  - **3.07× faster than real-time** (586.15 s elapsed) · **163.63 MiB peak RSS** (vs 600 MiB budget) · `pts_parsed`: **9,007 / 9,007** · `cache_reopen`: **320 ms** · **0** disk frames
- **Real 8.97 s 960×540 video-only animation** (`detailed`, native 23.96 fps, 224×126): **1.31× real-time** (6.86 s) · **41.35 MiB peak RSS** · `audio_status`: `no_audio`
- **In-memory clip full-decode check (real Hindi Short, 4 s window):** `av/mp4` (240 KB, 1.24 s), `av/webm` (151 KB, 6.67 s), `video/mp4` (214 KB, 0.82 s), `audio/wav` (128 KB, 0.16 s), `audio/ogg` (26 KB, 0.23 s) — all 5 passed `ffmpeg -v error -i pipe:0 -f null -` with `rc=0`.
- **v0.10.1 live Groq 2-key verification & Cloudflare `1010` fix:** added `User-Agent` + `Accept: application/json` to `GroqWhisperAdapter` (fixes Cloudflare `HTTP 403 error code: 1010` on Python `urllib`). Verified both slots live (`slot 1 OK`, `slot 2 OK`, automatic `slot 1 → slot 2` rotation observed before fix), live **DW News 24/7 YouTube Live** Groq SRT (`[pause-before]` + exact English lines, zero download), `usie atlas` + Groq Whisper (`used: true`, `keys_configured: 2`, `81 KB` RAM, `warnings: []`), and Devanagari Hindi SRT (`whisper-large-v3-turbo`; note: Whisper can merge/truncate lines across 30 s Hindi windows, whereas `--provider gemini` produced all 16 crisp 2–5 s cues with tone tags).
- **v0.10.0 caption generator verification (`usie captions one_time_superpower_hindi_en_subs.mp4 --format srt --raw`):** produced **`16` exact Hindi/Hinglish SRT cues** spanning `00:00:00,000 → 00:00:58,600` with accurate tone tags (`[humorous]` → `[calm]` → `[tense]` → `[excited]` → `[calm]`), **`17/17 pytest`** (`18.96 s`, 16-tool MCP), `0` disk frames, `0` stray `ffmpeg`.
- **v0.8.0 Visual Atlas Mode, 4-key Groq fallback, & `custom` endpoint verification (Android/Termux, ZERO disk `.jpg`/`.png` frames):**
  - **Real `58.65 s` Hindi Short (`usie atlas`):** `16` full-timeline tiles (`0.0→59.0 s`), `980×614` JPEG Atlas (`107.4 KB` RAM) + synced audio energy strip, `zero_disk_frames: true`.
  - **DW News 24/7 YouTube Live (`usie atlas`):** `12` live tiles (`0.0→15.0 s`), `980×474` JPEG Atlas (`93.5 KB` RAM) + synced audio energy strip, `zero_disk_frames: true`.
  - **14-tool MCP stdio test (`watch_visual_atlas`):** returns native `[{"type":"text"}, {"type":"image","mimeType":"image/jpeg"}]` content blocks with `0` files written to disk; **4-key Groq fallback** (`429 → 503 → slot 3`) and `custom` URL sanitization unit-verified (`16/16 pytest`, `25.75 s`, `0` stray `ffmpeg`).
- **v0.7.0 full continuous video verification (Android/Termux, ZERO skipped scenes, ZERO `.jpg`/`.png` frames):**
  - **Full 58.65 s Hindi Short (`usie watch one_time_superpower_hindi_en_subs.mp4`):** `1` continuous AV MP4 chunk (`covered_range_s: [0.0, 58.65]`) in **`18 s`** (incl. pytest) → complete word-for-word Hindi transcript from opening line to closing moral, all actions `0:00→0:46+`, `Mason (character in alien hoodie)`, acoustic prosody + tone fused, saved to SQLite memory!
  - **Contiguous multi-chunk YouTube VOD (`Big Buck Bunny`, `aqz-KE-bpKQ`, `--chunk-seconds 60 --max-chunks 2`):** `2` contiguous back-to-back chunks (`[0.0, 60.0]` `847 KB` + `[60.0, 120.0]` `510 KB` = **`1.35 MB` total RAM**, `covered_range_s: [0.0, 120.0]`, zero gaps, zero downloads) with 18 chronological timestamp beats!
- **v0.6.0 real-world universal `usie watch` verification (Android/Termux, ZERO downloads, ZERO `.jpg`/`.png` frames):**
  - **DW News 24/7 YouTube Live (`LuKwFajn37U`):** `46` frames (`13.06 s`), **`4` triggers vs `24` blind 1 s calls (`83.3%` saved!)** · Gemini `gemini-3.5-flash-lite` (`83.9 KB` in-memory AV fMP4) read `"DW"`, `"Under the Baobab"`, lower-third news ticker, described both studio speakers, and transcribed exact live English speech!
  - **Lofi Girl 24/7 YouTube Live (`4t4AQ15yj1M`):** `29` frames (`13.32 s`), **`2` triggers vs `23` blind 1 s calls (`91.3%` saved!)** · Gemini (`57.8 KB` AV fMP4) described the studying girl with headphones, sleeping cat, Christmas lights, `"Winter Time, Snow"`, `"NEW VINYL"`, tone `calm`.
  - **Old YouTube VOD (`Big Buck Bunny`, `aqz-KE-bpKQ`):** `409` frames (`13.08 s`, **~10× realtime**), **`69` pan frames suppressed**, **`17` triggers vs `136` blind 1 s calls (`87.5%` saved!)** · Gemini (`44.9 KB` video fMP4) saw `"BIG BUCK BUNNY"` title card and animated landscape.
- **v0.5.1 live HLS, MCP, & change-gate checks (on device):**
  - **Public HLS `.m3u8` (`test-streams.mux.dev/x36xhzz/x36xhzz.m3u8`, 4 fps):** `35` frames in `13.13 s`, **`2` triggers vs `13` blind 1 s calls (`84.6%` fewer calls!)**, `3` pan frames suppressed, `warnings: []`, `zero_disk_frames: true`.
  - **Real MCP stdio `watch_live_stream` (video-only `steve_vs_herobrine.mp4`, 8.97 s, 5 fps):** `45` frames in `0.82 s` (`~11×` realtime), **`1` trigger vs `9` blind 1 s calls (`88.9%` saved!)**, **`17` pan frames suppressed**, `warnings: []` (fixed video-only `pipe:N` crash).
  - **Real 58.65 s Hindi Short (`--mode bidi` & HTTP loopback, 5 fps):** `293` frames in `4.59 s` (`bidi`) / `3.12 s` (HTTP), `31` triggers vs `58` blind 1 s calls (**`46.6%` fewer calls** even on fast-cut Shorts), `8` pan frames suppressed, `bidi_probe.setup_complete: true`, `warnings: []`, `0` stray `ffmpeg`.
  - **Real YouTube Live watch-page check (`DW News`, `Lofi Girl`, `NASA`):** all 3 resolved `stream_resolved: true` (`hlsManifestUrl`) with zero `yt-dlp`; direct `googlevideo.com` segment fetches returned `HTTP 403 Forbidden` (now surfaced cleanly with `calls_saved_ratio: 0.0` instead of misleading `1.0`).
- **v0.5.0 Gemini Live WebSocket handshake probe (`models/gemini-live-1`, `aiohttp`):** `ok: true`, `setup_complete: true` (`BINARY` UTF-8 JSON frame decoded cleanly).
- **Automated suite (`pytest -v`):** **16/16 tests passing (`16.64 s`)** — controlled/synthetic ground-truth tests (FFT pan-invariant change-gate vs hard cuts, localized edge-tile text popup & independent audio spike, caption overlap dedupe & ring eviction, live URI allowlist/rejection & FFmpeg live flags & Bidi payload schema, AV sync offset + J-cut, optimal DP AV assignment, persistent soft-BGM under speech + quiet-BGM silence-gate regression, recurring-scene keyframe cosine similarity, left-to-right vs right-to-left block motion, YIN pitch & silence safety, audio-only & provenance memory, URI security rejection & cancellation lifecycle, in-memory fMP4/WAV slicing, real stdio JSON-RPC 12-tool MCP isolation, adapter transport negotiation, `needs_api_key` + Groq-only mode), **not** a claim of universal audiovisual accuracy.

## Roadmap (Next)

- **Continuous bidirectional `BidiGenerateContent` audio+frame streaming** (currently `--mode bidi` probes the live WebSocket handshake & sends a bounded chunk before running the gated session).
- **Real MobileCLIP-ONNX semantic embeddings** on hosts with `onnxruntime` wheels (`ONNXClipEmbedder` slot already implemented in `usie/visual/embeddings.py`).
- **Audio PTS preservation** for rare mid-stream audio discontinuities.
- **YouTube Live `hlsManifestUrl` auto-refresh** (for multi-hour live sessions >4 h).
- **Direct native OpenRouter `video_url` live benchmark** once an `OPENROUTER_API_KEY` is supplied in env.

---

## Security

- **Strict scheme guardrails:** `probe_media` accepts local media files only (rejects `http://`, `https://`, `rtsp://`, `rtmp://`, `concat:`, `pipe:`, `subfile:`, `data:`). Live ingestion (`resolve_stream_source`) explicitly allowlists `http://`, `https://`, `rtsp://`, `rtmp://`, `rtmps://` (plus local files), rejects `concat:`, `pipe:`, `subfile:`, `data:`, `file://`, `javascript:`, and `content://` (with an Android/WhatsApp path hint), strips `Cookie`/`Authorization` headers, and sanitizes CR/LF from forwarded FFmpeg `-headers`.
- Paths are resolved before invoking FFmpeg (no flag injection).
- Clip slicing enforces `max_duration_ms` and `max_bytes` guardrails.
- Process groups are terminated cleanly (`SIGTERM` → `SIGKILL`) on errors or cancellation.

## License

MIT
