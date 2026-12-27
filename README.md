# USIE — Universal Sensory Intelligence Engine

Zero-disk-frame, single-decode synchronized **video + audio perception**, **persistent multimodal memory**, and a **zero-dependency stdio MCP server** that gives any AI model structured eyes, ears, and on-demand media windows — even on a 3.3 GB RAM Android phone (Termux) with **no PyTorch, no GPU, and no mandatory API key**.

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
   - 48-bin YRGB scene cuts    - Speaking-rate proxy (Hindi/English) │
   - Freeze/black/color mood   - Probabilistic arousal & tension     │
   - Frames discarded on-fly     (valence=None — never fake emotion) │
              │                           │                          │
              └───────────────────────────┴──────────────┬───────────┘
                                                         ▼
                                            CrossModalSyncEngine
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
      9-Tool Stdio MCP Server                                            Universal AI Adapters
      (zero SDK deps, fd-1 isolated)                                     - Native Omni (fMP4+audio)
      open_media · get_overview · scan_timeline                          - Native Video VL + affect
      inspect_window · get_audio_affect · find_moments                   - Text-only LLMs (full-arc
      get_media_clip_info · record_observation · query_memory              sampled timeline + events)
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
# Termux / Android
pkg install ffmpeg python-numpy

# Install USIE
git clone https://github.com/DEVILmihirYT/usie.git
cd usie
pip install -e .

# Verify environment
usie doctor
```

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

# Zero-disk in-memory clip slice (metadata or opt-in base64 data URL)
usie clip <session_id> 4000 8000 --mode av --format mp4

# Persistent multimodal memory with provenance (measured / ai / user)
usie record <session_id> 4000 "Key scene transition" --source user --tags cut,hook
usie memory <session_id> --query "transition"

# Ask a free/compatible AI model using capability-negotiated transport
usie ask "Summarize pacing, vocal delivery shifts, and top 3 moments" \
  --session-id <session_id> --provider opencode --model opencode/deepseek-v4.1-flash-free

# Benchmark speed, latency, peak RSS, cache hit, and zero-disk invariant
usie benchmark path/to/video.mp4 --profile balanced
```

---

## MCP Server Setup (9 Tools, Zero SDK Dependencies)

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

| Tool | Purpose |
|---|---|
| `open_media` | Single-decode dual-pipe analysis + SQLite cache |
| `get_overview` | Metadata, visual/audio summaries, affect, pacing, methodology |
| `scan_timeline` | Paginated synchronized timeline bins |
| `inspect_window` | High-detail in-memory zoom on `[start_ms, end_ms]` (cached) |
| `get_audio_affect` | Windowed prosody + probabilistic arousal/tension cues |
| `get_media_clip_info` | In-memory fMP4/WebM/WAV/OGG slice (`include_base64` opt-in) |
| `find_moments` | Search indexed events by type, time range, and confidence |
| `record_observation` | Store provenance-tagged observation (`ai` / `user` / `measured`) |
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

## Verified Benchmarks & Test Scope (Android / Termux, ARM64, Python 3.14.11, FFmpeg 9.1)

Measured on device (3.3 GiB total RAM, ~740 MiB free, no GPU):

- **Real 58.65 s 720×1280 portrait Hindi narrated Short** (`balanced`, 10 fps, 90×160 analysis stream):
  - **3.90× faster than real-time** (15.05 s elapsed)
  - **46.74 MiB peak RSS**
  - First video frame: **103 ms** · First audio sample: **90 ms**
  - `pts_parsed`: **587 / 587** (`pts_fallback: 0`)
  - `used_single_decode_dual_pipe`: `true`
  - Cache reopen: **96 ms**
  - Extracted `.jpg`/`.png`/`.wav` files: **0**
  - Detected 239 synchronized events (23 hard cuts, 31 SFX impacts, 29 speech segments, 11 vocal bursts, 7 hit-syncs, 7 AV mismatches, 5 J-cuts, 3 dramatic pauses, 2 smash cuts, 9 tension ramps)
- **Real 8.97 s 960×540 video-only animation** (`detailed`, native 23.96 fps, 224×126 analysis stream):
  - **1.31× faster than real-time** (6.86 s elapsed) · **41.35 MiB peak RSS**
  - `pts_parsed`: **215 / 215** · `audio_status`: `no_audio` (no crash, no fake cues)
- **Automated suite (`pytest -v`):** 8/8 tests passing — note these are **synthetic / controlled ground-truth tests** (AV sync offset + J-cut, left-to-right vs right-to-left block motion, YIN pitch 125 Hz vs 265 Hz & silence safety, audio-only & provenance memory, URI security rejection & cancellation lifecycle, in-memory fMP4/WAV slicing, real stdio JSON-RPC 9-tool MCP isolation, adapter transport negotiation), **not** a claim of universal audiovisual accuracy.

---

## Security

- Local media files only (`http://`, `https://`, `rtsp://`, `rtmp://`, `concat:`, `pipe:`, `subfile:`, `data:` rejected in `probe_media`).
- Paths are resolved before invoking FFmpeg (no flag injection).
- Clip slicing enforces `max_duration_ms` and `max_bytes` guardrails.
- Process groups are terminated cleanly (`SIGTERM` → `SIGKILL`) on errors or cancellation.

## License

MIT
