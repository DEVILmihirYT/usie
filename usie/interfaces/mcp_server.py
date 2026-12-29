"""Zero-dependency stdio JSON-RPC 2.0 MCP server for USIE.

Stdout isolation guarantee:
  File descriptor 1 is duplicated exclusively for JSON-RPC messages and then
  redirected to stderr so accidental print() calls or library noise can never
  corrupt the MCP protocol stream.

Exposes 10 minimal, token-budgeted tools for continuous agentic perception:
  1. open_media
  2. get_overview
  3. scan_timeline
  4. inspect_window
  5. get_audio_affect
  6. get_media_clip_info
  7. find_moments
  8. find_similar_moments
  9. record_observation
  10. query_memory
"""
from __future__ import annotations

import json
import os
import signal
import sys
import traceback
from pathlib import Path
from typing import Any, Optional

from ..adapters import understand_media
from ..core.config import load_user_env
from ..core.engine import USIEEngine
from ..live import generate_captions, resolve_stream_source, run_live_session, show_media_to_agent, watch_any_video, watch_visual_atlas

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "open_media",
        "description": "Open a local video/audio file using single-decode dual-pipe streaming (zero extracted frame files on disk), fuse visual+audio events into one timeline, and cache in SQLite.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute or relative path to local video/audio file."},
                "profile": {"type": "string", "enum": ["fast", "balanced", "detailed"], "default": "balanced"},
                "persist": {"type": "boolean", "default": True},
                "force_reanalyze": {"type": "boolean", "default": False},
            },
            "required": ["path"],
        },
    },
    {
        "name": "get_overview",
        "description": "Get compact metadata, visual summary, audio prosody/affect summary, pacing metrics, decode telemetry, and methodology for a session.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_id": {"type": "string"}},
            "required": ["session_id"],
        },
    },
    {
        "name": "scan_timeline",
        "description": "Paginated synchronized timeline bins (visual motion/dir/luma/zones + audio RMS/F0/flux/flatness + fused event tags).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "start_ms": {"type": "integer", "default": 0},
                "end_ms": {"type": "integer"},
                "limit": {"type": "integer", "default": 40, "minimum": 1, "maximum": 200},
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "inspect_window",
        "description": "Zoom into a specific time window in memory at higher temporal/spatial detail (cached in SQLite, zero disk frames).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "start_ms": {"type": "integer"},
                "end_ms": {"type": "integer"},
                "detail": {"type": "string", "enum": ["fast", "balanced", "detailed"], "default": "detailed"},
                "include_visual": {"type": "boolean", "default": True},
                "include_audio": {"type": "boolean", "default": True},
                "max_samples": {"type": "integer", "default": 40, "minimum": 5, "maximum": 120},
            },
            "required": ["session_id", "start_ms", "end_ms"],
        },
    },
    {
        "name": "get_audio_affect",
        "description": "Compute window-specific voice prosody and probabilistic affect cue bands (arousal, vocal_tension, valence=null with limitations — never guesses hidden emotions).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "start_ms": {"type": "integer", "default": 0},
                "end_ms": {"type": "integer"},
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "get_media_clip_info",
        "description": "Slice an accurate encoded clip (fMP4/WebM/WAV/OGG) strictly in memory. Returns metadata/sha256 by default so LLM context is not flooded; set include_base64=true for native omni/video clients.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "start_ms": {"type": "integer"},
                "end_ms": {"type": "integer"},
                "mode": {"type": "string", "enum": ["av", "video", "audio"], "default": "av"},
                "format": {"type": "string", "enum": ["mp4", "webm", "wav", "ogg"]},
                "max_dim": {"type": "integer", "default": 480},
                "max_bytes": {"type": "integer", "default": 1500000},
                "include_base64": {"type": "boolean", "default": False},
            },
            "required": ["session_id", "start_ms", "end_ms"],
        },
    },
    {
        "name": "find_moments",
        "description": "Search indexed measured events by type (e.g. scene_cut, motion_burst, direction_change, sfx_impact, vocal_burst, speech_segment, music_segment, silence_gap, dramatic_pause, av_hit_sync, av_mismatch, audio_leads_cut, smash_cut, tension_ramp, tone_shift).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "event_types": {"type": "array", "items": {"type": "string"}},
                "min_confidence": {"type": "number", "default": 0.0},
                "start_ms": {"type": "integer"},
                "end_ms": {"type": "integer"},
                "limit": {"type": "integer", "default": 30, "minimum": 1, "maximum": 200},
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "find_similar_moments",
        "description": "Retrieve visually similar shots/keyframes using cosine similarity over compact in-memory keyframe signatures stored in SQLite (visual_signature_v1 or optional ONNX CLIP; zero disk image files).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "timestamp_ms": {"type": "integer", "description": "Anchor timestamp in ms to match visually similar keyframes against."},
                "top_k": {"type": "integer", "default": 6, "minimum": 1, "maximum": 25},
                "exclude_within_ms": {"type": "integer", "default": 1000},
            },
            "required": ["session_id", "timestamp_ms"],
        },
    },
    {
        "name": "record_observation",
        "description": "Save a provenance-tagged timestamped observation (source='ai'|'user'|'measured') into persistent multimodal memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "start_ms": {"type": "integer"},
                "end_ms": {"type": "integer"},
                "observation": {"type": "string"},
                "source": {"type": "string", "enum": ["ai", "user", "measured"], "default": "ai"},
                "confidence": {"type": "number", "default": 0.75},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["session_id", "start_ms", "observation"],
        },
    },
    {
        "name": "understand_media",
        "description": "Identify visible characters/objects/actions, exact Hindi/English spoken words, and combined emotion/sarcasm cues by sending zero-disk fMP4 clips + USIE prosody to a free multimodal AI (requires GEMINI_API_KEY or OPENROUTER_API_KEY in ~/.config/usie/.env). Saves scenes into SQLite memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "provider": {"type": "string", "enum": ["auto", "gemini", "openrouter", "groq"], "default": "auto"},
                "model": {"type": "string"},
                "start_ms": {"type": "integer", "default": 0},
                "end_ms": {"type": "integer"},
                "chunk_ms": {"type": "integer", "default": 20000},
                "max_chunks": {"type": "integer", "default": 3, "minimum": 1, "maximum": 10},
                "language": {"type": "string"},
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "watch_live_stream",
        "description": "Monitor a live video stream (HLS/RTSP/RTMP/HTTP), YouTube Live URL, or local stream continuously in memory with ZERO downloads and ZERO JPG/PNG frame files. Uses FFT phase-correlation smart change-gating (skips redundant camera-pan frames, catches text popups & audio spikes) + deduplicated caption ring buffer.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "YouTube Live/VOD URL, https://...m3u8, rtsp://, rtmp://, or local file."},
                "max_seconds": {"type": "number", "default": 20.0, "minimum": 1.0, "maximum": 120.0},
                "fps": {"type": "number", "default": 5.0, "minimum": 1.0, "maximum": 10.0},
                "max_triggers": {"type": "integer", "default": 25, "minimum": 1, "maximum": 100},
            },
            "required": ["source"],
        },
    },
    {
        "name": "watch_any_video",
        "description": "Universal zero-disk FULL continuous video watcher & AI analyzer for ANY source: YouTube Live, YouTube old/new VOD & Shorts, Instagram public Reels/Posts, 1000+ yt-dlp sites, direct HLS/RTSP/RTMP, and downloaded/WhatsApp local files. By default (full=true) transmits the ENTIRE timeline in contiguous 60s in-memory MP4 video+audio chunks with zero skipped scenes and zero JPG files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Any YouTube/Instagram/web URL, HLS/RTSP/RTMP stream, or downloaded/WhatsApp file path."},
                "seconds": {"type": "number", "default": 60.0, "minimum": 2.0, "maximum": 300.0},
                "chunk_seconds": {"type": "number", "default": 60.0, "minimum": 5.0, "maximum": 60.0},
                "clip_fps": {"type": "number", "default": 2.0, "minimum": 1.0, "maximum": 10.0},
                "full": {"type": "boolean", "default": True},
                "max_chunks": {"type": "integer", "default": 0, "minimum": 0, "maximum": 30},
                "include_gate": {"type": "boolean", "default": False},
                "ai": {"type": "string", "enum": ["auto", "on", "off"], "default": "auto"},
                "provider": {"type": "string", "enum": ["auto", "gemini", "openrouter", "custom"], "default": "auto"},
                "question": {"type": "string", "description": "Optional specific question about what happens in the video."},
            },
            "required": ["source"],
        },
    },
    {
        "name": "watch_visual_atlas",
        "description": "Visual Atlas Mode (zero disk .jpg/.png files!): streams the FULL 0:00->end video in RAM, packs ONE crisp chronological visual Atlas image + synced audio energy strip (returned directly as an MCP `type: image` block so Antigravity/Claude Code/Codex see the whole video with their own vision!), and adds exact timestamped Hindi/English words via Groq Whisper 4-key auto-fallback (if configured).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Any YouTube/Instagram/web URL, HLS/RTSP/RTMP stream, or downloaded/WhatsApp file path."},
                "tiles": {"type": "integer", "default": 16, "minimum": 4, "maximum": 24},
                "max_seconds": {"type": "number", "default": 120.0, "minimum": 5.0, "maximum": 300.0},
                "language": {"type": "string", "description": "Optional language hint (e.g. hi, en)."},
            },
            "required": ["source"],
        },
    },
    {
        "name": "show_media_to_agent",
        "description": "Zero-key, zero-AI bridge that shows ANY image (.png/.jpg/.webp path or URL) OR video/stream (local/WhatsApp, YouTube Live/VOD, Instagram public, HLS/RTSP/RTMP) straight to the host AI agent (Claude Code, Antigravity, Codex, OpenCode) in RAM with ZERO files cut to disk. Images return as MCP `type: image`; videos return full-timeline Visual Atlas (`type: image`) + optional continuous `video/mp4` embedded `type: resource` blob.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Image path/URL or any video/stream path/URL."},
                "max_dim": {"type": "integer", "default": 1280, "minimum": 64, "maximum": 2048},
                "tiles": {"type": "integer", "default": 16, "minimum": 4, "maximum": 24},
                "max_seconds": {"type": "number", "default": 120.0, "minimum": 5.0, "maximum": 300.0},
                "include_mp4": {"type": "boolean", "default": False},
                "clip_seconds": {"type": "number", "default": 30.0, "minimum": 2.0, "maximum": 60.0},
            },
            "required": ["source"],
        },
    },
    {
        "name": "generate_captions",
        "description": "Generate creator-ready timestamped captions (SRT, VTT, TXT, JSON) with optional expression/tone & measured acoustic cues ([excited], [tense], [loud], [soft], [pause-before]) for ANY video or audio source (local/WhatsApp, YouTube Live/VOD, Instagram public, HLS/RTSP/RTMP). Auto-selects 4-key Groq Whisper -> Gemini -> custom URL+key -> public YouTube captions. Zero .jpg/.png frames on disk.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Any video/audio path or URL."},
                "format": {"type": "string", "enum": ["srt", "vtt", "txt", "json"], "default": "srt"},
                "provider": {"type": "string", "enum": ["auto", "groq", "gemini", "custom", "youtube_captions"], "default": "auto"},
                "language": {"type": "string", "description": "Optional language hint (e.g. hi, en)."},
                "chunk_seconds": {"type": "number", "default": 60.0, "minimum": 10.0, "maximum": 60.0},
                "max_chunks": {"type": "integer", "default": 0, "minimum": 0, "maximum": 30},
                "include_tone_tags": {"type": "boolean", "default": True},
                "out_path": {"type": "string", "description": "Optional file path to save the generated subtitle file."},
            },
            "required": ["source"],
        },
    },
    {
        "name": "query_memory",
        "description": "Retrieve prior observations and measured events matching keywords or a time range, with provenance and timestamps.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "query": {"type": "string"},
                "start_ms": {"type": "integer"},
                "end_ms": {"type": "integer"},
                "source": {"type": "string", "enum": ["ai", "user", "measured"]},
                "limit": {"type": "integer", "default": 30, "minimum": 1, "maximum": 100},
            },
            "required": ["session_id"],
        },
    },
]


def _dispatch_tool(engine: USIEEngine, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "open_media":
        return engine.open_media(
            path=args["path"],
            profile=args.get("profile", "balanced"),
            persist=bool(args.get("persist", True)),
            force_reanalyze=bool(args.get("force_reanalyze", False)),
        )
    if name == "get_overview":
        return engine.get_overview(args["session_id"])
    if name == "scan_timeline":
        return engine.scan_timeline(
            session_id=args["session_id"],
            start_ms=int(args.get("start_ms", 0)),
            end_ms=int(args["end_ms"]) if args.get("end_ms") is not None else None,
            limit=int(args.get("limit", 40)),
        )
    if name == "inspect_window":
        return engine.inspect_window(
            session_id=args["session_id"],
            start_ms=int(args["start_ms"]),
            end_ms=int(args["end_ms"]),
            detail=args.get("detail", "detailed"),
            include_visual=bool(args.get("include_visual", True)),
            include_audio=bool(args.get("include_audio", True)),
            max_samples=int(args.get("max_samples", 40)),
        )
    if name == "get_audio_affect":
        return engine.get_audio_affect(
            session_id=args["session_id"],
            start_ms=int(args.get("start_ms", 0)),
            end_ms=int(args["end_ms"]) if args.get("end_ms") is not None else None,
        )
    if name == "get_media_clip_info":
        clip = engine.get_media_clip(
            session_id=args["session_id"],
            start_ms=int(args["start_ms"]),
            end_ms=int(args["end_ms"]),
            mode=args.get("mode", "av"),
            fmt=args.get("format"),
            max_dim=int(args.get("max_dim", 480)),
            max_bytes=int(args.get("max_bytes", 1_500_000)),
        )
        meta = clip.metadata()
        if bool(args.get("include_base64", False)):
            if not clip.exceeds_budget:
                meta["data_url"] = clip.to_data_url()
            else:
                meta["base64_omitted"] = "exceeds_max_bytes_budget"
        return meta
    if name == "find_moments":
        return engine.find_moments(
            session_id=args["session_id"],
            event_types=args.get("event_types"),
            min_confidence=float(args.get("min_confidence", 0.0)),
            start_ms=int(args["start_ms"]) if args.get("start_ms") is not None else None,
            end_ms=int(args["end_ms"]) if args.get("end_ms") is not None else None,
            limit=int(args.get("limit", 30)),
        )
    if name == "find_similar_moments":
        return engine.find_similar_moments(
            session_id=args["session_id"],
            timestamp_ms=int(args["timestamp_ms"]),
            top_k=int(args.get("top_k", 6)),
            exclude_within_ms=int(args.get("exclude_within_ms", 1000)),
        )
    if name == "record_observation":
        return engine.record_observation(
            session_id=args["session_id"],
            start_ms=int(args["start_ms"]),
            end_ms=int(args["end_ms"]) if args.get("end_ms") is not None else None,
            observation=args["observation"],
            source=args.get("source", "ai"),
            confidence=float(args.get("confidence", 0.75)),
            tags=args.get("tags"),
        )
    if name == "understand_media":
        return understand_media(
            engine,
            session_id=args["session_id"],
            provider=args.get("provider", "auto"),
            model=args.get("model"),
            start_ms=int(args.get("start_ms", 0)),
            end_ms=int(args["end_ms"]) if args.get("end_ms") is not None else None,
            chunk_ms=int(args.get("chunk_ms", 20000)),
            max_chunks=int(args.get("max_chunks", 3)),
            language=args.get("language"),
        )
    if name == "watch_live_stream":
        target = resolve_stream_source(args["source"])
        res = run_live_session(
            target,
            max_seconds=min(float(args.get("max_seconds", 20.0)), 120.0),
            fps=min(float(args.get("fps", 5.0)), 10.0),
            max_triggers=int(args.get("max_triggers", 25)),
        )
        return res.to_dict()
    if name == "watch_any_video":
        return watch_any_video(
            source=args["source"],
            engine=engine,
            seconds=float(args.get("seconds", 60.0)),
            chunk_seconds=float(args.get("chunk_seconds", args.get("clip_seconds", 60.0))),
            fps=float(args.get("fps", 4.0)),
            clip_fps=float(args.get("clip_fps", 2.0)),
            full=bool(args.get("full", True)),
            max_chunks=int(args.get("max_chunks", 0)),
            include_gate=bool(args.get("include_gate", False)),
            ai=str(args.get("ai", "auto")),
            provider=str(args.get("provider", "auto")),
            question=args.get("question"),
        )
    if name == "watch_visual_atlas":
        return watch_visual_atlas(
            source=args["source"],
            tiles=int(args.get("tiles", 16)),
            max_seconds=float(args.get("max_seconds", 120.0)),
            language=args.get("language"),
            include_image_base64=True,
        )
    if name == "show_media_to_agent":
        return show_media_to_agent(
            source=args["source"],
            max_dim=int(args.get("max_dim", 1280)),
            tiles=int(args.get("tiles", 16)),
            max_seconds=float(args.get("max_seconds", 120.0)),
            include_mp4=bool(args.get("include_mp4", False)),
            clip_seconds=float(args.get("clip_seconds", 30.0)),
            include_media_base64=True,
        )
    if name == "generate_captions":
        return generate_captions(
            source=args["source"],
            provider=str(args.get("provider", "auto")),
            language=args.get("language"),
            fmt=str(args.get("format", "srt")),
            chunk_seconds=float(args.get("chunk_seconds", 60.0)),
            max_chunks=int(args.get("max_chunks", 0)),
            include_tone_tags=bool(args.get("include_tone_tags", True)),
            out_path=args.get("out_path"),
        )
    if name == "query_memory":
        return engine.query_memory(
            session_id=args["session_id"],
            query=args.get("query"),
            start_ms=int(args["start_ms"]) if args.get("start_ms") is not None else None,
            end_ms=int(args["end_ms"]) if args.get("end_ms") is not None else None,
            source=args.get("source"),
            limit=int(args.get("limit", 30)),
        )
    raise ValueError(f"Unknown tool: {name}")


def serve_stdio(db_path: str | Path | None = None) -> int:
    """Run the JSON-RPC 2.0 MCP server strictly over stdio."""
    load_user_env()
    # Isolate fd 1 exclusively for JSON-RPC frames; divert accidental stdout to stderr.
    rpc_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    rpc_out = os.fdopen(rpc_fd, "w", buffering=1, encoding="utf-8")

    engine = USIEEngine(db_path=db_path)
    running = [True]

    def _stop(_sig, _frame) -> None:
        running[0] = False

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _stop)
        except (ValueError, OSError):
            pass

    def send(msg: dict[str, Any]) -> None:
        rpc_out.write(json.dumps(msg, separators=(",", ":")) + "\n")
        rpc_out.flush()

    def reply_error(msg_id: Any, code: int, message: str) -> None:
        send({"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}})

    try:
        while running[0]:
            line = sys.stdin.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as e:
                reply_error(None, -32700, f"Parse error: {e}")
                continue

            msg_id = req.get("id")
            method = req.get("method", "")
            params = req.get("params") or {}

            # Notifications (no id) get no response.
            if msg_id is None:
                continue

            try:
                if method == "initialize":
                    send({
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "protocolVersion": PROTOCOL_VERSION,
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "usie", "version": "0.10.0"},
                        },
                    })
                elif method == "ping":
                    send({"jsonrpc": "2.0", "id": msg_id, "result": {}})
                elif method == "tools/list":
                    send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}})
                elif method == "tools/call":
                    tname = params.get("name", "")
                    targs = params.get("arguments") or {}
                    try:
                        out = _dispatch_tool(engine, tname, targs)
                        mcp_content = out.pop("_mcp_content", None) if isinstance(out, dict) else None
                        if mcp_content is not None:
                            content_blocks = mcp_content
                        else:
                            content_blocks = [{"type": "text", "text": json.dumps(out, separators=(",", ":"))}]
                        send({
                            "jsonrpc": "2.0",
                            "id": msg_id,
                            "result": {
                                "content": content_blocks,
                                "isError": False,
                            },
                        })
                    except Exception as exc:
                        send({
                            "jsonrpc": "2.0",
                            "id": msg_id,
                            "result": {
                                "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                                "isError": True,
                            },
                        })
                else:
                    reply_error(msg_id, -32601, f"Method not found: {method}")
            except Exception as exc:  # pragma: no cover - defensive
                sys.stderr.write(traceback.format_exc())
                reply_error(msg_id, -32603, f"Internal error: {exc}")
    finally:
        engine.close()
        try:
            rpc_out.close()
        except OSError:
            pass
    return 0
