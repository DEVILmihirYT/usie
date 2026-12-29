"""Universal one-command video understanding (`watch_any_video`).

Handles ALL video/audio sources under a single interface with ZERO extracted `.jpg`/`.png` frames
and ZERO downloaded video files:
  - YouTube Live, YouTube old/new VOD, Shorts, youtu.be
  - Instagram public Reels / Posts / IGTV (honest message for private/login-gated content)
  - 1000+ web video sites supported by bundled `yt-dlp`
  - Direct HLS `.m3u8`, `rtsp://`, `rtmp://`, `http://` media streams
  - Local / downloaded / WhatsApp videos & voice notes (`.mp4`, `.mov`, `.webm`, `.mkv`, `.3gp`, `.opus`, `.ogg`, `.wav`)
"""
from __future__ import annotations

import os
from typing import Any, Optional

from ..adapters import (
    GeminiAdapter,
    OpenRouterAdapter,
    PerceptionPack,
    _extract_json_block,
    understand_media,
)
from ..core.engine import USIEEngine
from .session import capture_stream_clip_memory, run_live_session
from .sources import resolve_stream_source


def _select_ai_adapter(provider: str = "auto", model: Optional[str] = None) -> tuple[Optional[Any], str]:
    if provider == "gemini" or (provider == "auto" and os.environ.get("GEMINI_API_KEY")):
        if not os.environ.get("GEMINI_API_KEY"):
            return None, "missing_gemini_api_key"
        return GeminiAdapter(model=model or "gemini-3.5-flash-lite"), "gemini"
    if provider == "openrouter" or (provider == "auto" and os.environ.get("OPENROUTER_API_KEY")):
        if not os.environ.get("OPENROUTER_API_KEY"):
            return None, "missing_openrouter_api_key"
        return OpenRouterAdapter(model=model or "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"), "openrouter"
    return None, "no_multimodal_api_key"


def watch_any_video(
    source: str,
    engine: Optional[USIEEngine] = None,
    seconds: float = 15.0,
    clip_seconds: float = 12.0,
    fps: float = 4.0,
    ai: str = "auto",
    provider: str = "auto",
    model: Optional[str] = None,
    question: Optional[str] = None,
    max_triggers: int = 20,
) -> dict[str, Any]:
    """Resolve, monitor with SmartChangeGate, and optionally AI-understand ANY video/audio source."""
    target = resolve_stream_source(source)

    # Local / downloaded / WhatsApp files -> full persistent SQLite session + understand_media!
    if target.source_type == "local_file" and target.stream_url and ai != "off":
        owns_engine = engine is None
        eng = engine or USIEEngine()
        try:
            opened = eng.open_media(target.stream_url, profile="balanced")
            sid = opened["session_id"]
            und = understand_media(eng, session_id=sid, provider=provider, model=model, max_chunks=3)
            return {
                "ok": bool(und.get("ok", False)),
                "mode": "local_full_memory",
                "source": target.to_dict(),
                "session_id": sid,
                "overview": {
                    "duration_ms": opened.get("duration_ms"),
                    "has_audio": opened.get("has_audio"),
                    "event_count": opened.get("event_count"),
                },
                "ai_understanding": und,
                "zero_disk_frames": True,
            }
        finally:
            if owns_engine:
                eng.close()

    # URLs (YouTube Live/VOD/Shorts, Instagram public, HLS/RTSP/RTMP, 1000+ yt-dlp sites)
    # or local files with ai="off".
    live_res = run_live_session(
        target,
        max_seconds=max(2.0, min(float(seconds), 120.0)),
        fps=max(1.0, min(float(fps), 10.0)),
        max_triggers=int(max_triggers),
    )
    out: dict[str, Any] = {
        "ok": bool(target.stream_url and live_res.gate_stats.get("frames_seen", 0) > 0),
        "mode": "stream_live_zero_download",
        "source": target.to_dict(),
        "duration_s": round(live_res.duration_s, 2),
        "trigger_count": len(live_res.events),
        "events": live_res.events,
        "gate_stats": live_res.gate_stats,
        "captions_merged": live_res.captions_merged[:1500],
        "warnings": list(live_res.warnings),
        "ai_understanding": None,
        "zero_disk_frames": True,
    }

    if ai == "off":
        return out
    if not target.stream_url:
        out["ai_understanding"] = {
            "ok": False,
            "reason": "no_playable_stream_url",
            "notes": target.notes,
        }
        return out
    if live_res.gate_stats.get("frames_seen", 0) == 0:
        out["ai_understanding"] = {
            "ok": False,
            "reason": "stream_produced_zero_frames",
            "warnings": live_res.warnings,
        }
        return out

    adapter, pname = _select_ai_adapter(provider=provider, model=model)
    if adapter is None:
        out["ai_understanding"] = {
            "ok": False,
            "needs_api_key": True,
            "reason": pname,
            "prompt_user": (
                "Add a FREE Gemini key (`usie auth set gemini`) or OpenRouter key "
                "(`usie auth set openrouter`) privately in terminal so USIE can recognize "
                "characters, exact Hindi/English words, and emotion/sarcasm from live/URL videos."
            ),
        }
        return out

    try:
        clip = capture_stream_clip_memory(
            target,
            duration_s=max(3.0, min(float(clip_seconds), 20.0)),
            max_dim=360,
            fps=2.0,
            max_bytes=1_500_000,
        )
        q_text = f"\nUser question: {question}\n" if question else ""
        cap_ctx = f"\nLive captions heard: {live_res.captions_merged[:600]}\n" if live_res.captions_merged else ""
        prompt = (
            "You are watching a zero-download video clip streamed from a live or online source "
            f"(type: {target.source_type}, title: {target.title or 'unknown'})."
            f"{q_text}{cap_ctx}"
            "Describe accurately what you see AND hear in STRICT JSON only:\n"
            "{\n"
            '  "summary": "clear 1-3 sentence summary",\n'
            '  "characters_and_objects": ["visible people/characters/objects/setting"],\n'
            '  "on_screen_text": ["exact text/headlines/labels visible"],\n'
            '  "actions": ["key actions happening in this clip"],\n'
            '  "spoken_text": "exact words spoken in original language (empty if none/music only)",\n'
            '  "language": "hi|en|hi-en|none|other",\n'
            '  "emotion_and_tone": "calm|excited|angry|sad|tense|humorous|sarcastic|neutral|mixed|uncertain",\n'
            '  "uncertainties": ["honest limits if blurry, noisy, or ambiguous"]\n'
            "}\n"
            "Never hallucinate words or facts not clearly visible/audible."
        )
        pack = PerceptionPack(
            session_id=f"live_{target.source_type}",
            transport="native_av_mp4",
            prompt_text=prompt,
            clip=clip,
            limitations=list(clip.notes),
        )
        resp = adapter.ask(pack, max_tokens=1000)
        parsed = _extract_json_block(resp.get("answer") or "")
        out["ai_understanding"] = {
            "ok": True,
            "provider": pname,
            "model": resp.get("model"),
            "clip_bytes": len(clip.data),
            "clip_mode": clip.mode,
            "clip_duration_s": round(clip.duration_ms / 1000.0, 2),
            "result": parsed if parsed is not None else {"raw_answer": resp.get("answer")},
        }
    except Exception as exc:
        out["warnings"].append(f"ai_clip_error:{type(exc).__name__}:{str(exc)[:160]}")
        out["ai_understanding"] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
    return out
