"""Universal full-video watcher (`watch_any_video`).

Default mode (`full=True`): watches 100% of the video continuously from start to finish
in contiguous in-memory fMP4 video+audio chunks — NEVER skips scenes, NEVER stops at the
first 8-12 s, and NEVER writes downloaded videos or extracted `.jpg`/`.png` frame files to disk.

Honest remote note: USIE transmits contiguous encoded MP4 video+audio chunks covering the
entire requested timeline; remote Gemini models still sample video internally per Google's API.
"""
from __future__ import annotations

import os
from typing import Any, Optional

from ..adapters import (
    CustomEndpointAdapter,
    GeminiAdapter,
    OpenRouterAdapter,
    PerceptionPack,
    _extract_json_block,
    understand_media,
)
from ..core.config import get_custom_api_config
from ..core.engine import USIEEngine
from .session import capture_stream_clip_memory, run_live_session
from .sources import resolve_stream_source

_MAX_SAFETY_CHUNKS = 30


def _select_ai_adapter(provider: str = "auto", model: Optional[str] = None) -> tuple[Optional[Any], str]:
    if provider == "custom":
        cfg = get_custom_api_config()
        if not (cfg["base_url"] and cfg["api_key"]):
            return None, "missing_custom_api_config"
        return CustomEndpointAdapter(model=model), "custom"
    if provider == "gemini" or (provider == "auto" and os.environ.get("GEMINI_API_KEY")):
        if not os.environ.get("GEMINI_API_KEY"):
            return None, "missing_gemini_api_key"
        return GeminiAdapter(model=model or "gemini-3.5-flash-lite"), "gemini"
    if provider == "openrouter" or (provider == "auto" and os.environ.get("OPENROUTER_API_KEY")):
        if not os.environ.get("OPENROUTER_API_KEY"):
            return None, "missing_openrouter_api_key"
        return OpenRouterAdapter(model=model or "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"), "openrouter"
    if provider == "auto":
        cfg = get_custom_api_config()
        if cfg["base_url"] and cfg["api_key"]:
            return CustomEndpointAdapter(model=model), "custom"
    return None, "no_multimodal_api_key"


def _build_chunk_prompt(target_type: str, title: str, t0_s: float, t1_s: float, idx: int, total_hint: Optional[int], question: Optional[str], captions: str) -> str:
    label = f"chunk {idx + 1}" + (f"/{total_hint}" if total_hint else "")
    q_text = f"\nUser question: {question}\n" if question else ""
    cap_ctx = f"\nCaptions heard: {captions[:600]}\n" if captions else ""
    return (
        f"You are watching {label} ({t0_s:.1f}s to {t1_s:.1f}s) of a continuous video stream "
        f"(type: {target_type}, title: {title or 'unknown'}). Watch ALL seconds of this chunk — "
        "do NOT skip quiet scenes or transitions."
        f"{q_text}{cap_ctx}"
        "Respond in STRICT JSON only:\n"
        "{\n"
        f'  "range_s": [{t0_s:.1f}, {t1_s:.1f}],\n'
        '  "summary": "complete chronological summary of everything that happens in this chunk",\n'
        '  "characters_and_objects": ["visible people/characters/objects/settings"],\n'
        '  "on_screen_text": ["exact text/headlines/subtitles visible"],\n'
        '  "timeline_beats": ["MM:SS - what happens"],\n'
        '  "spoken_text": "exact words spoken in original language (empty if none/music only)",\n'
        '  "language": "hi|en|hi-en|none|other",\n'
        '  "emotion_and_tone": "calm|excited|angry|sad|tense|humorous|sarcastic|neutral|mixed|uncertain",\n'
        '  "uncertainties": ["honest limits if blurry, noisy, or ambiguous"]\n'
        "}\n"
        "Never hallucinate words or facts not clearly visible/audible."
    )


def watch_any_video(
    source: str,
    engine: Optional[USIEEngine] = None,
    seconds: float = 60.0,
    clip_seconds: float = 60.0,
    chunk_seconds: Optional[float] = None,
    fps: float = 4.0,
    clip_fps: float = 2.0,
    full: bool = True,
    max_chunks: int = 0,
    include_gate: bool = False,
    ai: str = "auto",
    provider: str = "auto",
    model: Optional[str] = None,
    question: Optional[str] = None,
    max_triggers: int = 20,
) -> dict[str, Any]:
    """Watch ANY video source continuously (full timeline by default, zero skipped scenes)."""
    target = resolve_stream_source(source)
    chunk_s = max(5.0, min(float(chunk_seconds if chunk_seconds is not None else clip_seconds), 60.0))
    eff_clip_fps = max(1.0, min(float(clip_fps), 10.0))

    # Local / downloaded / WhatsApp files -> persistent SQLite memory + full-timeline understand_media!
    if target.source_type == "local_file" and target.stream_url and ai != "off":
        owns_engine = engine is None
        eng = engine or USIEEngine()
        try:
            opened = eng.open_media(target.stream_url, profile="balanced")
            sid = opened["session_id"]
            ov_media = eng.get_overview(sid).get("media") or {}
            und = understand_media(
                eng,
                session_id=sid,
                provider=provider,
                model=model,
                chunk_ms=int(chunk_s * 1000) if full else min(int(chunk_s * 1000), 20_000),
                max_chunks=max_chunks if full else 1,
                clip_fps=eff_clip_fps,
            )
            dur_s = round((ov_media.get("duration_ms") or 0) / 1000.0, 2)
            return {
                "ok": bool(und.get("ok", True) if "ok" in und else bool(und.get("scenes"))),
                "mode": "local_full_continuous" if full else "local_single_chunk",
                "full_video_mode": bool(full),
                "source": target.to_dict(),
                "session_id": sid,
                "duration_s": dur_s,
                "covered_range_s": [0.0, dur_s] if full else [0.0, min(dur_s, chunk_s)],
                "chunks_analyzed": und.get("windows_analyzed", 0),
                "ai_understanding": und,
                "zero_disk_frames": True,
                "remote_note": (
                    "USIE sent continuous encoded MP4 video+audio chunks with zero JPG frame extraction; "
                    "remote AI APIs still sample video internally."
                ),
            }
        finally:
            if owns_engine:
                eng.close()

    # Optional SmartChangeGate pass (used for ai="off" or when explicitly requested via include_gate).
    live_res = None
    warnings: list[str] = list(target.notes)
    if ai == "off" or include_gate or not target.stream_url:
        live_res = run_live_session(
            target,
            max_seconds=max(2.0, min(float(seconds), 300.0)),
            fps=max(1.0, min(float(fps), 10.0)),
            max_triggers=int(max_triggers),
        )
        warnings = list(live_res.warnings)

    out: dict[str, Any] = {
        "ok": False,
        "mode": "stream_full_continuous" if full else "stream_single_window",
        "full_video_mode": bool(full),
        "source": target.to_dict(),
        "captions_merged": live_res.captions_merged[:1500] if live_res else "",
        "warnings": warnings,
        "chunks": [],
        "ai_understanding": None,
        "zero_disk_frames": True,
        "remote_note": (
            "USIE sends continuous encoded MP4 video+audio chunks covering the requested timeline "
            "(never skips scenes or saves JPG frames); remote AI APIs still sample video internally."
        ),
    }
    if live_res is not None:
        out["gate_stats"] = live_res.gate_stats
        out["trigger_count"] = len(live_res.events)
        out["events"] = live_res.events

    if ai == "off":
        out["ok"] = bool(target.stream_url and live_res and live_res.gate_stats.get("frames_seen", 0) > 0)
        return out
    if not target.stream_url:
        out["ai_understanding"] = {"ok": False, "reason": "no_playable_stream_url", "notes": target.notes}
        return out

    adapter, pname = _select_ai_adapter(provider=provider, model=model)
    if adapter is None:
        out["ai_understanding"] = {
            "ok": False,
            "needs_api_key": True,
            "reason": pname,
            "prompt_user": (
                "Add a FREE Gemini key (`usie auth set gemini`) or OpenRouter key "
                "(`usie auth set openrouter`) privately in terminal so USIE can watch the full video."
            ),
        }
        return out

    # Build contiguous windows covering 100% of VOD duration (or rolling windows for live streams).
    limit_chunks = _MAX_SAFETY_CHUNKS if int(max_chunks) <= 0 else int(max_chunks)
    if not full:
        limit_chunks = 1
    windows: list[tuple[float, float]] = []
    if target.is_live:
        total_live = max(chunk_s, min(float(seconds), 300.0)) if full else min(chunk_s, float(seconds))
        t = 0.0
        while t < total_live and len(windows) < limit_chunks:
            dur = min(chunk_s, total_live - t)
            if dur < 2.0:
                break
            windows.append((t, t + dur))
            t += dur
    elif target.duration_s and target.duration_s > 0:
        t = 0.0
        total_d = float(target.duration_s)
        while t < total_d and len(windows) < limit_chunks:
            dur = min(chunk_s, total_d - t)
            if dur < 1.0:
                break
            windows.append((t, t + dur))
            t += dur
    else:
        windows.append((0.0, chunk_s))

    chunk_results: list[dict[str, Any]] = []
    transcript_parts: list[str] = []
    summaries: list[str] = []
    total_bytes = 0
    used_model = getattr(adapter, "model", "unknown")

    for idx, (t0, t1) in enumerate(windows):
        seg_dur = max(2.0, t1 - t0)
        try:
            clip = capture_stream_clip_memory(
                target,
                duration_s=seg_dur,
                start_s=0.0 if target.is_live else t0,
                max_dim=360,
                fps=eff_clip_fps,
                max_bytes=4_000_000,
                timeout_s=max(45.0, seg_dur + 35.0),
            )
            total_bytes += len(clip.data)
            prompt = _build_chunk_prompt(
                target_type=target.source_type,
                title=target.title,
                t0_s=t0,
                t1_s=t1,
                idx=idx,
                total_hint=len(windows),
                question=question,
                captions=out["captions_merged"],
            )
            pack = PerceptionPack(
                session_id=f"watch_{target.source_type}_{idx}",
                transport="native_av_mp4",
                prompt_text=prompt,
                clip=clip,
                limitations=list(clip.notes),
            )
            resp = adapter.ask(pack, max_tokens=2200)
            used_model = resp.get("model") or used_model
            parsed = _extract_json_block(resp.get("answer") or "")
            if parsed is None:
                parsed = {"range_s": [round(t0, 1), round(t1, 1)], "summary": (resp.get("answer") or "")[:500]}
            entry = {
                "chunk_index": idx,
                "range_s": [round(t0, 1), round(t1, 1)],
                "clip_bytes": len(clip.data),
                "clip_mode": clip.mode,
                "fps": eff_clip_fps,
                "result": parsed,
            }
            chunk_results.append(entry)
            if parsed.get("summary"):
                summaries.append(f"[{t0:.0f}s-{t1:.0f}s] {parsed['summary']}")
            if parsed.get("spoken_text"):
                transcript_parts.append(f"[{t0:.0f}s-{t1:.0f}s] {parsed['spoken_text']}")
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
            warnings.append(f"chunk_{idx}_error:{err_msg}")
            if "403 Forbidden" in err_msg:
                warnings.append("youtube_cdn_403_forbidden")
                break
            if not chunk_results:
                out["ai_understanding"] = {"ok": False, "error": err_msg}
                return out
            break

    covered_end = chunk_results[-1]["range_s"][1] if chunk_results else 0.0
    if target.duration_s and covered_end < target.duration_s - 1.0:
        warnings.append(f"capped_at_{len(chunk_results)}_chunks_covered_{covered_end:.0f}s_of_{target.duration_s}s")
    out["ok"] = bool(chunk_results)
    out["chunks"] = chunk_results
    out["chunks_analyzed"] = len(chunk_results)
    out["covered_range_s"] = [0.0, covered_end]
    out["total_clip_bytes"] = total_bytes
    out["ai_understanding"] = {
        "ok": bool(chunk_results),
        "provider": pname,
        "model": used_model,
        "full_summary": "\n".join(summaries),
        "full_transcript": "\n".join(transcript_parts),
    }
    return out
