"""Tagda Caption Generator (`generate_captions`): creator-ready SRT / VTT / JSON / TXT subtitles
for ANY video or audio source (local/WhatsApp, YouTube Live/VOD/Shorts, Instagram public, HLS/RTSP/RTMP).

Smart provider cascade (ZERO `.jpg`/`.png` frame files, ZERO downloaded video files):
  1. Groq Whisper (`whisper-large-v3-turbo`, automatic 4-key fallback, exact phrase/word timestamps)
  2. Gemini (`gemini-3.5-flash-lite`, continuous in-memory 60s AV chunks + emotion/tone tags)
  3. Custom OpenAI-compatible endpoint (`CUSTOM_API_BASE_URL` + `CUSTOM_API_KEY`)
  4. Existing public URL captions (best-effort fallback when no API key is configured)
  5. Structured `needs_api_key` guidance when none of the above is available.

Supports optional expression/tone & acoustic cue enrichment (`[loud]`, `[pause]`, `[excited]`, etc.).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..adapters import (
    CustomEndpointAdapter,
    GeminiAdapter,
    GroqWhisperAdapter,
    PerceptionPack,
    _extract_json_block,
)
from ..core.config import get_custom_api_config, get_groq_api_keys
from ..core.streamer import ClipPayload
from .atlas import _capture_audio_wav_memory
from .session import capture_stream_clip_memory
from .sources import fetch_youtube_captions, resolve_stream_source

_MAX_CAPTION_CHUNKS = 30


def _fmt_srt_ts(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, millis = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"


def _fmt_vtt_ts(ms: int) -> str:
    return _fmt_srt_ts(ms).replace(",", ".")


def format_srt(segments: list[dict[str, Any]], include_tone_tags: bool = True) -> str:
    lines: list[str] = []
    for i, seg in enumerate(segments, start=1):
        t0 = _fmt_srt_ts(int(seg["start_ms"]))
        t1 = _fmt_srt_ts(max(int(seg["end_ms"]), int(seg["start_ms"]) + 200))
        txt = str(seg.get("text") or "").strip()
        if include_tone_tags:
            tags = [str(x).strip() for x in (seg.get("tags") or []) if str(x).strip()]
            tone = str(seg.get("tone") or "").strip()
            if tone and tone not in ("neutral", "none", "uncertain"):
                tags.insert(0, tone)
            if tags:
                prefix = " ".join(f"[{t}]" for t in dict.fromkeys(tags[:2]))
                txt = f"{prefix} {txt}".strip()
        lines.append(f"{i}\n{t0} --> {t1}\n{txt}\n")
    return "\n".join(lines).strip() + ("\n" if lines else "")


def format_vtt(segments: list[dict[str, Any]], include_tone_tags: bool = True) -> str:
    srt_body = format_srt(segments, include_tone_tags=include_tone_tags)
    out = ["WEBVTT", ""]
    for block in srt_body.strip().split("\n\n"):
        rows = block.splitlines()
        if len(rows) >= 3 and "-->" in rows[1]:
            out.append(rows[1].replace(",", "."))
            out.extend(rows[2:])
            out.append("")
    return "\n".join(out).strip() + "\n"


def format_txt(segments: list[dict[str, Any]], include_tone_tags: bool = True) -> str:
    lines: list[str] = []
    for seg in segments:
        t0 = _fmt_vtt_ts(int(seg["start_ms"]))[:8]
        t1 = _fmt_vtt_ts(int(seg["end_ms"]))[:8]
        txt = str(seg.get("text") or "").strip()
        if include_tone_tags:
            tags = [str(x).strip() for x in (seg.get("tags") or []) if str(x).strip()]
            tone = str(seg.get("tone") or "").strip()
            if tone and tone not in ("neutral", "none", "uncertain"):
                tags.insert(0, tone)
            if tags:
                txt = " ".join(f"[{t}]" for t in dict.fromkeys(tags[:2])) + " " + txt
        lines.append(f"[{t0}-{t1}] {txt.strip()}")
    return "\n".join(lines) + ("\n" if lines else "")


def _annotate_acoustic_cues(segments: list[dict[str, Any]], wav_clip: Optional[ClipPayload]) -> None:
    """Enrich caption segments in-place with honest measured acoustic cues (`loud`/`quiet`/`pause`)."""
    if wav_clip is None or len(wav_clip.data) <= 44 or not segments:
        return
    pcm_bytes = wav_clip.data[44:]
    aligned = (len(pcm_bytes) // 2) * 2
    if aligned < 3200:
        return
    samples = np.frombuffer(pcm_bytes[:aligned], dtype=np.int16).astype(np.float32) / 32768.0
    sr = 16000
    offset_ms = int(wav_clip.start_ms)
    dbs: list[float] = []
    seg_dbs: list[Optional[float]] = []
    for seg in segments:
        i0 = max(0, int(((int(seg["start_ms"]) - offset_ms) / 1000.0) * sr))
        i1 = min(len(samples), int(((int(seg["end_ms"]) - offset_ms) / 1000.0) * sr))
        if i1 - i0 < 160:
            seg_dbs.append(None)
            continue
        rms = float(np.sqrt(np.mean(samples[i0:i1] ** 2)))
        db = float(20.0 * np.log10(rms + 1e-12))
        dbs.append(db)
        seg_dbs.append(db)
    if not dbs:
        return
    med_db = float(np.median(dbs))
    prev_end: Optional[int] = None
    for seg, db in zip(segments, seg_dbs):
        tags = list(seg.get("tags") or [])
        if db is not None:
            seg["rms_dbfs"] = round(db, 1)
            if db >= med_db + 4.5 and db >= -22.0:
                tags.append("loud")
            elif db <= med_db - 6.0 and db <= -28.0:
                tags.append("soft")
        if prev_end is not None and (int(seg["start_ms"]) - prev_end) >= 1200:
            tags.append("pause-before")
        seg["tags"] = list(dict.fromkeys(tags))
        prev_end = int(seg["end_ms"])


def _probe_duration_s(target_url: str) -> Optional[float]:
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                target_url,
            ],
            capture_output=True, text=True, timeout=6,
        )
        if r.returncode == 0 and r.stdout.strip():
            return float(r.stdout.strip())
    except Exception:
        pass
    return None


def _build_gemini_caption_prompt(t0_s: float, t1_s: float, language: Optional[str], include_tone_tags: bool) -> str:
    lang_hint = f"Target language hint: {language}." if language else "Keep spoken words in their original language (Hindi/English/Hinglish)."
    tone_note = (
        'Include an honest short `tone` per segment (e.g. "calm", "excited", "tense", "angry", "sad", "humorous", "sarcastic", "neutral", "whisper", "shouting") tied to voice delivery & visual expression.'
        if include_tone_tags
        else 'Set `tone` to "neutral".'
    )
    return (
        f"Generate accurate, creator-ready timestamped captions for this video/audio chunk ({t0_s:.1f}s to {t1_s:.1f}s). "
        f"{lang_hint} Split naturally into crisp 1–5 second subtitle lines covering ALL spoken dialogue and important non-speech cues (e.g. '[music]', '[laughter]', '[crash]') without skipping anything. "
        f"{tone_note} "
        "Offsets MUST be relative to the start of THIS chunk (0.0s to chunk duration). "
        "Respond with STRICT JSON only:\n"
        "{\n"
        '  "language": "hi|en|hi-en|other|none",\n'
        '  "segments": [\n'
        '    {"start_s": 0.0, "end_s": 2.4, "text": "exact line", "tone": "neutral"}\n'
        "  ]\n"
        "}\n"
        "Never invent dialogue that was not clearly spoken."
    )


def generate_captions(
    source: str,
    provider: str = "auto",
    model: Optional[str] = None,
    language: Optional[str] = None,
    fmt: str = "srt",
    chunk_seconds: float = 60.0,
    max_chunks: int = 0,
    include_tone_tags: bool = True,
    out_path: Optional[str] = None,
    adapter_override: Optional[Any] = None,
) -> dict[str, Any]:
    """Generate timestamped captions (`srt` / `vtt` / `txt` / `json`) with optional tone/cue tags."""
    fmt_l = fmt.strip().lower()
    if fmt_l not in ("srt", "vtt", "txt", "json"):
        raise ValueError(f"Unsupported caption format {fmt!r}; expected srt, vtt, txt, or json.")

    target = resolve_stream_source(source)
    if target.source_type == "local_file" and target.stream_url and not target.duration_s:
        d = _probe_duration_s(target.stream_url)
        if d:
            target.duration_s = int(round(d))

    # Choose caption backend cleanly.
    chosen = provider.strip().lower()
    if adapter_override is not None:
        chosen = "gemini" if chosen == "auto" else chosen
    elif chosen == "auto":
        if get_groq_api_keys():
            chosen = "groq"
        elif os.environ.get("GEMINI_API_KEY"):
            chosen = "gemini"
        elif get_custom_api_config()["base_url"] and get_custom_api_config()["api_key"]:
            chosen = "custom"
        elif target.caption_url:
            chosen = "youtube_captions"
        else:
            return {
                "ok": False,
                "needs_api_key": True,
                "source": target.to_dict(),
                "prompt_user": (
                    "No caption provider key configured. Ask user to run privately in terminal "
                    "(never paste keys in chat): `usie auth setup-groq` (4 free Groq Whisper keys "
                    "with auto-fallback) OR `usie auth set gemini` (all-in-one AV + emotion tags) "
                    "OR `usie auth set custom` (custom URL + key)."
                ),
                "zero_disk_frames": True,
            }

    chunk_s = max(10.0, min(float(chunk_seconds), 60.0))
    limit_chunks = _MAX_CAPTION_CHUNKS if int(max_chunks) <= 0 else int(max_chunks)
    total_d = float(target.duration_s) if (target.duration_s and target.duration_s > 0) else chunk_s
    windows: list[tuple[float, float]] = []
    if target.is_live:
        windows.append((0.0, min(chunk_s, 60.0)))
    else:
        t = 0.0
        while t < total_d and len(windows) < limit_chunks:
            dur = min(chunk_s, total_d - t)
            if dur < 0.8:
                break
            windows.append((t, t + dur))
            t += dur

    segments: list[dict[str, Any]] = []
    warnings: list[str] = list(target.notes)
    used_model = model or ""
    detected_lang = language or ""
    groq_meta: dict[str, Any] = {}

    if chosen == "youtube_captions":
        if not target.caption_url:
            return {"ok": False, "error": "no_youtube_captions_available", "source": target.to_dict(), "zero_disk_frames": True}
        raw_caps = fetch_youtube_captions(target.caption_url)
        for c in raw_caps:
            segments.append({
                "start_ms": int(c["start_ms"]),
                "end_ms": int(c["end_ms"]),
                "text": str(c["text"]).strip(),
                "tone": "neutral",
                "tags": [],
            })
        used_model = "youtube_timedtext"
        detected_lang = target.caption_lang or detected_lang
    elif chosen == "groq":
        groq = adapter_override or GroqWhisperAdapter(model=model or "whisper-large-v3-turbo")
        used_model = getattr(groq, "model", "whisper-large-v3-turbo")
        for idx, (t0, t1) in enumerate(windows):
            wav = _capture_audio_wav_memory(target, duration_s=(t1 - t0), start_s=t0)
            if wav is None:
                warnings.append(f"chunk_{idx}_no_audio")
                break
            tr = groq.transcribe_wav(wav, language=language)
            groq_meta = {
                "key_slot_used": tr.get("_groq_key_slot_used"),
                "keys_configured": tr.get("_groq_keys_total"),
                "fallback_rotated": tr.get("_groq_fallback_rotated", []),
            }
            if tr.get("language") and not detected_lang:
                detected_lang = str(tr["language"])
            chunk_segs: list[dict[str, Any]] = []
            for s in tr.get("segments") or []:
                txt = str(s.get("text") or "").strip()
                if not txt:
                    continue
                s0 = int(round((t0 + float(s.get("start") or 0.0)) * 1000))
                s1 = int(round((t0 + float(s.get("end") or 0.0)) * 1000))
                chunk_segs.append({"start_ms": s0, "end_ms": max(s1, s0 + 200), "text": txt, "tone": "neutral", "tags": []})
            if not chunk_segs and str(tr.get("text") or "").strip():
                chunk_segs.append({
                    "start_ms": int(round(t0 * 1000)),
                    "end_ms": int(round(t1 * 1000)),
                    "text": str(tr["text"]).strip(),
                    "tone": "neutral",
                    "tags": [],
                })
            if include_tone_tags:
                _annotate_acoustic_cues(chunk_segs, wav)
            segments.extend(chunk_segs)
    elif chosen in ("gemini", "custom"):
        if adapter_override is not None:
            adapter = adapter_override
        elif chosen == "gemini":
            adapter = GeminiAdapter(model=model or "gemini-3.5-flash-lite")
        else:
            adapter = CustomEndpointAdapter(model=model)
        used_model = getattr(adapter, "model", chosen)
        for idx, (t0, t1) in enumerate(windows):
            seg_dur = max(2.0, t1 - t0)
            clip = capture_stream_clip_memory(target, duration_s=seg_dur, start_s=t0, max_dim=360, fps=2.0, max_bytes=4_000_000)
            prompt = _build_gemini_caption_prompt(t0, t1, language=language, include_tone_tags=include_tone_tags)
            pack = PerceptionPack(
                session_id=f"cap_{idx}",
                transport="native_av_mp4",
                prompt_text=prompt,
                clip=clip,
                limitations=list(clip.notes),
            )
            resp = adapter.ask(pack)
            used_model = resp.get("model") or used_model
            parsed = _extract_json_block(resp.get("answer") or "") or {}
            if parsed.get("language") and not detected_lang:
                detected_lang = str(parsed["language"])
            chunk_segs = []
            for s in parsed.get("segments") or []:
                txt = str(s.get("text") or "").strip()
                if not txt:
                    continue
                s0 = int(round((t0 + max(0.0, float(s.get("start_s") or 0.0))) * 1000))
                s1 = int(round((t0 + max(0.0, float(s.get("end_s") or 0.0))) * 1000))
                tone = str(s.get("tone") or "neutral").strip().lower()
                chunk_segs.append({
                    "start_ms": s0,
                    "end_ms": max(s1, s0 + 250),
                    "text": txt,
                    "tone": tone,
                    "tags": [],
                })
            if include_tone_tags and chunk_segs:
                wav = _capture_audio_wav_memory(target, duration_s=seg_dur, start_s=t0)
                _annotate_acoustic_cues(chunk_segs, wav)
            segments.extend(chunk_segs)
    else:
        raise ValueError(f"Unsupported caption provider: {chosen}")

    segments.sort(key=lambda x: (int(x["start_ms"]), int(x["end_ms"])))
    for i, s in enumerate(segments, start=1):
        s["index"] = i
        s["start_s"] = round(int(s["start_ms"]) / 1000.0, 2)
        s["end_s"] = round(int(s["end_ms"]) / 1000.0, 2)

    srt_text = format_srt(segments, include_tone_tags=include_tone_tags)
    vtt_text = format_vtt(segments, include_tone_tags=include_tone_tags)
    txt_text = format_txt(segments, include_tone_tags=include_tone_tags)

    rendered = {"srt": srt_text, "vtt": vtt_text, "txt": txt_text}.get(fmt_l)
    saved_to = None
    if out_path:
        dest = Path(out_path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(rendered if rendered is not None else json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
        saved_to = str(dest)

    return {
        "ok": bool(segments),
        "source": target.to_dict(),
        "provider": chosen,
        "model": used_model,
        "language": detected_lang or "unknown",
        "format": fmt_l,
        "include_tone_tags": include_tone_tags,
        "segment_count": len(segments),
        "chunks_processed": len(windows),
        "groq_whisper": groq_meta or None,
        "saved_to": saved_to,
        "captions": rendered if rendered is not None else None,
        "segments": segments,
        "full_text": " ".join(str(s.get("text") or "") for s in segments).strip(),
        "warnings": warnings,
        "zero_disk_frames": True,
    }
