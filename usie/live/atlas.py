"""Visual Atlas Mode (`watch_visual_atlas`): in-memory full-timeline visual Atlas + Groq 4-key Whisper
+ measured USIE voice clues -> handed straight to the host AI agent (Antigravity, Claude Code,
Codex, OpenCode) via MCP `image` + `text` content blocks.

Zero extracted `.jpg`/`.png` frame files on disk: ALL decoding, tile packing, timestamp drawing,
waveform rendering, and JPEG encoding happen strictly in RAM (`pipe:1` + `io.BytesIO`).
"""
from __future__ import annotations

import base64
import hashlib
import io
import math
import subprocess
from typing import Any, Optional

import numpy as np

from ..adapters import GroqWhisperAdapter
from ..core.config import get_groq_api_keys
from ..core.streamer import ClipPayload
from .session import _net_input_flags, _probe_local_has_audio
from .sources import StreamTarget, resolve_stream_source


def _format_mmss(ms: int) -> str:
    sec = max(0, int(round(ms / 1000.0)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _capture_audio_wav_memory(
    target: StreamTarget,
    duration_s: float = 60.0,
    start_s: float = 0.0,
    timeout_s: float = 60.0,
) -> Optional[ClipPayload]:
    """Decode bounded mono 16 kHz WAV audio strictly in memory (zero disk files)."""
    audio_src = target.audio_url or target.stream_url
    if not audio_src or not target.has_audio:
        return None
    if target.source_type == "local_file" and not _probe_local_has_audio(audio_src):
        return None
    dur = max(1.0, min(float(duration_s), 180.0))
    offset = max(0.0, float(start_s)) if not target.is_live else 0.0
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "2"]
    cmd += _net_input_flags(audio_src, is_live=target.is_live, headers=target.http_headers)
    if offset > 0.0:
        cmd += ["-ss", f"{offset:.3f}"]
    cmd += [
        "-i", audio_src,
        "-t", f"{dur:.2f}",
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", "-f", "wav", "pipe:1",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=timeout_s)
    if r.returncode != 0 or len(r.stdout) < 100:
        return None
    return ClipPayload(
        data=r.stdout,
        fmt="wav",
        mime_type="audio/wav",
        mode="audio",
        start_ms=int(round(offset * 1000)),
        end_ms=int(round((offset + dur) * 1000)),
        duration_ms=int(round(dur * 1000)),
        sha256=hashlib.sha256(r.stdout).hexdigest(),
        notes=["zero_disk_wav_memory"],
    )


def _decode_full_timeline_rgb_memory(
    target: StreamTarget,
    tiles: int = 16,
    tile_w: int = 240,
    tile_h: int = 136,
    max_seconds: float = 120.0,
    timeout_s: float = 75.0,
) -> tuple[list[tuple[int, np.ndarray]], float]:
    """Decode continuous video stream in RAM and keep evenly spaced full-timeline frames (0->end).

    Writes ZERO `.jpg`/`.png` files to disk. Returns ([(pts_ms, rgb_uint8)], approx_duration_s).
    """
    if not target.stream_url:
        return [], 0.0
    dur = float(target.duration_s) if (target.duration_s and target.duration_s > 0) else float(max_seconds)
    dur = max(2.0, min(dur, float(max_seconds) if target.is_live else max(dur, float(max_seconds))))
    if not target.is_live and target.duration_s and target.duration_s > 0:
        sample_fps = max(0.05, min(float(tiles) / float(target.duration_s), 5.0))
        read_limit_s = float(target.duration_s) + 2.0
    else:
        sample_fps = max(0.2, min(float(tiles) / max(dur, 1.0), 4.0))
        read_limit_s = max(5.0, min(float(max_seconds), 120.0))

    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "2"]
    cmd += _net_input_flags(target.stream_url, is_live=target.is_live, headers=target.http_headers)
    cmd += ["-i", target.stream_url]
    if target.is_live or not target.duration_s:
        cmd += ["-t", f"{read_limit_s:.2f}"]
    cmd += [
        "-map", "0:v:0",
        "-vf", f"fps={sample_fps:.4f},scale={tile_w}:{tile_h}",
        "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=timeout_s)
    fbytes = tile_w * tile_h * 3
    if not r.stdout or len(r.stdout) < fbytes:
        return [], 0.0
    n_frames = len(r.stdout) // fbytes
    raw_arr = np.frombuffer(r.stdout[: n_frames * fbytes], dtype=np.uint8).reshape((n_frames, tile_h, tile_w, 3))
    # Evenly subsample across the FULL decoded timeline so 0:00 -> end is covered uniformly.
    if n_frames <= tiles:
        idxs = list(range(n_frames))
    else:
        idxs = [int(round(i * (n_frames - 1) / max(1, tiles - 1))) for i in range(tiles)]
    est_dur = float(target.duration_s) if (target.duration_s and target.duration_s > 0) else (n_frames / sample_fps)
    out = []
    for k in idxs:
        pts_ms = int(round((k / max(n_frames - 1, 1)) * est_dur * 1000.0)) if n_frames > 1 else 0
        out.append((pts_ms, raw_arr[k].copy()))
    return out, est_dur


def _compute_waveform_bars(wav_clip: Optional[ClipPayload], num_bars: int = 80) -> np.ndarray:
    """Compute normalized [0..1] RMS waveform energy bars from in-memory 16-bit PCM WAV."""
    if wav_clip is None or len(wav_clip.data) <= 44:
        return np.zeros(num_bars, dtype=np.float32)
    pcm_bytes = wav_clip.data[44:]
    aligned = (len(pcm_bytes) // 2) * 2
    if aligned == 0:
        return np.zeros(num_bars, dtype=np.float32)
    samples = np.frombuffer(pcm_bytes[:aligned], dtype=np.int16).astype(np.float32) / 32768.0
    if len(samples) < num_bars:
        return np.zeros(num_bars, dtype=np.float32)
    bins = np.array_split(samples, num_bars)
    rms = np.array([float(np.sqrt(np.mean(b * b))) if len(b) else 0.0 for b in bins], dtype=np.float32)
    mx = float(np.max(rms))
    return rms / mx if mx > 1e-6 else rms


def build_delta_atlas_memory(
    frames: list[tuple[int, np.ndarray]],
    wav_clip: Optional[ClipPayload] = None,
    cols: int = 4,
    jpeg_quality: int = 78,
) -> tuple[bytes, dict[str, Any]]:
    """Pack full-timeline RGB frames + time-aligned audio energy strip into ONE JPEG in RAM."""
    from PIL import Image, ImageDraw

    if not frames:
        raise ValueError("No frames available to build in-memory Atlas.")
    n = len(frames)
    cols = max(1, min(cols, n))
    rows = int(math.ceil(n / float(cols)))
    th, tw, _ = frames[0][1].shape
    pad = 4
    strip_h = 46
    canvas_w = cols * tw + (cols + 1) * pad
    canvas_h = rows * th + (rows + 1) * pad + strip_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    for idx, (pts_ms, rgb) in enumerate(frames):
        rr, cc = divmod(idx, cols)
        x0 = pad + cc * (tw + pad)
        y0 = pad + rr * (th + pad)
        tile = Image.fromarray(rgb, mode="RGB")
        canvas.paste(tile, (x0, y0))
        label = _format_mmss(pts_ms)
        draw.rectangle([x0 + 2, y0 + 2, x0 + 50, y0 + 18], fill=(0, 0, 0))
        draw.text((x0 + 6, y0 + 4), label, fill=(255, 232, 64))

    # Aligned audio energy strip at the bottom (shows speech/SFX bursts vs silence).
    sy0 = rows * th + (rows + 1) * pad
    draw.rectangle([pad, sy0, canvas_w - pad, sy0 + strip_h], fill=(28, 32, 42))
    bars = _compute_waveform_bars(wav_clip, num_bars=max(24, (canvas_w - 2 * pad) // 8))
    bw = (canvas_w - 2 * pad) / float(len(bars))
    mid_y = sy0 + strip_h // 2
    for i, val in enumerate(bars):
        bh = max(1, int(round(val * (strip_h * 0.42))))
        bx0 = int(round(pad + i * bw))
        bx1 = max(bx0 + 1, int(round(bx0 + max(2.0, bw - 1.5))))
        color = (78, 224, 150) if val < 0.65 else (255, 198, 70)
        draw.rectangle([bx0, mid_y - bh, bx1, mid_y + bh], fill=color)
    draw.text((pad + 6, sy0 + 3), "AUDIO ENERGY (0:00 -> END)", fill=(200, 210, 225))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    data = buf.getvalue()
    meta = {
        "mime_type": "image/jpeg",
        "width": canvas_w,
        "height": canvas_h,
        "tile_count": n,
        "byte_size": len(data),
        "timestamps_ms": [p for p, _ in frames],
        "zero_disk_frames": True,
    }
    return data, meta


def watch_visual_atlas(
    source: str,
    tiles: int = 16,
    max_seconds: float = 120.0,
    language: Optional[str] = None,
    include_image_base64: bool = True,
    use_keys: bool = True,
) -> dict[str, Any]:
    """Build a full-timeline in-memory visual + audio Atlas for the host AI agent.

    - Visuals: ONE crisp in-memory JPEG chronological Atlas covering 0:00->end + synced audio bar strip
      (returned as a native MCP `type: "image"` block so Antigravity/Claude Code/Codex see it directly!).
    - Audio: exact timestamped Hindi/English words via **Groq Whisper 4-key auto-fallback** (if keys set).
    - Zero `.jpg`/`.png` frame files written to disk; zero downloaded video files.
    """
    target = resolve_stream_source(source)
    if not target.stream_url:
        return {
            "ok": False,
            "mode": "visual_atlas",
            "source": target.to_dict(),
            "error": "no_playable_stream_url",
            "zero_disk_frames": True,
        }

    # Probe exact local duration quickly so full-timeline sampling hits 0:00 -> end precisely.
    if target.source_type == "local_file" and not target.duration_s:
        try:
            pr = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    target.stream_url,
                ],
                capture_output=True, text=True, timeout=5,
            )
            if pr.returncode == 0 and pr.stdout.strip():
                target.duration_s = int(round(float(pr.stdout.strip())))
        except Exception:
            pass

    frames, est_dur_s = _decode_full_timeline_rgb_memory(
        target, tiles=max(4, min(int(tiles), 24)), max_seconds=max_seconds
    )
    if not frames:
        return {
            "ok": False,
            "mode": "visual_atlas",
            "source": target.to_dict(),
            "error": "stream_produced_zero_frames",
            "zero_disk_frames": True,
        }

    # In-memory WAV audio slice for waveform strip + Groq 4-key Whisper transcription.
    audio_dur = min(est_dur_s if est_dur_s > 0 else max_seconds, 180.0)
    wav_clip = _capture_audio_wav_memory(target, duration_s=audio_dur)

    atlas_bytes, atlas_meta = build_delta_atlas_memory(frames, wav_clip=wav_clip, cols=4)

    transcript = ""
    transcript_segments: list[dict[str, Any]] = []
    groq_info: dict[str, Any] = {"used": False, "keys_configured": len(get_groq_api_keys())}
    warnings: list[str] = list(target.notes)

    if use_keys and wav_clip is not None and get_groq_api_keys():
        try:
            groq = GroqWhisperAdapter()
            tr = groq.transcribe_wav(wav_clip, language=language)
            transcript = str(tr.get("text") or "").strip()
            for seg in tr.get("segments") or []:
                transcript_segments.append({
                    "start_s": round(float(seg.get("start") or 0.0), 2),
                    "end_s": round(float(seg.get("end") or 0.0), 2),
                    "text": str(seg.get("text") or "").strip(),
                })
            groq_info = {
                "used": True,
                "model": groq.model,
                "key_slot_used": tr.get("_groq_key_slot_used"),
                "keys_configured": tr.get("_groq_keys_total"),
                "fallback_rotated": tr.get("_groq_fallback_rotated", []),
            }
        except Exception as exc:
            warnings.append(f"groq_asr_error:{type(exc).__name__}:{str(exc)[:180]}")
            groq_info["error"] = str(exc)[:180]
    elif use_keys and wav_clip is not None:
        warnings.append("no_groq_api_key_run_usie_auth_setup_groq_for_4_key_whisper_captions")

    bars = _compute_waveform_bars(wav_clip, num_bars=12)
    payload: dict[str, Any] = {
        "ok": True,
        "mode": "visual_atlas",
        "source": target.to_dict(),
        "duration_s": round(est_dur_s, 2),
        "covered_range_s": [0.0, round(est_dur_s, 2)],
        "atlas": atlas_meta,
        "transcript": transcript,
        "transcript_segments": transcript_segments[:80],
        "groq_whisper": groq_info,
        "audio_energy_timeline": [round(float(x), 2) for x in bars],
        "host_instructions": (
            "USIE prepared the attached full-timeline visual Atlas (0:00 -> end, zero disk files) "
            "plus exact Groq Whisper transcript and audio energy strip. Use your own vision to "
            "identify characters, objects, expressions, and on-screen text, and fuse them with "
            "the transcript to explain the FULL video accurately."
        ),
        "warnings": warnings,
        "zero_disk_frames": True,
    }
    if include_image_base64:
        import json
        b64 = base64.b64encode(atlas_bytes).decode("ascii")
        payload["_mcp_content"] = [
            {"type": "text", "text": json.dumps(payload, separators=(",", ":"))},
            {"type": "image", "data": b64, "mimeType": "image/jpeg"},
        ]
    return payload


_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")


def _is_image_source(raw: str) -> bool:
    import urllib.parse
    low = raw.strip().lower()
    if low.startswith(("http://", "https://")):
        return urllib.parse.urlparse(low).path.endswith(_IMAGE_EXTS)
    return low.endswith(_IMAGE_EXTS)


def show_media_to_agent(
    source: str,
    max_dim: int = 1280,
    tiles: int = 16,
    max_seconds: float = 120.0,
    include_mp4: bool = False,
    clip_seconds: float = 30.0,
    include_media_base64: bool = True,
) -> dict[str, Any]:
    """Zero-key, zero-AI bridge that shows ANY image OR video directly to host AI agents
    (Claude Code, Antigravity, Codex, OpenCode) strictly in RAM with ZERO files cut to disk.

    - Images (local file or http/https image URL): returns crisp in-memory `type: "image"` block.
    - Videos/streams (local/WhatsApp, YouTube Live/VOD, Instagram public, HLS/RTSP/RTMP):
      returns full-timeline in-memory Visual Atlas (`type: "image"`) + audio energy timeline,
      and when `include_mp4=True`, also attaches continuous in-memory `video/mp4` bytes as an
      MCP embedded `type: "resource"` blob (honestly noting some MCP hosts ignore raw MP4 blobs).
    """
    import json
    import urllib.request
    from pathlib import Path
    from PIL import Image
    from .session import capture_stream_clip_memory

    raw = str(source).strip()
    low = raw.lower()
    if low.startswith(("concat:", "pipe:", "subfile:", "data:", "file://", "javascript:", "content://")):
        raise ValueError(f"Rejected unsafe or unsupported URI scheme: {raw[:64]}")

    # --- 1. Direct Image path (local or http/https URL, zero disk temp files) ---
    if _is_image_source(raw):
        if low.startswith(("http://", "https://")):
            req = urllib.request.Request(raw, headers={"User-Agent": "Mozilla/5.0 (Linux; Android 14)"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                img_bytes = resp.read(10_000_001)
            if len(img_bytes) > 10_000_000:
                raise ValueError("Remote image exceeds 10 MB memory guardrail.")
            src_kind = "remote_image"
            title = raw.rsplit("/", 1)[-1][:80]
        else:
            p = Path(raw).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Image file not found: {raw}")
            if p.stat().st_size > 20_000_000:
                raise ValueError("Local image exceeds 20 MB memory guardrail.")
            img_bytes = p.read_bytes()
            src_kind = "local_image"
            title = p.name

        with Image.open(io.BytesIO(img_bytes)) as im:
            im_rgb = im.convert("RGB")
            orig_w, orig_h = im_rgb.size
            longest = max(orig_w, orig_h)
            cap = max(64, min(int(max_dim), 2048))
            if longest > cap:
                scale = cap / float(longest)
                im_rgb = im_rgb.resize((max(1, int(orig_w * scale)), max(1, int(orig_h * scale))), Image.LANCZOS)
            out_w, out_h = im_rgb.size
            buf = io.BytesIO()
            im_rgb.save(buf, format="JPEG", quality=85, optimize=True)
            out_bytes = buf.getvalue()

        payload: dict[str, Any] = {
            "ok": True,
            "mode": "agent_image_zero_key",
            "media_kind": "image",
            "source": {"original": raw, "source_type": src_kind, "title": title},
            "original_size": [orig_w, orig_h],
            "delivered_size": [out_w, out_h],
            "byte_size": len(out_bytes),
            "used_api_key": False,
            "used_internal_ai": False,
            "zero_disk_frames": True,
        }
        if include_media_base64:
            b64 = base64.b64encode(out_bytes).decode("ascii")
            payload["_mcp_content"] = [
                {"type": "text", "text": json.dumps(payload, separators=(",", ":"))},
                {"type": "image", "data": b64, "mimeType": "image/jpeg"},
            ]
        return payload

    # --- 2. Any Video / Live Stream (ZERO keys, ZERO internal AI, ZERO disk frames!) ---
    atlas_out = watch_visual_atlas(
        source=raw,
        tiles=tiles,
        max_seconds=max_seconds,
        include_image_base64=include_media_base64,
        use_keys=False,
    )
    if not atlas_out.get("ok"):
        atlas_out["used_api_key"] = False
        atlas_out["used_internal_ai"] = False
        return atlas_out

    mcp_blocks = atlas_out.pop("_mcp_content", None)
    atlas_out["mode"] = "agent_video_zero_key"
    atlas_out["media_kind"] = "video"
    atlas_out["used_api_key"] = False
    atlas_out["used_internal_ai"] = False
    atlas_out["mp4_attached"] = False
    atlas_out["host_note"] = (
        "No API key, no internal AI, and zero .jpg/.png files written to disk. "
        "Claude Code / Antigravity / Codex cannot natively play raw .mp4 inside MCP tool results today, "
        "so USIE delivers the full 0:00->end visual timeline as an in-memory `image` block "
        "(plus optional continuous `video/mp4` embedded resource when include_mp4=true)."
    )

    if include_mp4 and include_media_base64:
        target = resolve_stream_source(raw)
        if target.stream_url:
            clip = capture_stream_clip_memory(
                target,
                duration_s=max(2.0, min(float(clip_seconds), 60.0)),
                max_dim=360,
                fps=2.0,
                max_bytes=4_000_000,
            )
            atlas_out["mp4_attached"] = True
            atlas_out["mp4_info"] = {
                "mime_type": clip.mime_type,
                "mode": clip.mode,
                "duration_ms": clip.duration_ms,
                "byte_size": len(clip.data),
                "sha256": clip.sha256,
            }
            mp4_b64 = base64.b64encode(clip.data).decode("ascii")
            if mcp_blocks is None:
                mcp_blocks = [{"type": "text", "text": json.dumps(atlas_out, separators=(",", ":"))}]
            else:
                mcp_blocks[0] = {"type": "text", "text": json.dumps(atlas_out, separators=(",", ":"))}
            mcp_blocks.append({
                "type": "resource",
                "resource": {
                    "uri": "usie://memory/clip.mp4",
                    "mimeType": "video/mp4",
                    "blob": mp4_b64,
                },
            })

    if include_media_base64:
        if mcp_blocks is None:
            mcp_blocks = [{"type": "text", "text": json.dumps(atlas_out, separators=(",", ":"))}]
        else:
            mcp_blocks[0] = {"type": "text", "text": json.dumps(atlas_out, separators=(",", ":"))}
        atlas_out["_mcp_content"] = mcp_blocks
    return atlas_out
