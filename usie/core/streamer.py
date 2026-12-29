"""Zero-disk in-memory encoded clip slicing (fMP4 / WebM / WAV / OGG).

Produces real playable container bytes directly in memory via FFmpeg stdout pipes
for native video/audio/omni AI models — NEVER extracts JPEG/PNG frame files.
"""
from __future__ import annotations

import base64
import hashlib
import os
import subprocess
from dataclasses import dataclass
from typing import Optional

from .probe import MediaInfo

_MIME = {
    "mp4": "video/mp4",
    "webm": "video/webm",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
}


@dataclass
class ClipPayload:
    data: bytes
    fmt: str
    mime_type: str
    mode: str
    start_ms: int
    end_ms: int
    duration_ms: int
    sha256: str
    width: int = 0
    height: int = 0
    fps: Optional[float] = None
    compressed_downscaled: bool = False
    exceeds_budget: bool = False
    notes: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.notes is None:
            self.notes = []

    @property
    def byte_size(self) -> int:
        return len(self.data)

    def to_base64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    def to_data_url(self) -> str:
        return f"data:{self.mime_type};base64,{self.to_base64()}"

    def metadata(self) -> dict:
        return {
            "format": self.fmt,
            "mime_type": self.mime_type,
            "mode": self.mode,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "duration_ms": self.duration_ms,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "resolution": f"{self.width}x{self.height}" if self.width and self.height else None,
            "fps": round(self.fps, 2) if self.fps else None,
            "compressed_downscaled": self.compressed_downscaled,
            "exceeds_budget": self.exceeds_budget,
            "notes": self.notes,
        }


def _build_slice_cmd(
    info: MediaInfo,
    start_ms: int,
    end_ms: int,
    mode: str,
    fmt: str,
    max_dim: int,
    crf: int,
    fps: Optional[float],
    audio_bitrate: str = "48k",
) -> list[str]:
    start_s = start_ms / 1000.0
    dur_s = max(0.05, (end_ms - start_ms) / 1000.0)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2"]
    # Hybrid accurate seek: fast pre-input skip, exact post-input trim.
    if start_ms > 2000:
        coarse_s = max(0.0, start_s - 2.0)
        fine_s = start_s - coarse_s
        cmd += ["-ss", f"{coarse_s:.3f}", "-i", info.path, "-ss", f"{fine_s:.3f}"]
    elif start_ms > 0:
        cmd += ["-i", info.path, "-ss", f"{start_s:.3f}"]
    else:
        cmd += ["-i", info.path]
    cmd += ["-t", f"{dur_s:.3f}"]

    if mode in ("av", "video"):
        vf_parts = []
        if fps is not None and fps > 0:
            vf_parts.append(f"fps={fps:.3f}")
        # Preserve aspect ratio, cap longest side to max_dim, force even dims.
        vf_parts.append(
            f"scale='if(gte(iw,ih),min(iw,{max_dim}),-2)':'if(gte(iw,ih),-2,min(ih,{max_dim}))'"
        )
        cmd += ["-map", "0:v:0", "-vf", ",".join(vf_parts)]
        if fmt == "webm":
            cmd += ["-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "5", "-crf", str(crf), "-b:v", "250k"]
        else:
            cmd += [
                "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
                "-crf", str(crf), "-pix_fmt", "yuv420p", "-g", "15",
            ]
    else:
        cmd += ["-vn"]

    if mode in ("av", "audio"):
        # Use 44.1 kHz for AAC to avoid an FFmpeg 9.1 native-AAC hang on 16 kHz digital silence tails
        # and ensure universal player/API compatibility; keep 16 kHz mono for WAV/Opus.
        target_ar = "44100" if fmt == "mp4" else "16000"
        cmd += ["-map", "0:a:0", "-ac", "1", "-ar", target_ar]
        if fmt == "wav":
            cmd += ["-c:a", "pcm_s16le", "-f", "wav"]
        elif fmt in ("ogg", "webm"):
            cmd += ["-c:a", "libopus", "-b:a", audio_bitrate]
            if fmt == "ogg":
                cmd += ["-f", "ogg"]
        else:
            cmd += ["-c:a", "aac", "-b:a", audio_bitrate]
    else:
        cmd += ["-an"]

    if fmt == "mp4":
        cmd += ["-f", "mp4", "-movflags", "frag_keyframe+empty_moov+default_base_moof"]
    elif fmt == "webm":
        cmd += ["-f", "webm"]

    cmd.append("pipe:1")
    return cmd


def slice_clip(
    info: MediaInfo,
    start_ms: int,
    end_ms: int,
    mode: str = "av",
    fmt: Optional[str] = None,
    max_dim: int = 480,
    max_bytes: int = 2_000_000,
    fps: Optional[float] = None,
    max_duration_ms: int = 65000,
    timeout_s: int = 60,
) -> ClipPayload:
    """Slice an accurate encoded clip strictly in memory via FFmpeg pipe:1."""
    mode = mode.strip().lower()
    if mode not in ("av", "video", "audio"):
        raise ValueError(f"Unsupported mode {mode!r}; expected av, video, or audio")

    start_ms = max(0, int(start_ms))
    end_ms = int(end_ms)
    if info.duration_ms > 0:
        end_ms = min(end_ms, info.duration_ms)
    if end_ms <= start_ms:
        raise ValueError(f"Invalid clip window: {start_ms}..{end_ms} ms")
    if end_ms - start_ms > max_duration_ms:
        raise ValueError(
            f"Clip window ({end_ms - start_ms} ms) exceeds guardrail max_duration_ms={max_duration_ms}"
        )

    notes: list[str] = []
    if mode == "av" and not info.has_audio:
        mode = "video"
        notes.append("source_has_no_audio_downgraded_to_video")
    elif mode == "av" and not info.has_video:
        mode = "audio"
        notes.append("source_has_no_video_downgraded_to_audio")
    elif mode == "video" and not info.has_video:
        raise ValueError("Source media has no video stream")
    elif mode == "audio" and not info.has_audio:
        raise ValueError("Source media has no audio stream")

    if fmt is None:
        fmt = "wav" if mode == "audio" else "mp4"
    fmt = fmt.strip().lower()
    if fmt not in _MIME:
        raise ValueError(f"Unsupported format {fmt!r}; expected one of: {', '.join(sorted(_MIME))}")
    if mode == "audio" and fmt in ("mp4", "webm"):
        fmt = "wav"
        notes.append("audio_mode_switched_to_wav")
    if mode in ("av", "video") and fmt in ("wav", "ogg"):
        fmt = "mp4"
        notes.append("video_mode_switched_to_mp4")

    if info.aac_priming_note and mode in ("av", "audio"):
        notes.append("aac_source_may_have_1024_2048_sample_priming_offset")

    attempts = [(max_dim, 28 if fmt == "mp4" else 30, fps, "48k", False)]
    if mode != "audio":
        attempts.append((min(max_dim, 240), 36, min(fps or 10.0, 8.0), "32k", True))

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    last_data = b""
    used_downscale = False
    used_dim = max_dim
    used_fps = fps

    for dim, crf, afps, abit, downscaled in attempts:
        cmd = _build_slice_cmd(info, start_ms, end_ms, mode, fmt, dim, crf, afps, abit)
        r = subprocess.run(cmd, capture_output=True, timeout=timeout_s, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg clip slice failed: {r.stderr.decode('utf-8', 'ignore').strip()[:350]}")
        last_data = r.stdout
        used_downscale = downscaled
        used_dim = dim
        used_fps = afps
        if len(last_data) <= max_bytes or mode == "audio":
            break
        notes.append(f"clip_exceeded_budget_{len(last_data)}_bytes_retrying_smaller")

    exceeds = len(last_data) > max_bytes
    if exceeds:
        notes.append(f"final_clip_exceeds_budget_{max_bytes}_bytes")

    w = h = 0
    if mode in ("av", "video") and info.display_width > 0 and info.display_height > 0:
        longest = max(info.display_width, info.display_height)
        scale = min(1.0, used_dim / float(longest))
        w = max(2, int(round(info.display_width * scale)) // 2 * 2)
        h = max(2, int(round(info.display_height * scale)) // 2 * 2)

    return ClipPayload(
        data=last_data,
        fmt=fmt,
        mime_type=_MIME[fmt],
        mode=mode,
        start_ms=start_ms,
        end_ms=end_ms,
        duration_ms=end_ms - start_ms,
        sha256=hashlib.sha256(last_data).hexdigest()[:32],
        width=w,
        height=h,
        fps=used_fps or (info.fps if mode != "audio" else None),
        compressed_downscaled=used_downscale,
        exceeds_budget=exceeds,
        notes=notes,
    )
