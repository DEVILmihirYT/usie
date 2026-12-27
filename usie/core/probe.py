"""FFprobe metadata extraction, VFR detection, and fast content fingerprinting."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


def _parse_ratio(value: Optional[str]) -> float:
    if not value or value in ("0/0", "N/A"):
        return 0.0
    if "/" in value:
        num_s, den_s = value.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return num / den if den else 0.0
        except ValueError:
            return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def compute_fingerprint(path: str, chunk_bytes: int = 2 * 1024 * 1024) -> str:
    """Fast deterministic content fingerprint (size + first/last 2 MiB SHA-256).

    Avoids reading multi-GB videos entirely on mobile flash storage while still
    uniquely identifying edits, re-encodes, and distinct files.
    """
    h = hashlib.sha256()
    size = os.path.getsize(path)
    h.update(f"size:{size}:".encode("ascii"))
    with open(path, "rb") as f:
        head = f.read(chunk_bytes)
        h.update(head)
        if size > chunk_bytes:
            f.seek(max(chunk_bytes, size - chunk_bytes))
            h.update(f.read(chunk_bytes))
    return h.hexdigest()[:32]


@dataclass
class MediaInfo:
    path: str
    fingerprint: str
    size_bytes: int
    duration_ms: int
    container: str = ""
    has_video: bool = False
    has_audio: bool = False
    width: int = 0
    height: int = 0
    display_width: int = 0
    display_height: int = 0
    rotation: int = 0
    video_codec: str = ""
    pix_fmt: str = ""
    r_fps: float = 0.0
    avg_fps: float = 0.0
    fps: float = 0.0
    is_vfr: bool = False
    audio_codec: str = ""
    sample_rate: int = 0
    channels: int = 0
    bit_rate: int = 0
    aac_priming_note: bool = False
    video_start_ms: int = 0
    audio_start_ms: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration_s"] = round(self.duration_ms / 1000.0, 3)
        d["r_fps"] = round(self.r_fps, 3)
        d["avg_fps"] = round(self.avg_fps, 3)
        d["fps"] = round(self.fps, 3)
        return d

    def compact_overview(self) -> dict:
        return {
            "fingerprint": self.fingerprint,
            "duration_ms": self.duration_ms,
            "duration_s": round(self.duration_ms / 1000.0, 3),
            "size_bytes": self.size_bytes,
            "container": self.container,
            "has_video": self.has_video,
            "has_audio": self.has_audio,
            "resolution": f"{self.display_width}x{self.display_height}" if self.has_video else None,
            "fps": round(self.fps, 2) if self.has_video else 0.0,
            "is_vfr": self.is_vfr,
            "video_codec": self.video_codec or None,
            "audio_codec": self.audio_codec or None,
            "sample_rate": self.sample_rate if self.has_audio else 0,
            "channels": self.channels if self.has_audio else 0,
            "av_start_offset_ms": self.audio_start_ms - self.video_start_ms if (self.has_video and self.has_audio) else 0,
            "aac_priming_note": self.aac_priming_note,
        }


_BLOCKED_SCHEMES = ("http://", "https://", "rtsp://", "rtmp://", "concat:", "pipe:", "subfile:", "data:")


def probe_media(path: str, timeout_s: int = 60) -> MediaInfo:
    """Inspect a local media file with ffprobe without decoding frames to disk."""
    raw = str(path).strip()
    if raw.lower().startswith(_BLOCKED_SCHEMES):
        raise ValueError(f"Only local media files are accepted (rejected URI scheme): {raw[:64]}")
    p = Path(raw).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Media file not found: {p}")

    cmd = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(p),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {r.stderr.strip()[:400]}")

    data = json.loads(r.stdout or "{}")
    fmt = data.get("format") or {}
    duration_s = float(fmt.get("duration") or 0.0)
    size_bytes = int(fmt.get("size") or p.stat().st_size)

    info = MediaInfo(
        path=str(p),
        fingerprint=compute_fingerprint(str(p)),
        size_bytes=size_bytes,
        duration_ms=max(0, int(round(duration_s * 1000.0))),
        container=str(fmt.get("format_name") or ""),
        bit_rate=int(fmt.get("bit_rate") or 0),
    )

    for s in data.get("streams") or []:
        ctype = s.get("codec_type")
        if ctype == "video" and not info.has_video:
            # Ignore attached album art / cover pics on audio files.
            disp = s.get("disposition") or {}
            if disp.get("attached_pic") == 1:
                continue
            info.has_video = True
            info.width = int(s.get("width") or 0)
            info.height = int(s.get("height") or 0)
            info.video_codec = str(s.get("codec_name") or "")
            info.pix_fmt = str(s.get("pix_fmt") or "")
            info.r_fps = _parse_ratio(s.get("r_frame_rate"))
            info.avg_fps = _parse_ratio(s.get("avg_frame_rate"))
            # Guard bogus r_frame_rate (e.g. 30000/1 seen on synthetic clips) by preferring avg_fps when sane.
            if info.avg_fps > 0 and (info.r_fps <= 0 or info.r_fps > 240 or info.avg_fps <= 240):
                info.fps = info.avg_fps
            else:
                info.fps = info.r_fps or info.avg_fps
            if info.r_fps > 0 and info.avg_fps > 0 and info.r_fps <= 240:
                hi = max(info.r_fps, info.avg_fps)
                info.is_vfr = abs(info.r_fps - info.avg_fps) / hi > 0.02
            elif info.r_fps > 240 and info.avg_fps > 0:
                # Very high timebase rate hints at VFR or unusual muxer metadata.
                info.is_vfr = True
            st = s.get("start_time")
            if st is not None:
                try:
                    info.video_start_ms = int(round(float(st) * 1000.0))
                except ValueError:
                    pass
            # Detect mobile portrait rotation metadata.
            rot = 0
            tags = s.get("tags") or {}
            if "rotate" in tags:
                try:
                    rot = int(float(tags["rotate"])) % 360
                except ValueError:
                    pass
            for sd in s.get("side_data_list") or []:
                if "rotation" in sd:
                    try:
                        rot = int(round(float(sd["rotation"]))) % 360
                    except (TypeError, ValueError):
                        pass
            info.rotation = rot
            if rot in (90, 270):
                info.display_width, info.display_height = info.height, info.width
            else:
                info.display_width, info.display_height = info.width, info.height
            # Fallback duration from stream if format duration missing.
            if info.duration_ms == 0 and s.get("duration"):
                try:
                    info.duration_ms = max(0, int(round(float(s["duration"]) * 1000.0)))
                except ValueError:
                    pass

        elif ctype == "audio" and not info.has_audio:
            info.has_audio = True
            info.audio_codec = str(s.get("codec_name") or "")
            info.sample_rate = int(s.get("sample_rate") or 0)
            info.channels = int(s.get("channels") or 0)
            info.aac_priming_note = info.audio_codec.lower() == "aac"
            st = s.get("start_time")
            if st is not None:
                try:
                    info.audio_start_ms = int(round(float(st) * 1000.0))
                except ValueError:
                    pass
            if info.duration_ms == 0 and s.get("duration"):
                try:
                    info.duration_ms = max(0, int(round(float(s["duration"]) * 1000.0)))
                except ValueError:
                    pass

    if not info.has_video and not info.has_audio:
        raise RuntimeError(f"No playable video or audio streams found in: {p}")

    return info
