"""Processing profiles and runtime resource guardrails."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

USER_ENV_PATH = Path.home() / ".config" / "usie" / ".env"


def load_user_env(path: Optional[Path] = None) -> list[str]:
    """Load KEY=VALUE pairs from ~/.config/usie/.env without overriding existing env vars.

    Never prints or logs secret values. Returns only the list of loaded key names.
    """
    p = path or USER_ENV_PATH
    if not p.is_file():
        return []
    loaded: list[str] = []
    try:
        for raw_line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val
                loaded.append(key)
    except OSError:
        return []
    return loaded


@dataclass(frozen=True)
class Profile:
    """Resource-bounded configuration for a single-decode perception pass."""

    name: str
    target_fps: Optional[float]          # None = native source FPS (capped by max_fps)
    max_fps: float
    max_dim: int                         # Longer side scaled down to at most max_dim (even)
    audio_sr: int = 16000                # Mono analysis sample rate (Hz)
    audio_win_ms: float = 25.0           # Short-time spectral window (ms)
    audio_hop_ms: float = 10.0           # Hop size (ms)
    yin_win_ms: float = 40.0             # F0 pitch estimation window (ms)
    block_cols: int = 8                  # Coarse motion grid columns
    block_rows: int = 6                  # Coarse motion grid rows
    cut_threshold: float = 0.36          # Hard-cut Bhattacharyya/luma fused threshold
    soft_cut_threshold: float = 0.20     # Soft-cut / dissolve threshold
    timeline_bin_ms: int = 1000          # Default compact bin duration for scan_timeline
    max_window_ms: int = 30000           # Guardrail for inspect_window / clip requests
    ffmpeg_threads: int = 2              # Avoid oversubscribing mobile ARM cores
    default_clip_bytes: int = 2_000_000  # 2 MiB default encoded clip cap
    audio_chunk_samples: int = 4096      # Streaming PCM read block (16 KB float32)


PROFILES: Dict[str, Profile] = {
    "fast": Profile(
        name="fast",
        target_fps=5.0,
        max_fps=5.0,
        max_dim=128,
        block_cols=6,
        block_rows=4,
        timeline_bin_ms=2000,
    ),
    "balanced": Profile(
        name="balanced",
        target_fps=10.0,
        max_fps=12.0,
        max_dim=160,
        block_cols=8,
        block_rows=6,
        timeline_bin_ms=1000,
    ),
    "detailed": Profile(
        name="detailed",
        target_fps=None,
        max_fps=24.0,
        max_dim=224,
        block_cols=10,
        block_rows=8,
        timeline_bin_ms=500,
    ),
}


def get_profile(name: Optional[str] = None) -> Profile:
    """Resolve a profile name (default: balanced)."""
    key = (name or "balanced").strip().lower()
    if key not in PROFILES:
        valid = ", ".join(sorted(PROFILES))
        raise ValueError(f"Unknown profile {name!r}; expected one of: {valid}")
    return PROFILES[key]


def compute_analysis_dims(width: int, height: int, max_dim: int) -> tuple[int, int]:
    """Scale (width, height) so longest side <= max_dim without upscaling, even dims."""
    if width <= 0 or height <= 0:
        return (0, 0)
    longest = max(width, height)
    if longest <= max_dim:
        out_w, out_h = width, height
    else:
        scale = max_dim / float(longest)
        out_w = max(16, int(round(width * scale)))
        out_h = max(16, int(round(height * scale)))
    # Ensure even dimensions for YUV/H.264 compatibility and clean block slicing.
    out_w = max(16, out_w - (out_w % 2))
    out_h = max(16, out_h - (out_h % 2))
    return (out_w, out_h)
