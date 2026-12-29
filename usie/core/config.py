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


def save_user_env_vars(updates: dict[str, str], path: Optional[Path] = None) -> Path:
    """Persist KEY=VALUE updates into ~/.config/usie/.env with mode 0600 (zero secret echo)."""
    p = path or USER_ENV_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if p.exists():
        drop = {f"{k}=" for k in updates.keys()}
        lines = [
            ln for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines()
            if not any(ln.startswith(prefix) for prefix in drop)
        ]
    for k, v in updates.items():
        clean_k = str(k).strip()
        clean_v = str(v).replace("\r", "").replace("\n", "").strip()
        if clean_k and clean_v:
            lines.append(f"{clean_k}={clean_v}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(p, 0o600)
    return p


GROQ_KEY_VARS: tuple[str, ...] = (
    "GROQ_API_KEY",
    "GROQ_API_KEY_2",
    "GROQ_API_KEY_3",
    "GROQ_API_KEY_4",
)


def get_groq_api_keys() -> list[str]:
    """Return up to 4 configured Groq API keys in priority order (deduplicated, zero echo)."""
    keys: list[str] = []
    seen: set[str] = set()
    for var in GROQ_KEY_VARS:
        val = (os.environ.get(var) or "").strip()
        if val and val not in seen:
            keys.append(val)
            seen.add(val)
    extra = (os.environ.get("GROQ_API_KEYS") or "").strip()
    if extra:
        for part in extra.split(","):
            val = part.strip()
            if val and val not in seen:
                keys.append(val)
                seen.add(val)
    return keys[:4]


def validate_custom_base_url(raw_url: str) -> str:
    """Validate and normalize a user-supplied custom AI platform URL safely."""
    import urllib.parse

    u = str(raw_url or "").strip()
    if not u or any(ch.isspace() for ch in u):
        raise ValueError("Custom platform URL must be non-empty and contain no spaces.")
    low = u.lower()
    if low.startswith(("file://", "javascript:", "data:", "pipe:", "concat:", "subfile:", "content://")):
        raise ValueError(f"Rejected unsafe custom platform URL scheme: {u[:48]}")
    if "://" not in u:
        u = "https://" + u
    parsed = urllib.parse.urlparse(u)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(f"Invalid custom platform URL: {u[:64]}")
    if parsed.scheme == "http" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Plain http:// is only allowed for localhost/127.0.0.1; use https:// for remote APIs.")
    return u.rstrip("/")


def get_custom_api_config() -> dict[str, str]:
    """Return user-configured custom OpenAI-compatible platform settings (never logs secrets)."""
    return {
        "base_url": (os.environ.get("CUSTOM_API_BASE_URL") or "").strip(),
        "api_key": (os.environ.get("CUSTOM_API_KEY") or "").strip(),
        "model": (os.environ.get("CUSTOM_API_MODEL") or "").strip(),
    }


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
