"""Zero-disk keyframe visual signature memory + optional ONNX MobileCLIP slot.

Default backend (`visual_signature_v1`):
  - Pure NumPy, ZERO PyTorch, ZERO ONNX, ZERO disk image files.
  - Computes a 128-dim L2-normalized spatial color + warmth + saturation +
    gradient-structure vector (512 bytes float32) right from the in-memory
    RGB24 frame at shot starts, scene cuts, and salient motion peaks.
  - Ideal for fast cosine-similarity retrieval of recurring scenes, flashbacks,
    visually similar shots, and camera compositions.
  - Explicitly NOT a semantic text-image CLIP model (labelled honestly via
    `descriptor="visual_signature_v1"`).

Optional backend (`onnx_clip`):
  - Drop-in interface when `onnxruntime` and a local quantized MobileCLIP/CLIP
    image encoder `.onnx` model are available (e.g., desktop Linux/macOS/x86).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

SIGNATURE_DIM = 128
SIGNATURE_NAME = "visual_signature_v1"


def compute_visual_signature(rgb_frame: np.ndarray) -> np.ndarray:
    """Compute a 128-dim L2-normalized float32 visual descriptor from an RGB24 frame."""
    rgb = rgb_frame.astype(np.float32)
    h, w, _ = rgb.shape
    if h < 4 or w < 4:
        return np.zeros(SIGNATURE_DIM, dtype=np.float32)

    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    cmax = np.max(rgb, axis=2)
    cmin = np.min(rgb, axis=2)
    sat = (cmax - cmin) / (cmax + 1e-6)
    warm = (rgb[:, :, 0] - rgb[:, :, 2]) / 255.0  # [-1, 1]

    parts: list[np.ndarray] = []

    # 1. 2x2 spatial grid color/tone histograms (4 * (8+4+4) = 64 dims).
    mh, mw = h // 2, w // 2
    for r0, r1 in ((0, mh), (mh, h)):
        for c0, c1 in ((0, mw), (mw, w)):
            gh, _ = np.histogram(gray[r0:r1, c0:c1], bins=8, range=(0.0, 255.0))
            wh, _ = np.histogram(warm[r0:r1, c0:c1], bins=4, range=(-1.0, 1.0))
            sh, _ = np.histogram(sat[r0:r1, c0:c1], bins=4, range=(0.0, 1.0))
            area = max(1.0, float((r1 - r0) * (c1 - c0)))
            parts.append(gh.astype(np.float32) / area)
            parts.append(wh.astype(np.float32) / area)
            parts.append(sh.astype(np.float32) / area)

    # 2. 4x4 spatial layout: mean luma + abs dx + abs dy (4*4*3 = 48 dims).
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1])) / 255.0
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :])) / 255.0
    layout = np.empty(48, dtype=np.float32)
    idx = 0
    for r in range(4):
        y0, y1 = (r * h) // 4, ((r + 1) * h) // 4
        for c in range(4):
            x0, x1 = (c * w) // 4, ((c + 1) * w) // 4
            if y1 <= y0 or x1 <= x0:
                layout[idx : idx + 3] = 0.0
            else:
                layout[idx] = float(np.mean(gray[y0:y1, x0:x1])) / 255.0
                layout[idx + 1] = float(np.mean(gx[y0:y1, x0:x1])) * 3.0
                layout[idx + 2] = float(np.mean(gy[y0:y1, x0:x1])) * 3.0
            idx += 3
    parts.append(layout)

    # 3. Global summary: RGB means/stds, luma percentiles, edge density, warmth/sat stats (16 dims).
    r_ch, g_ch, b_ch = rgb[:, :, 0] / 255.0, rgb[:, :, 1] / 255.0, rgb[:, :, 2] / 255.0
    gray_n = gray / 255.0
    p10, p50, p90 = np.percentile(gray_n, [10, 50, 90])
    edge_mag = np.hypot(gx, gy)
    glob = np.asarray(
        [
            float(np.mean(r_ch)),
            float(np.mean(g_ch)),
            float(np.mean(b_ch)),
            float(np.std(r_ch)),
            float(np.std(g_ch)),
            float(np.std(b_ch)),
            float(p10),
            float(p50),
            float(p90),
            float(np.mean(sat)),
            float(np.std(sat)),
            float(np.mean(warm)),
            float(np.std(warm)),
            float(np.mean(edge_mag)) * 3.0,
            float(np.percentile(edge_mag, 90)) * 2.0,
            float(np.mean(edge_mag > 0.08)),
        ],
        dtype=np.float32,
    )
    parts.append(glob)

    vec = np.concatenate(parts).astype(np.float32)
    assert vec.shape[0] == SIGNATURE_DIM
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def pack_vector(vec: np.ndarray) -> bytes:
    """Serialize float32 vector compactly for SQLite BLOB storage."""
    return np.asarray(vec, dtype=np.float32).tobytes()


def unpack_vector(blob: bytes) -> np.ndarray:
    """Deserialize float32 vector from SQLite BLOB."""
    return np.frombuffer(blob, dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8 or a.shape != b.shape:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class ONNXClipEmbedder:
    """Optional pluggable MobileCLIP/CLIP ONNX image embedder (desktop/x86/ARM w/ wheel)."""

    def __init__(self, model_path: str, input_size: int = 224) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Optional dependency `onnxruntime` is not installed (no Termux ARM64 wheel available). "
                "USIE's built-in pure-NumPy `visual_signature_v1` keyframe memory works with zero extra packages."
            ) from exc
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._size = int(input_size)
        self.name = "onnx_clip"

    def embed(self, rgb_frame: np.ndarray) -> np.ndarray:
        """Resize via nearest/bilinear numpy indexing and run ONNX image encoder."""
        h, w, _ = rgb_frame.shape
        ys = np.linspace(0, h - 1, self._size).astype(np.int32)
        xs = np.linspace(0, w - 1, self._size).astype(np.int32)
        resized = rgb_frame[np.ix_(ys, xs)].astype(np.float32) / 255.0
        # Standard CLIP normalization (CHW batch=1).
        mean = np.asarray([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        std = np.asarray([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        chw = ((resized - mean) / std).transpose(2, 0, 1)[None, ...]
        out = self._session.run(None, {self._input_name: chw})[0].reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(out))
        return out / norm if norm > 1e-8 else out


def embed_frame(rgb_frame: np.ndarray, embedder: Optional[ONNXClipEmbedder] = None) -> tuple[str, np.ndarray]:
    if embedder is not None:
        return (embedder.name, embedder.embed(rgb_frame))
    return (SIGNATURE_NAME, compute_visual_signature(rgb_frame))
