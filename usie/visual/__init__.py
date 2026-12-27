"""Streaming pure-numpy temporal visual perception (zero disk frame files).

Processes one RGB24 frame at a time and immediately discards the raw pixel buffer,
retaining only a compact per-frame feature summary and the previous grayscale frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import sys
from typing import Deque, Optional

import numpy as np

from ..core.config import Profile
from .embeddings import ONNXClipEmbedder, SIGNATURE_NAME, embed_frame

_DC_SLOTS = {"slots": True} if sys.version_info >= (3, 10) else {}

_ZONE_NAMES = (
    ("top_left", "top_center", "top_right"),
    ("mid_left", "center", "mid_right"),
    ("bottom_left", "bottom_center", "bottom_right"),
)


def _direction_label(dx: float, dy: float, min_mag: float = 0.45) -> str:
    mag = float(np.hypot(dx, dy))
    if mag < min_mag:
        return "stationary"
    if abs(dx) >= abs(dy):
        return "left_to_right" if dx > 0 else "right_to_left"
    return "up_to_down" if dy > 0 else "down_to_up"


def _mad(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    med = float(np.median(arr))
    return float(np.median(np.abs(arr - med)))


@dataclass(**_DC_SLOTS)
class VisualSample:
    pts_ms: int
    dt_ms: int
    motion_raw: float       # Mean absolute gray diff (0..1)
    motion_rate: float      # Normalized motion per 100ms (VFR-safe!)
    motion_peak: float      # 98th percentile diff (catches small transient moves)
    hist_dist: float        # Bhattacharyya distance vs previous frame (0..1)
    luma: float             # Mean brightness (0..1)
    contrast: float         # Gray std dev (0..1)
    saturation: float       # Approximate HSV saturation (0..1)
    warmth: float           # (R - B) / 255 (-1..1)
    dx: float               # Block-match dominant shift X (pixels/frame)
    dy: float               # Block-match dominant shift Y (pixels/frame)
    dir_label: str
    dir_conf: float         # Coherence of block motion vectors (0..1)
    is_global_motion: bool  # True when camera pan/tilt dominates
    is_black: bool
    is_freeze: bool
    active_regions: list[str] = field(default_factory=list)

    def to_compact(self) -> dict:
        return {
            "t_ms": self.pts_ms,
            "motion": round(self.motion_rate, 3),
            "peak": round(self.motion_peak, 3),
            "hist_d": round(self.hist_dist, 3),
            "luma": round(self.luma, 3),
            "sat": round(self.saturation, 3),
            "warm": round(self.warmth, 3),
            "dir": self.dir_label,
            "dx": round(self.dx, 2),
            "dy": round(self.dy, 2),
            "dconf": round(self.dir_conf, 2),
            "zones": self.active_regions,
            "black": self.is_black,
            "freeze": self.is_freeze,
        }


@dataclass
class KeyframeRecord:
    pts_ms: int
    reason: str
    descriptor: str
    vector: np.ndarray
    luma: float
    warmth: float
    saturation: float
    motion: float
    dir_label: str


@dataclass
class VisualResult:
    samples: list[VisualSample]
    events: list[dict]
    summary: dict
    keyframes: list[KeyframeRecord] = field(default_factory=list)


class StreamingVisualAnalyzer:
    """Bounded-RAM temporal visual analyzer driven frame-by-frame."""

    def __init__(
        self,
        profile: Profile,
        embedder: Optional[ONNXClipEmbedder] = None,
        max_keyframes: int = 180,
    ) -> None:
        self.profile = profile
        self._embedder = embedder
        self._max_keyframes = int(max_keyframes)
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_hist: Optional[np.ndarray] = None
        self._prev_pts_ms: Optional[int] = None
        self._prev_dir: str = "stationary"
        self._motion_hist: Deque[float] = deque(maxlen=60)
        self._last_kf_ms: int = -10_000
        self.samples: list[VisualSample] = []
        self.keyframes: list[KeyframeRecord] = []

    def _color_hist(self, rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
        # Compact 48-bin normalized distribution: 24 luma + 8 R + 8 G + 8 B.
        hy, _ = np.histogram(gray, bins=24, range=(0.0, 255.0))
        hr, _ = np.histogram(rgb[:, :, 0], bins=8, range=(0.0, 255.0))
        hg, _ = np.histogram(rgb[:, :, 1], bins=8, range=(0.0, 255.0))
        hb, _ = np.histogram(rgb[:, :, 2], bins=8, range=(0.0, 255.0))
        h = np.concatenate([hy * 2.0, hr, hg, hb]).astype(np.float32)
        s = float(h.sum())
        if s > 0:
            h /= s
        return h

    def _bhattacharyya(self, h1: np.ndarray, h2: np.ndarray) -> float:
        bc = float(np.sum(np.sqrt(np.maximum(h1 * h2, 0.0))))
        bc = min(1.0, max(0.0, bc))
        return float(np.sqrt(max(0.0, 1.0 - bc)))

    def _estimate_block_motion(
        self, prev_g: np.ndarray, curr_g: np.ndarray, search: int = 4
    ) -> tuple[float, float, float, bool]:
        """Vectorized SAD block matching across a coarse grid.

        Sign convention: if an object moves left->right, pixels at prev[y, x]
        appear at curr[y, x + dx], yielding positive dx.
        """
        h, w = curr_g.shape
        margin = search
        if h <= 2 * margin + 8 or w <= 2 * margin + 8:
            return (0.0, 0.0, 0.0, False)

        cols = max(2, min(self.profile.block_cols, (w - 2 * margin) // 6))
        rows = max(2, min(self.profile.block_rows, (h - 2 * margin) // 6))
        bw = (w - 2 * margin) // cols
        bh = (h - 2 * margin) // rows
        if bw < 4 or bh < 4:
            return (0.0, 0.0, 0.0, False)

        use_h = rows * bh
        use_w = cols * bw
        y0, y1 = margin, margin + use_h
        x0, x1 = margin, margin + use_w

        ref_grid = prev_g[y0:y1, x0:x1].reshape(rows, bh, cols, bw)
        # Skip low-variance flat blocks (sky/solid wall).
        ref_std = ref_grid.std(axis=(1, 3))
        textured = ref_std >= 4.0
        if not np.any(textured):
            return (0.0, 0.0, 0.0, False)

        ref_full = prev_g[y0:y1, x0:x1]
        zero_sad = np.abs(curr_g[y0:y1, x0:x1] - ref_full).reshape(rows, bh, cols, bw).mean(axis=(1, 3))
        active = textured & (zero_sad >= 1.8)
        if not np.any(active):
            return (0.0, 0.0, 0.0, False)

        best_sad = zero_sad.copy()
        best_dx = np.zeros((rows, cols), dtype=np.int16)
        best_dy = np.zeros((rows, cols), dtype=np.int16)

        # Coarse stride-2 global shift sweep (24 vectorized numpy ops instead of rows*cols*34 loops!).
        step_shifts = list(range(-search, search + 1, 2))
        for sy in step_shifts:
            for sx in step_shifts:
                if sx == 0 and sy == 0:
                    continue
                cand = curr_g[y0 + sy : y1 + sy, x0 + sx : x1 + sx]
                sad = np.abs(cand - ref_full).reshape(rows, bh, cols, bw).mean(axis=(1, 3))
                better = active & (sad < best_sad)
                if np.any(better):
                    best_sad[better] = sad[better]
                    best_dx[better] = sx
                    best_dy[better] = sy

        # Vectorized +/-1 refinement around each block's coarse winner (at most 9 shifts).
        # Evaluate only active blocks via neighbor shift search.
        c_dx = best_dx.copy()
        c_dy = best_dy.copy()
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                if ox == 0 and oy == 0:
                    continue
                cand_dx = c_dx + ox
                cand_dy = c_dy + oy
                # Check unique in-bounds (sx, sy) pairs among active blocks.
                valid = active & (cand_dx >= -search) & (cand_dx <= search) & (cand_dy >= -search) & (cand_dy <= search)
                if not np.any(valid):
                    continue
                pairs = np.unique(np.stack([cand_dy[valid], cand_dx[valid]], axis=1), axis=0)
                for sy_i, sx_i in pairs:
                    sy_v, sx_v = int(sy_i), int(sx_i)
                    mask = valid & (cand_dy == sy_v) & (cand_dx == sx_v)
                    cand = curr_g[y0 + sy_v : y1 + sy_v, x0 + sx_v : x1 + sx_v]
                    sad = np.abs(cand - ref_full).reshape(rows, bh, cols, bw).mean(axis=(1, 3))
                    better = mask & (sad < best_sad)
                    if np.any(better):
                        best_sad[better] = sad[better]
                        best_dx[better] = sx_v
                        best_dy[better] = sy_v

        moved = active & ((best_dx != 0) | (best_dy != 0))
        if not np.any(moved):
            return (0.0, 0.0, 0.0, False)

        rel_gain = (zero_sad - best_sad) / np.maximum(zero_sad, 1e-6)
        trusted = moved & (rel_gain > 0.12)
        if not np.any(trusted):
            return (0.0, 0.0, 0.0, False)

        vx = best_dx[trusted].astype(np.float32)
        vy = best_dy[trusted].astype(np.float32)
        wg = rel_gain[trusted].astype(np.float32)
        med_dx = float(np.median(vx))
        med_dy = float(np.median(vy))
        mean_dx = float(np.sum(vx * wg) / np.sum(wg))
        mean_dy = float(np.sum(vy * wg) / np.sum(wg))
        mags = np.hypot(vx, vy)
        mean_mag = float(np.mean(mags))
        res_mag = float(np.hypot(mean_dx, mean_dy))
        coherence = min(1.0, res_mag / max(mean_mag, 1e-6))
        coverage = float(np.sum(trusted)) / float(rows * cols)
        conf = min(1.0, coherence * float(np.mean(wg)) * 2.2)
        is_global = coverage >= 0.55 and coherence >= 0.72
        if coherence >= 0.65:
            return (med_dx, med_dy, round(conf, 3), is_global)
        return (mean_dx, mean_dy, round(conf, 3), False)

    def _active_zones(self, diff: np.ndarray) -> list[str]:
        h, w = diff.shape
        if h < 6 or w < 6:
            return []
        scores: list[tuple[float, str]] = []
        for r in range(3):
            y0, y1 = (r * h) // 3, ((r + 1) * h) // 3
            for c in range(3):
                x0, x1 = (c * w) // 3, ((c + 1) * w) // 3
                val = float(np.mean(diff[y0:y1, x0:x1])) / 255.0
                if val >= 0.015:
                    scores.append((val, _ZONE_NAMES[r][c]))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [name for _, name in scores[:3]]

    def push(self, pts_ms: int, rgb_frame: np.ndarray) -> VisualSample:
        """Analyze one RGB24 frame in memory and drop frame references immediately."""
        rgb = rgb_frame.astype(np.float32)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        luma = float(np.mean(gray)) / 255.0
        contrast = float(np.std(gray)) / 255.0

        cmax = np.max(rgb, axis=2)
        cmin = np.min(rgb, axis=2)
        sat = float(np.mean((cmax - cmin) / (cmax + 1e-6)))
        warmth = float(np.mean(rgb[:, :, 0] - rgb[:, :, 2])) / 255.0
        hist = self._color_hist(rgb, gray)
        is_black = bool(luma < 0.045 and contrast < 0.025)

        if self._prev_gray is None or self._prev_hist is None or self._prev_pts_ms is None:
            dt_ms = int(round(1000.0 / max(self.profile.target_fps or self.profile.max_fps, 1.0)))
            sample = VisualSample(
                pts_ms=pts_ms,
                dt_ms=dt_ms,
                motion_raw=0.0,
                motion_rate=0.0,
                motion_peak=0.0,
                hist_dist=0.0,
                luma=luma,
                contrast=contrast,
                saturation=sat,
                warmth=warmth,
                dx=0.0,
                dy=0.0,
                dir_label="stationary",
                dir_conf=0.0,
                is_global_motion=False,
                is_black=is_black,
                is_freeze=False,
                active_regions=[],
            )
        else:
            dt_ms = max(1, pts_ms - self._prev_pts_ms)
            diff = np.abs(gray - self._prev_gray)
            motion_raw = float(np.mean(diff)) / 255.0
            # Normalize to a 100ms reference step so VFR cadence changes don't skew scores.
            motion_rate = motion_raw * (100.0 / float(dt_ms))
            motion_peak = float(np.percentile(diff, 98)) / 255.0
            hist_dist = self._bhattacharyya(self._prev_hist, hist)
            is_freeze = bool(motion_raw < 0.004 and motion_peak < 0.018)
            zones = self._active_zones(diff) if not is_freeze else []

            dx = dy = dir_conf = 0.0
            is_global = False
            if motion_peak >= 0.035 and hist_dist < self.profile.cut_threshold:
                dx, dy, dir_conf, is_global = self._estimate_block_motion(self._prev_gray, gray)
            dir_label = _direction_label(dx, dy) if dir_conf >= 0.18 else "stationary"

            sample = VisualSample(
                pts_ms=pts_ms,
                dt_ms=dt_ms,
                motion_raw=motion_raw,
                motion_rate=motion_rate,
                motion_peak=motion_peak,
                hist_dist=hist_dist,
                luma=luma,
                contrast=contrast,
                saturation=sat,
                warmth=warmth,
                dx=dx,
                dy=dy,
                dir_label=dir_label,
                dir_conf=dir_conf,
                is_global_motion=is_global,
                is_black=is_black,
                is_freeze=is_freeze,
                active_regions=zones,
            )

        # Capture compact in-memory keyframe descriptor at shot starts, scene cuts,
        # or strong motion peaks (spaced >= 1.2s apart, capped at max_keyframes).
        if len(self.keyframes) < self._max_keyframes:
            kf_reason: Optional[str] = None
            if not self.keyframes:
                kf_reason = "shot_start"
            elif sample.hist_dist >= self.profile.cut_threshold and (pts_ms - self._last_kf_ms >= 350):
                kf_reason = "scene_cut"
            elif sample.hist_dist >= self.profile.soft_cut_threshold and (pts_ms - self._last_kf_ms >= 1200):
                kf_reason = "soft_cut"
            elif sample.motion_peak >= 0.25 and (pts_ms - self._last_kf_ms >= 1500):
                kf_reason = "motion_peak"
            elif pts_ms - self._last_kf_ms >= 10_000:
                kf_reason = "periodic_anchor"
            if kf_reason is not None:
                desc_name, vec = embed_frame(rgb_frame, self._embedder)
                self.keyframes.append(
                    KeyframeRecord(
                        pts_ms=pts_ms,
                        reason=kf_reason,
                        descriptor=desc_name,
                        vector=vec,
                        luma=sample.luma,
                        warmth=sample.warmth,
                        saturation=sample.saturation,
                        motion=sample.motion_rate,
                        dir_label=sample.dir_label,
                    )
                )
                self._last_kf_ms = pts_ms

        self._prev_gray = gray
        self._prev_hist = hist
        self._prev_pts_ms = pts_ms
        self._motion_hist.append(sample.motion_raw)
        self.samples.append(sample)
        return sample

    def finalize(self) -> VisualResult:
        """Detect cuts, motion bursts, direction flips, freezes, blacks, and mood shifts."""
        samples = self.samples
        if not samples:
            return VisualResult(samples=[], events=[], summary={"frame_count": 0})

        events: list[dict] = []
        motions = np.asarray([s.motion_raw for s in samples], dtype=np.float32)
        peaks = np.asarray([s.motion_peak for s in samples], dtype=np.float32)
        med_m = float(np.median(motions))
        mad_m = _mad(motions)
        burst_thr = max(0.035, med_m + 3.0 * max(mad_m, 0.006))
        peak_med = float(np.median(peaks))
        peak_mad = _mad(peaks)
        peak_thr = max(0.09, peak_med + 3.5 * max(peak_mad, 0.015))

        last_cut_ms = -10_000
        last_burst_ms = -10_000
        last_dir_ms = -10_000
        prev_moving_dir = "stationary"

        # 1. Scene cuts (hard vs soft), motion bursts, direction changes.
        for i, s in enumerate(samples):
            if i == 0:
                continue
            is_hard_cut = (
                s.hist_dist >= self.profile.cut_threshold
                or (s.motion_raw >= 0.28 and s.hist_dist >= 0.22)
            )
            is_soft_cut = (not is_hard_cut) and (
                s.hist_dist >= self.profile.soft_cut_threshold
                and abs(s.luma - samples[i - 1].luma) >= 0.08
            )
            if (is_hard_cut or is_soft_cut) and (s.pts_ms - last_cut_ms >= 220):
                kind = "hard" if is_hard_cut else "soft"
                conf = min(0.99, s.hist_dist / max(self.profile.cut_threshold, 1e-3) * 0.78)
                events.append({
                    "type": "scene_cut",
                    "subtype": kind,
                    "start_ms": s.pts_ms,
                    "end_ms": s.pts_ms,
                    "confidence": round(conf, 2),
                    "source": "measured",
                    "modality": "visual",
                    "data": {
                        "hist_dist": round(s.hist_dist, 3),
                        "luma_jump": round(s.luma - samples[i - 1].luma, 3),
                    },
                })
                last_cut_ms = s.pts_ms
                prev_moving_dir = "stationary"
                continue

            if (s.motion_raw >= burst_thr or s.motion_peak >= peak_thr) and (s.pts_ms - last_burst_ms >= 180):
                rel_score = max(s.motion_raw / burst_thr, s.motion_peak / peak_thr)
                conf = min(0.98, 0.45 + 0.25 * (rel_score - 1.0))
                events.append({
                    "type": "motion_burst",
                    "subtype": "global_pan" if s.is_global_motion else "local_action",
                    "start_ms": s.pts_ms,
                    "end_ms": s.pts_ms + s.dt_ms,
                    "confidence": round(conf, 2),
                    "source": "measured",
                    "modality": "visual",
                    "data": {
                        "motion": round(s.motion_rate, 3),
                        "peak": round(s.motion_peak, 3),
                        "direction": s.dir_label,
                        "dx": round(s.dx, 2),
                        "dy": round(s.dy, 2),
                        "dir_conf": round(s.dir_conf, 2),
                        "zones": s.active_regions,
                    },
                })
                last_burst_ms = s.pts_ms

            if s.dir_label != "stationary" and s.dir_conf >= 0.35:
                if (
                    prev_moving_dir != "stationary"
                    and s.dir_label != prev_moving_dir
                    and s.pts_ms - last_dir_ms >= 250
                ):
                    events.append({
                        "type": "direction_change",
                        "subtype": f"{prev_moving_dir}_to_{s.dir_label}",
                        "start_ms": s.pts_ms,
                        "end_ms": s.pts_ms + s.dt_ms,
                        "confidence": round(min(0.95, s.dir_conf), 2),
                        "source": "measured",
                        "modality": "visual",
                        "data": {"from": prev_moving_dir, "to": s.dir_label, "dx": round(s.dx, 2), "dy": round(s.dy, 2)},
                    })
                    last_dir_ms = s.pts_ms
                prev_moving_dir = s.dir_label

        # 2. Freeze and black intervals.
        def _collect_runs(flag_attr: str, event_type: str, min_ms: int) -> None:
            run_start: Optional[int] = None
            run_end = 0
            for s in samples:
                val = getattr(s, flag_attr)
                if val:
                    if run_start is None:
                        run_start = s.pts_ms
                    run_end = s.pts_ms + s.dt_ms
                elif run_start is not None:
                    if run_end - run_start >= min_ms:
                        events.append({
                            "type": event_type,
                            "subtype": "interval",
                            "start_ms": run_start,
                            "end_ms": run_end,
                            "confidence": 0.9,
                            "source": "measured",
                            "modality": "visual",
                            "data": {"duration_ms": run_end - run_start},
                        })
                    run_start = None
            if run_start is not None and run_end - run_start >= min_ms:
                events.append({
                    "type": event_type,
                    "subtype": "interval",
                    "start_ms": run_start,
                    "end_ms": run_end,
                    "confidence": 0.9,
                    "source": "measured",
                    "modality": "visual",
                    "data": {"duration_ms": run_end - run_start},
                })

        _collect_runs("is_freeze", "stillness", min_ms=1000)
        _collect_runs("is_black", "black_interval", min_ms=150)

        # 3. Color mood shifts comparing consecutive ~1.5s windows.
        win = max(3, int(round(1500.0 / max(samples[0].dt_ms if samples else 100, 1))))
        if len(samples) >= 2 * win:
            last_mood_ms = -10_000
            for i in range(win, len(samples) - win + 1, max(1, win // 2)):
                a = samples[i - win:i]
                b = samples[i:i + win]
                dl = float(np.mean([x.luma for x in b]) - np.mean([x.luma for x in a]))
                dw = float(np.mean([x.warmth for x in b]) - np.mean([x.warmth for x in a]))
                ds = float(np.mean([x.saturation for x in b]) - np.mean([x.saturation for x in a]))
                shift = max(abs(dl), abs(dw) * 1.2, abs(ds) * 0.9)
                t_ms = samples[i].pts_ms
                if shift >= 0.14 and t_ms - last_mood_ms >= 1500:
                    descriptors = []
                    if dl >= 0.12:
                        descriptors.append("brighter")
                    elif dl <= -0.12:
                        descriptors.append("darker")
                    if dw >= 0.10:
                        descriptors.append("warmer")
                    elif dw <= -0.10:
                        descriptors.append("cooler")
                    if ds >= 0.14:
                        descriptors.append("more_vivid")
                    elif ds <= -0.14:
                        descriptors.append("more_muted")
                    events.append({
                        "type": "color_mood_shift",
                        "subtype": "_".join(descriptors) or "shift",
                        "start_ms": t_ms,
                        "end_ms": samples[min(len(samples) - 1, i + win - 1)].pts_ms,
                        "confidence": round(min(0.95, shift / 0.25), 2),
                        "source": "measured",
                        "modality": "visual",
                        "data": {"dluma": round(dl, 3), "dwarmth": round(dw, 3), "dsat": round(ds, 3)},
                    })
                    last_mood_ms = t_ms

        events.sort(key=lambda e: (e["start_ms"], e["type"]))

        avg_luma = float(np.mean([s.luma for s in samples]))
        avg_sat = float(np.mean([s.saturation for s in samples]))
        avg_warm = float(np.mean([s.warmth for s in samples]))
        mood_tags = []
        mood_tags.append("dark" if avg_luma < 0.28 else ("bright" if avg_luma > 0.62 else "mid_key"))
        mood_tags.append("warm" if avg_warm > 0.06 else ("cool" if avg_warm < -0.06 else "neutral_tone"))
        mood_tags.append("vivid" if avg_sat > 0.42 else ("muted" if avg_sat < 0.18 else "balanced_color"))

        dir_counts: dict[str, int] = {}
        for s in samples:
            if s.dir_label != "stationary" and s.dir_conf >= 0.3:
                dir_counts[s.dir_label] = dir_counts.get(s.dir_label, 0) + 1
        dom_dir = max(dir_counts, key=dir_counts.get) if dir_counts else "stationary"

        hard_cuts = sum(1 for e in events if e["type"] == "scene_cut" and e["subtype"] == "hard")
        soft_cuts = sum(1 for e in events if e["type"] == "scene_cut" and e["subtype"] == "soft")
        duration_s = max(0.001, (samples[-1].pts_ms - samples[0].pts_ms + samples[-1].dt_ms) / 1000.0)
        summary = {
            "frame_count": len(samples),
            "avg_motion": round(float(np.mean([s.motion_rate for s in samples])), 3),
            "peak_motion": round(float(np.max([s.motion_rate for s in samples])), 3),
            "hard_cuts": hard_cuts,
            "soft_cuts": soft_cuts,
            "cuts_per_min": round(hard_cuts * 60.0 / duration_s, 1),
            "motion_bursts": sum(1 for e in events if e["type"] == "motion_burst"),
            "direction_changes": sum(1 for e in events if e["type"] == "direction_change"),
            "dominant_direction": dom_dir,
            "dominant_mood": "_".join(mood_tags),
            "avg_luma": round(avg_luma, 3),
            "avg_saturation": round(avg_sat, 3),
            "avg_warmth": round(avg_warm, 3),
            "freeze_ratio": round(sum(1 for s in samples if s.is_freeze) / float(len(samples)), 3),
            "black_ratio": round(sum(1 for s in samples if s.is_black) / float(len(samples)), 3),
            "keyframes_indexed": len(self.keyframes),
            "embedding_backend": self._embedder.name if self._embedder is not None else SIGNATURE_NAME,
        }
        return VisualResult(samples=samples, events=events, summary=summary, keyframes=self.keyframes)
