"""Adaptive Smart Change-Gate (salience trigger) using FFT phase correlation.

Detects NOVELTY rather than raw movement so USIE never spams AI API calls during
camera pan/shake AND never misses subtle events like on-screen text popping up
or a character speaking while standing still.

Math (adapted from GPT-6.3 Astra v0.5.0 architecture review):
  - Global translation estimated via 2D FFT phase correlation on downscaled gray frame.
  - Residual novelty R = mean(|motion_compensated(curr) - prev|) / 1.0 (0..255 scale).
  - Adaptive threshold T = max(floor, median(R_10s) + k * 1.4826 * MAD(R_10s)).
  - Schmitt-trigger hysteresis: fire after 2 consecutive exceedances; rearm after
    3 frames below 0.5 * T.
  - Independent triggers (never gated behind visual motion!):
      * hard scene cut (histogram Bhattacharyya distance)
      * persistent localized edge change (catches on-screen text / UI popups)
      * audio RMS spike / onset / vocal burst
      * new caption utterance delta
  - Cooldown (default 2.0 s) + idle heartbeat (default 30.0 s).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional

import numpy as np


@dataclass(frozen=True)
class GateConfig:
    residual_floor: float = 6.0          # Out of 255 mean abs residual
    mad_k: float = 4.0                   # Robust sigma multiplier (1.4826 * MAD)
    rolling_window: int = 50             # ~10 s at 5 FPS
    trigger_streak: int = 2              # Consecutive frames above T to fire
    rearm_streak: int = 3                # Consecutive frames below 0.5*T to rearm
    rearm_factor: float = 0.5
    hard_cut_hist_thr: float = 0.36
    edge_tile_thr: float = 0.11          # Localized 4x4 tile edge-density jump (text/UI)
    edge_persist_frames: int = 2         # Require persistence to ignore compression flicker
    audio_spike_db: float = 9.0          # dB rise above rolling audio floor/median
    audio_min_active_dbfs: float = -38.0
    cooldown_ms: int = 2000
    heartbeat_ms: int = 30_000


@dataclass
class GateDecision:
    fire: bool
    pts_ms: int
    reasons: list[str] = field(default_factory=list)
    residual: float = 0.0
    threshold: float = 0.0
    pan_dx: float = 0.0
    pan_dy: float = 0.0
    hist_dist: float = 0.0
    edge_delta: float = 0.0
    audio_rms_db: Optional[float] = None
    caption_delta: str = ""

    def to_dict(self) -> dict:
        return {
            "fire": self.fire,
            "pts_ms": self.pts_ms,
            "reasons": self.reasons,
            "residual": round(self.residual, 2),
            "threshold": round(self.threshold, 2),
            "pan_dx": round(self.pan_dx, 1),
            "pan_dy": round(self.pan_dy, 1),
            "hist_dist": round(self.hist_dist, 3),
            "edge_delta": round(self.edge_delta, 3),
            "audio_rms_db": round(self.audio_rms_db, 1) if self.audio_rms_db is not None else None,
            "caption_delta": self.caption_delta,
        }


def _phase_corr_shift(prev_g: np.ndarray, curr_g: np.ndarray) -> tuple[int, int]:
    """Estimate global integer translation (dx, dy) via normalized FFT cross-power spectrum.

    Sign convention: if curr is shifted by (+dx, +dy) relative to prev, returns (+dx, +dy).
    """
    h, w = prev_g.shape
    if h < 16 or w < 16:
        return (0, 0)
    p = prev_g - float(np.mean(prev_g))
    c = curr_g - float(np.mean(curr_g))
    if float(np.std(p)) < 2.0 or float(np.std(c)) < 2.0:
        return (0, 0)
    # Apply separable Hann window to eliminate wrap-around edge artifacts.
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    win = wy[:, None] * wx[None, :]
    fp = np.fft.rfft2(p * win)
    fc = np.fft.rfft2(c * win)
    cps = fc * np.conj(fp)
    denom = np.abs(cps)
    cps = np.where(denom > 1e-8, cps / np.maximum(denom, 1e-8), 0.0)
    corr = np.fft.irfft2(cps, s=(h, w))
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = iy if iy <= h // 2 else iy - h
    dx = ix if ix <= w // 2 else ix - w
    # Clamp unreasonable wrap jumps.
    max_shift_y, max_shift_x = h // 3, w // 3
    if abs(dy) > max_shift_y or abs(dx) > max_shift_x:
        return (0, 0)
    return (int(dx), int(dy))


def _edge_tile_map(gray: np.ndarray, rows: int = 4, cols: int = 4) -> np.ndarray:
    """Compute localized gradient-magnitude density per tile (catches text/HUD popups)."""
    h, w = gray.shape
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1])) / 255.0
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :])) / 255.0
    em = np.hypot(gx, gy)
    out = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        y0, y1 = (r * h) // rows, ((r + 1) * h) // rows
        for c in range(cols):
            x0, x1 = (c * w) // cols, ((c + 1) * w) // cols
            if y1 > y0 and x1 > x0:
                out[r, c] = float(np.mean(em[y0:y1, x0:x1]))
    return out


def _hist_bhattacharyya(h1: np.ndarray, h2: np.ndarray) -> float:
    bc = float(np.sum(np.sqrt(np.maximum(h1 * h2, 0.0))))
    return float(np.sqrt(max(0.0, 1.0 - min(1.0, max(0.0, bc)))))


class SmartChangeGate:
    """Stateful adaptive salience gate with Schmitt hysteresis & independent audio/caption triggers."""

    def __init__(self, config: Optional[GateConfig] = None) -> None:
        self.cfg = config or GateConfig()
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_hist: Optional[np.ndarray] = None
        self._prev_edge_map: Optional[np.ndarray] = None
        self._residuals: Deque[float] = deque(maxlen=self.cfg.rolling_window)
        self._audio_rms_hist: Deque[float] = deque(maxlen=40)
        self._armed = True
        self._above_count = 0
        self._below_count = 0
        self._edge_streak = 0
        self._last_fire_ms: Optional[int] = None
        self.frames_seen = 0
        self.triggers_fired = 0
        self.pan_frames_suppressed = 0

    def _current_threshold(self) -> float:
        if len(self._residuals) < 5:
            return self.cfg.residual_floor
        arr = np.asarray(list(self._residuals), dtype=np.float32)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        return max(self.cfg.residual_floor, med + self.cfg.mad_k * 1.4826 * mad)

    def _compute_compensated_residual(
        self, prev_g: np.ndarray, curr_g: np.ndarray, dx: int, dy: int
    ) -> float:
        """Compare overlapping region ONLY after shifting curr back by (-dx, -dy)."""
        h, w = prev_g.shape
        if dx == 0 and dy == 0:
            return float(np.mean(np.abs(curr_g - prev_g)))
        # Overlap where prev[py0:py1, px0:px1] aligns with curr[cy0:cy1, cx0:cx1].
        px0 = max(0, -dx)
        px1 = min(w, w - dx)
        py0 = max(0, -dy)
        py1 = min(h, h - dy)
        cx0 = px0 + dx
        cx1 = px1 + dx
        cy0 = py0 + dy
        cy1 = py1 + dy
        if px1 - px0 < 8 or py1 - py0 < 8:
            return float(np.mean(np.abs(curr_g - prev_g)))
        return float(np.mean(np.abs(curr_g[cy0:cy1, cx0:cx1] - prev_g[py0:py1, px0:px1])))

    def evaluate_audio(self, pts_ms: int, rms_dbfs: float) -> Optional[GateDecision]:
        """Independent audio salience trigger — NEVER gated behind visual motion!"""
        med = float(np.median(list(self._audio_rms_hist))) if len(self._audio_rms_hist) >= 5 else -45.0
        self._audio_rms_hist.append(float(rms_dbfs))
        jump = rms_dbfs - med
        if rms_dbfs >= self.cfg.audio_min_active_dbfs and jump >= self.cfg.audio_spike_db:
            if self._last_fire_ms is None or (pts_ms - self._last_fire_ms) >= self.cfg.cooldown_ms:
                self._last_fire_ms = pts_ms
                self.triggers_fired += 1
                return GateDecision(
                    fire=True,
                    pts_ms=pts_ms,
                    reasons=["audio_spike"],
                    audio_rms_db=rms_dbfs,
                )
        return None

    def evaluate(
        self,
        pts_ms: int,
        rgb_frame: np.ndarray,
        audio_rms_db: Optional[float] = None,
        caption_delta: str = "",
    ) -> GateDecision:
        """Evaluate one live frame (+ optional latest audio RMS & new caption text)."""
        self.frames_seen += 1
        rgb = rgb_frame.astype(np.float32)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        hist, _ = np.histogram(gray, bins=24, range=(0.0, 255.0))
        hist_f = hist.astype(np.float32)
        s = float(hist_f.sum())
        if s > 0:
            hist_f /= s
        edge_map = _edge_tile_map(gray)

        reasons: list[str] = []
        raw_res = 0.0
        thr = self._current_threshold()
        pan_dx = pan_dy = 0
        hist_d = 0.0
        edge_delta = 0.0

        # Audio spike tracked independently even during static video!
        if audio_rms_db is not None:
            med_a = float(np.median(list(self._audio_rms_hist))) if len(self._audio_rms_hist) >= 5 else -45.0
            self._audio_rms_hist.append(float(audio_rms_db))
            if audio_rms_db >= self.cfg.audio_min_active_dbfs and (audio_rms_db - med_a) >= self.cfg.audio_spike_db:
                reasons.append("audio_spike")

        if caption_delta.strip():
            reasons.append("caption_delta")

        if self._prev_gray is None or self._prev_hist is None or self._prev_edge_map is None:
            reasons.append("stream_start")
        else:
            hist_d = _hist_bhattacharyya(self._prev_hist, hist_f)
            pan_dx, pan_dy = _phase_corr_shift(self._prev_gray, gray)
            uncomp_diff = float(np.mean(np.abs(gray - self._prev_gray)))
            raw_res = self._compute_compensated_residual(self._prev_gray, gray, pan_dx, pan_dy)

            # Track camera pan suppression metric honestly.
            if (abs(pan_dx) >= 1 or abs(pan_dy) >= 1) and uncomp_diff >= self.cfg.residual_floor and raw_res < thr:
                self.pan_frames_suppressed += 1

            # 1. Hard scene cut bypasses Schmitt hysteresis.
            if hist_d >= self.cfg.hard_cut_hist_thr:
                reasons.append("scene_cut")

            # 2. Persistent localized edge change catches on-screen text / UI popups.
            #    Align edge map coarsely only if global pan is near-zero to avoid pan false positives.
            if abs(pan_dx) <= 1 and abs(pan_dy) <= 1:
                edge_delta = float(np.max(np.abs(edge_map - self._prev_edge_map)))
                if edge_delta >= self.cfg.edge_tile_thr:
                    self._edge_streak += 1
                    if self._edge_streak >= self.cfg.edge_persist_frames:
                        reasons.append("text_or_edge_change")
                        self._edge_streak = 0
                else:
                    self._edge_streak = 0
            else:
                self._edge_streak = 0

            # 3. Schmitt-trigger motion-compensated residual novelty.
            if raw_res >= thr:
                self._above_count += 1
                self._below_count = 0
                if self._armed and self._above_count >= self.cfg.trigger_streak:
                    reasons.append("visual_novelty")
                    self._armed = False
            elif raw_res < thr * self.cfg.rearm_factor:
                self._below_count += 1
                self._above_count = 0
                if self._below_count >= self.cfg.rearm_streak:
                    self._armed = True
            else:
                self._above_count = max(0, self._above_count - 1)
                self._below_count = 0

            # Append after threshold evaluation so spikes don't instantly mask themselves.
            self._residuals.append(raw_res)

        self._prev_gray = gray
        self._prev_hist = hist_f
        self._prev_edge_map = edge_map

        # Idle heartbeat keeps long quiet streams alive without blind 1s polling.
        in_cooldown = self._last_fire_ms is not None and (pts_ms - self._last_fire_ms) < self.cfg.cooldown_ms
        heartbeat_due = self._last_fire_ms is not None and (pts_ms - self._last_fire_ms) >= self.cfg.heartbeat_ms
        if not reasons and heartbeat_due:
            reasons.append("heartbeat")

        fire = False
        if reasons:
            # Stream start, hard scene cuts, and caption deltas bypass cooldown; others respect cooldown.
            urgent = any(r in ("stream_start", "scene_cut", "caption_delta") for r in reasons)
            if urgent or not in_cooldown:
                fire = True
                self._last_fire_ms = pts_ms
                self.triggers_fired += 1

        return GateDecision(
            fire=fire,
            pts_ms=pts_ms,
            reasons=reasons if fire else [],
            residual=raw_res,
            threshold=thr,
            pan_dx=float(pan_dx),
            pan_dy=float(pan_dy),
            hist_dist=hist_d,
            edge_delta=edge_delta,
            audio_rms_db=audio_rms_db,
            caption_delta=caption_delta.strip() if fire else "",
        )

    def stats(self, duration_ms: int = 0) -> dict:
        if self.frames_seen == 0 and self.triggers_fired == 0:
            return {
                "frames_seen": 0,
                "triggers_fired": 0,
                "pan_frames_suppressed": self.pan_frames_suppressed,
                "estimated_blind_1s_calls": 0,
                "calls_saved_ratio": 0.0,
            }
        blind_1s = max(1, int(round(duration_ms / 1000.0))) if duration_ms > 0 else max(1, self.frames_seen)
        saved = max(0.0, 1.0 - (self.triggers_fired / float(blind_1s))) if blind_1s > 0 else 0.0
        return {
            "frames_seen": self.frames_seen,
            "triggers_fired": self.triggers_fired,
            "pan_frames_suppressed": self.pan_frames_suppressed,
            "estimated_blind_1s_calls": blind_1s,
            "calls_saved_ratio": round(saved, 3),
        }
