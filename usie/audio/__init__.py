"""Streaming pure-numpy dual-branch audio DSP, prosody & probabilistic affect cues.

Design guardrails (zero PyTorch, zero fake emotion mind-reading):
  - Two spectral branches computed inside each FFT frame:
      * Full-band (0..Nyquist) for broadband SFX impacts, music, and ambience.
      * Vocal branch (80..3400 Hz) for YIN F0 pitch, voicing, and syllable rate.
  - Energy-gated YIN via O(N log N) FFT autocorrelation with CMNDF d' < 0.20,
    parabolic interpolation, HNR proxy, and octave-jump / rapid-jump rejection.
  - Never labels raw acoustics as definitive "angry"/"sad"/"happy". Exposes
    speaker-baseline-relative arousal & vocal_tension bands with confidence,
    sets valence=None (prosody alone cannot reliably infer valence), and emits
    explicit limitations (e.g., background_music_overlap, no_audio).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..core.config import Profile


def _mad(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    med = float(np.median(arr))
    return float(np.median(np.abs(arr - med)))


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _band_label(val: Optional[float], conf: float) -> str:
    if val is None or conf < 0.25:
        return "insufficient_evidence"
    if val < 0.36:
        return "low"
    if val < 0.67:
        return "medium"
    return "high"


@dataclass
class AudioFrame:
    t_ms: int
    rms_dbfs: float
    peak_dbfs: float
    vocal_rms_dbfs: float
    vocal_ratio: float
    low_ratio: float
    high_ratio: float
    zcr: float
    flatness: float
    centroid_hz: float
    bandwidth_hz: float
    rolloff85_hz: float
    flux: float
    f0_hz: Optional[float]
    f0_conf: float
    hnr_db: float
    syllable_env: float

    def to_compact(self) -> dict:
        return {
            "t_ms": self.t_ms,
            "rms_db": round(self.rms_dbfs, 1),
            "vocal_db": round(self.vocal_rms_dbfs, 1),
            "f0_hz": round(self.f0_hz, 1) if self.f0_hz is not None else None,
            "f0_conf": round(self.f0_conf, 2),
            "flat": round(self.flatness, 3),
            "cent_hz": round(self.centroid_hz, 0),
            "flux": round(self.flux, 3),
        }


@dataclass
class AudioResult:
    frames: list[AudioFrame]
    events: list[dict]
    affect: dict
    summary: dict
    has_audio: bool = True
    limitations: list[str] = field(default_factory=list)


def _yin_f0_fft(
    x: np.ndarray,
    sr: int,
    fmin: float = 60.0,
    fmax: float = 500.0,
    threshold: float = 0.20,
) -> tuple[Optional[float], float, float]:
    """Fast O(N log N) YIN pitch estimator using FFT-based difference function.

    Returns (f0_hz | None, confidence 0..1, hnr_proxy_db).
    """
    n = int(x.shape[0])
    if n < 128:
        return (None, 0.0, -20.0)
    xc = x.astype(np.float64) - float(np.mean(x))
    energy = float(np.dot(xc, xc))
    if energy <= 1e-10:
        return (None, 0.0, -20.0)

    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2 - 2, int(sr / fmin))
    if tau_max <= tau_min + 2:
        return (None, 0.0, -20.0)

    # Compute autocorrelation via zero-padded real FFT.
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(xc, n=nfft)
    ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: tau_max + 1]

    # Exact YIN squared difference on sliding window length W = n - tau_max - 1.
    wlen = n - tau_max - 1
    sq = xc * xc
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    e0 = cs[wlen]
    taus = np.arange(0, tau_max + 1)
    etau = cs[taus + wlen] - cs[taus]
    tmpl = np.zeros(nfft, dtype=np.float64)
    tmpl[:wlen] = xc[:wlen]
    ac_exact = np.fft.irfft(spec * np.conj(np.fft.rfft(tmpl, n=nfft)), n=nfft)[: tau_max + 1]
    diff = np.maximum(0.0, e0 + etau - 2.0 * ac_exact)

    # Cumulative mean normalized difference function (CMNDF).
    cmndf = np.ones_like(diff)
    running = np.cumsum(diff[1:])
    idx = np.arange(1, len(diff), dtype=np.float64)
    cmndf[1:] = np.where(running > 1e-12, diff[1:] * idx / running, 1.0)

    # Search first local minimum below threshold, else global minimum.
    seg = cmndf[tau_min : tau_max + 1]
    tau_best: Optional[int] = None
    for i in range(1, len(seg) - 1):
        if seg[i] < threshold and seg[i] <= seg[i - 1] and seg[i] <= seg[i + 1]:
            tau_best = tau_min + i
            break
    if tau_best is None:
        i_min = int(np.argmin(seg))
        tau_best = tau_min + i_min

    d_min = float(cmndf[tau_best])
    conf = _clamp01(1.0 - d_min)

    # Harmonic-to-noise proxy from normalized autocorrelation peak.
    r_norm = float(ac[tau_best] / max(ac[0], 1e-12))
    r_clamped = max(0.05, min(0.99, r_norm))
    hnr_db = float(10.0 * np.log10(r_clamped / (1.0 - r_clamped)))

    if conf < 0.65 or hnr_db < 3.5:
        return (None, round(conf, 3), round(hnr_db, 2))

    # Parabolic interpolation around tau_best.
    tau_ref = float(tau_best)
    if tau_min < tau_best < tau_max:
        y0, y1, y2 = float(cmndf[tau_best - 1]), float(cmndf[tau_best]), float(cmndf[tau_best + 1])
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            delta = (y0 - y2) / denom
            if -1.0 <= delta <= 1.0:
                tau_ref = tau_best + delta

    f0 = sr / max(tau_ref, 1.0)
    if f0 < fmin or f0 > fmax:
        return (None, round(conf, 3), round(hnr_db, 2))
    return (float(f0), round(conf, 3), round(hnr_db, 2))


def empty_audio_result() -> AudioResult:
    """Honest result for video-only / audio-less sources (never fabricates cues)."""
    return AudioResult(
        frames=[],
        events=[],
        affect={
            "arousal": {"value": None, "band": "no_audio", "confidence": 0.0},
            "vocal_tension": {"value": None, "band": "no_audio", "confidence": 0.0},
            "valence": {
                "value": None,
                "band": "not_inferred",
                "confidence": 0.0,
                "reason": "prosody_only_cannot_reliably_infer_valence",
            },
            "observations": [],
            "limitations": ["no_audio"],
        },
        summary={
            "has_audio": False,
            "frame_count": 0,
            "status": "no_audio",
        },
        has_audio=False,
        limitations=["no_audio"],
    )


class StreamingAudioAnalyzer:
    """Bounded-RAM streaming audio DSP analyzer driven by mono float32 PCM chunks."""

    def __init__(self, profile: Profile, start_ms: int = 0) -> None:
        self.profile = profile
        self.sr = int(profile.audio_sr)
        self.win_len = max(128, int(round(self.sr * profile.audio_win_ms / 1000.0)))   # 400 @ 16k
        self.hop_len = max(64, int(round(self.sr * profile.audio_hop_ms / 1000.0)))    # 160 @ 16k
        self.yin_len = max(self.win_len, int(round(self.sr * profile.yin_win_ms / 1000.0)))  # 640 @ 16k
        self.nfft = 1 << int(np.ceil(np.log2(self.win_len)))  # 512
        self._hann = np.hanning(self.win_len).astype(np.float32)
        self._freqs = np.fft.rfftfreq(self.nfft, d=1.0 / self.sr).astype(np.float32)
        self._vocal_mask = (self._freqs >= 80.0) & (self._freqs <= 3400.0)
        self._syll_mask = (self._freqs >= 300.0) & (self._freqs <= 3400.0)
        self._low_mask = self._freqs < 250.0
        self._high_mask = self._freqs >= 3000.0

        self._yin_nfft = 1 << int(np.ceil(np.log2(self.yin_len)))
        self._yin_freqs = np.fft.rfftfreq(self._yin_nfft, d=1.0 / self.sr)
        self._yin_bp = ((self._yin_freqs >= 80.0) & (self._yin_freqs <= 3400.0)).astype(np.float64)

        # Bounded ring of compact 100-4000 Hz 1024-pt Hann power snapshots (every 50ms) for
        # sharp 15.6 Hz-resolution persistent spectral floor BGM-under-speech detection.
        self._bgm_nfft = 1024
        self._bgm_freqs = np.fft.rfftfreq(self._bgm_nfft, d=1.0 / self.sr).astype(np.float32)
        self._bgm_bins = np.where((self._bgm_freqs >= 100.0) & (self._bgm_freqs <= 4000.0))[0]
        self._bgm_hann = np.hanning(self._bgm_nfft).astype(np.float32)
        self._bgm_tail = np.zeros(self._bgm_nfft, dtype=np.float32)
        self._bgm_ring: list[np.ndarray] = []
        self._bgm_frame_indices: list[int] = []
        self._buf = np.empty(0, dtype=np.float32)
        self._total_samples = 0
        self._consumed_samples = 0
        self._frame_idx = 0
        self._start_ms = int(start_ms)
        self._prev_mag: Optional[np.ndarray] = None
        self.frames: list[AudioFrame] = []

    def push(self, chunk_start_ms: int, pcm: np.ndarray) -> None:
        """Consume one float32 mono PCM chunk and discard samples beyond the rolling tail."""
        if pcm.size == 0:
            return
        if self._total_samples == 0:
            self._start_ms = int(chunk_start_ms)
        arr = np.asarray(pcm, dtype=np.float32)
        if self._buf.size == 0:
            self._buf = arr.copy()
        else:
            self._buf = np.concatenate([self._buf, arr])
        self._total_samples += int(arr.size)

        need = max(self.win_len, self.yin_len)
        while self._buf.size >= need:
            win = self._buf[: self.win_len]
            yin_win = self._buf[: self.yin_len]
            # Slide 1024-sample rolling buffer for 50ms 1024-pt Hann BGM snapshots.
            hop = self._buf[: self.hop_len]
            self._bgm_tail = np.roll(self._bgm_tail, -hop.size)
            self._bgm_tail[-hop.size :] = hop
            t_ms = self._start_ms + int(round(self._consumed_samples * 1000.0 / self.sr))
            self._process_frame(t_ms, win, yin_win)
            self._buf = self._buf[self.hop_len :]
            self._consumed_samples += self.hop_len
            self._frame_idx += 1

    def _bandpass_vocal(self, x: np.ndarray) -> np.ndarray:
        spec = np.fft.rfft(x.astype(np.float64), n=self._yin_nfft)
        spec *= self._yin_bp
        return np.fft.irfft(spec, n=self._yin_nfft)[: x.shape[0]]

    def _process_frame(self, t_ms: int, win: np.ndarray, yin_win: np.ndarray) -> None:
        rms = float(np.sqrt(np.mean(win * win)) + 1e-12)
        rms_dbfs = float(20.0 * np.log10(rms))
        peak = float(np.max(np.abs(win)) + 1e-12)
        peak_dbfs = float(20.0 * np.log10(peak))

        # Zero-crossing rate.
        signs = np.signbit(win)
        zcr = float(np.mean(signs[1:] != signs[:-1]))

        # Short-time power spectrum (Hann-windowed).
        w_sig = win * self._hann
        spec = np.fft.rfft(w_sig, n=self.nfft)
        mag = np.abs(spec).astype(np.float32)
        power = (mag * mag) + 1e-20
        total_p = float(np.sum(power))

        # Guarded spectral flatness, centroid, bandwidth, 85% rolloff.
        flatness = float(np.exp(np.mean(np.log(power))) / (np.mean(power) + 1e-20))
        flatness = _clamp01(flatness)
        centroid = float(np.sum(self._freqs * power) / total_p)
        bandwidth = float(np.sqrt(max(0.0, float(np.sum(((self._freqs - centroid) ** 2) * power) / total_p))))
        csum = np.cumsum(power)
        idx85 = int(np.searchsorted(csum, 0.85 * total_p))
        rolloff85 = float(self._freqs[min(idx85, self._freqs.size - 1)])

        # Normalized positive spectral flux.
        mag_norm = mag / (float(np.linalg.norm(mag)) + 1e-9)
        if self._prev_mag is None:
            flux = 0.0
        else:
            delta = mag_norm - self._prev_mag
            flux = float(np.sqrt(np.sum(np.maximum(0.0, delta) ** 2)))
        self._prev_mag = mag_norm

        # Dual-branch energy ratios.
        vocal_p = float(np.sum(power[self._vocal_mask]))
        syll_p = float(np.sum(power[self._syll_mask]))
        low_p = float(np.sum(power[self._low_mask]))
        high_p = float(np.sum(power[self._high_mask]))
        vocal_ratio = vocal_p / total_p
        low_ratio = low_p / total_p
        high_ratio = high_p / total_p
        # Parseval-scaled vocal RMS estimate.
        vocal_rms = rms * float(np.sqrt(max(vocal_ratio, 1e-12)))
        vocal_rms_dbfs = float(20.0 * np.log10(vocal_rms + 1e-12))
        syllable_env = float(np.sqrt(max(syll_p / total_p, 1e-12)) * rms)

        # Store compact 100-4000 Hz 1024-pt Hann power snapshot every 5 hops (50ms).
        if self._frame_idx % 5 == 0 and self._bgm_bins.size > 0 and self._consumed_samples >= self._bgm_nfft:
            bspec = np.fft.rfft(self._bgm_tail * self._bgm_hann, n=self._bgm_nfft)
            bpow = (np.abs(bspec).astype(np.float32) ** 2) + 1e-20
            self._bgm_ring.append(bpow[self._bgm_bins])
            self._bgm_frame_indices.append(self._frame_idx)

        # Energy-gated YIN F0 estimation on every 2nd hop (50 Hz pitch contour).
        f0_hz: Optional[float] = None
        f0_conf = 0.0
        hnr_db = -20.0
        if self._frame_idx % 2 == 0 and vocal_rms_dbfs > -42.0:
            bp = self._bandpass_vocal(yin_win)
            f0_hz, f0_conf, hnr_db = _yin_f0_fft(bp, self.sr)

        self.frames.append(
            AudioFrame(
                t_ms=t_ms,
                rms_dbfs=rms_dbfs,
                peak_dbfs=peak_dbfs,
                vocal_rms_dbfs=vocal_rms_dbfs,
                vocal_ratio=vocal_ratio,
                low_ratio=low_ratio,
                high_ratio=high_ratio,
                zcr=zcr,
                flatness=flatness,
                centroid_hz=centroid,
                bandwidth_hz=bandwidth,
                rolloff85_hz=rolloff85,
                flux=flux,
                f0_hz=f0_hz,
                f0_conf=f0_conf,
                hnr_db=hnr_db,
                syllable_env=syllable_env,
            )
        )

    def _clean_f0_contour(self, frames: list[AudioFrame]) -> tuple[list[Optional[float]], int]:
        """Reject octave flips and impossible >22% jumps within 30ms."""
        raw = [f.f0_hz for f in frames]
        cleaned = list(raw)
        rejected = 0
        last_valid: Optional[float] = None
        last_t = -10_000
        for i, f in enumerate(frames):
            hz = raw[i]
            if hz is None:
                continue
            if last_valid is not None and (f.t_ms - last_t) <= 35:
                rel = abs(hz - last_valid) / max(last_valid, 1.0)
                if rel > 0.22:
                    cleaned[i] = None
                    rejected += 1
                    continue
            last_valid = hz
            last_t = f.t_ms
        return cleaned, rejected

    def _estimate_syllable_rate(
        self, frames: list[AudioFrame], speech_mask: np.ndarray
    ) -> tuple[Optional[float], list[str]]:
        """Envelope-peak speaking rate proxy (300-3400 Hz, Hindi/English friendly)."""
        if int(np.sum(speech_mask)) < 40:  # < 400ms speech
            return (None, ["short_speech_sample_for_rate"])
        env = np.asarray([f.syllable_env for f in frames], dtype=np.float32)
        env_db = 20.0 * np.log10(env + 1e-12)
        # 30ms moving average smoothing (3 hops at 10ms).
        kernel = np.ones(3, dtype=np.float32) / 3.0
        sm = np.convolve(env_db, kernel, mode="same")
        peaks = 0
        last_peak = -999
        min_spacing = max(1, int(round(120.0 / self.profile.audio_hop_ms)))  # 120ms
        active_indices = np.where(speech_mask)[0]
        win_side = 5  # ±50ms local trough check
        for idx in active_indices:
            if idx < 1 or idx >= len(sm) - 1:
                continue
            if not (sm[idx] >= sm[idx - 1] and sm[idx] >= sm[idx + 1]):
                continue
            if idx - last_peak < min_spacing:
                continue
            lo = max(0, idx - win_side)
            hi = min(len(sm), idx + win_side + 1)
            local_floor = float(np.min(sm[lo:hi]))
            if sm[idx] - local_floor >= 5.5 and sm[idx] > -48.0:
                peaks += 1
                last_peak = idx
        speech_s = max(0.001, float(np.sum(speech_mask)) * self.profile.audio_hop_ms / 1000.0)
        rate = peaks / speech_s
        notes: list[str] = []
        if rate < 2.0 or rate > 8.0:
            notes.append("speaking_rate_outside_typical_2_to_8_syl_per_s")
        return (round(rate, 2), notes)

    def _compute_affect_for_slice(
        self,
        frames: list[AudioFrame],
        f0s: list[Optional[float]],
        speech_mask: np.ndarray,
        music_mask: np.ndarray,
        baseline_rms: float,
        baseline_f0: Optional[float],
        baseline_f0_mad: float,
        has_global_silence: bool,
    ) -> dict:
        limitations: list[str] = []
        observations: list[str] = []
        if not frames:
            return {
                "arousal": {"value": None, "band": "insufficient_evidence", "confidence": 0.0},
                "vocal_tension": {"value": None, "band": "insufficient_evidence", "confidence": 0.0},
                "valence": {
                    "value": None,
                    "band": "not_inferred",
                    "confidence": 0.0,
                    "reason": "prosody_only_cannot_reliably_infer_valence",
                },
                "observations": [],
                "limitations": ["no_frames_in_window"],
            }

        rms = np.asarray([f.rms_dbfs for f in frames], dtype=np.float32)
        flux = np.asarray([f.flux for f in frames], dtype=np.float32)
        hnrs = np.asarray([f.hnr_db for f in frames], dtype=np.float32)
        hi_r = np.asarray([f.high_ratio for f in frames], dtype=np.float32)
        active = rms > -48.0
        if int(np.sum(active)) < 5 or has_global_silence:
            return {
                "arousal": {"value": 0.0, "band": "low", "confidence": 0.7 if int(np.sum(active)) == 0 else 0.35},
                "vocal_tension": {"value": 0.0, "band": "low", "confidence": 0.4},
                "valence": {
                    "value": None,
                    "band": "not_inferred",
                    "confidence": 0.0,
                    "reason": "prosody_only_cannot_reliably_infer_valence",
                },
                "observations": ["mostly_silent"],
                "limitations": ["silence_dominant"],
            }

        music_overlap_ratio = float(np.mean(music_mask[active])) if np.any(active) else 0.0
        speech_ratio = float(np.mean(speech_mask))
        if music_overlap_ratio >= 0.45:
            limitations.append("background_music_overlap")
        if speech_ratio < 0.15:
            limitations.append("low_speech_fraction")

        # Relative loudness delta against overall baseline.
        rms_med = float(np.median(rms[active]))
        rms_delta = rms_med - baseline_rms
        rms_term = _clamp01((rms_delta + 6.0) / 14.0)

        # F0 statistics on clean voiced frames.
        voiced = np.asarray([h for h in f0s if h is not None], dtype=np.float32)
        f0_term = 0.5
        f0_spread_term = 0.35
        tension_f0 = 0.4
        if voiced.size >= 4 and baseline_f0 is not None and baseline_f0 > 0:
            f0_med = float(np.median(voiced))
            f0_p90 = float(np.percentile(voiced, 90))
            f0_iqr = float(np.percentile(voiced, 75) - np.percentile(voiced, 25))
            rel_shift = (f0_med - baseline_f0) / baseline_f0
            rel_p90 = (f0_p90 - baseline_f0) / baseline_f0
            f0_term = _clamp01(0.45 + rel_shift * 1.6)
            f0_spread_term = _clamp01(f0_iqr / max(baseline_f0 * 0.45, 25.0))
            tension_f0 = _clamp01(0.35 + rel_p90 * 1.1)
            if rel_shift >= 0.15:
                observations.append("higher_pitch_relative_to_baseline")
            elif rel_shift <= -0.12:
                observations.append("lower_pitch_relative_to_baseline")
            if f0_iqr >= max(35.0, baseline_f0_mad * 2.2):
                observations.append("wide_pitch_variation")
        else:
            limitations.append("limited_voiced_pitch_samples")

        flux_term = _clamp01(float(np.percentile(flux[active], 85)) / 0.45)
        rate, rate_notes = self._estimate_syllable_rate(frames, speech_mask)
        limitations.extend(rate_notes)
        rate_term = 0.5 if rate is None else _clamp01((rate - 2.2) / 4.2)

        if rms_delta >= 3.5:
            observations.append("increased_vocal_or_audio_intensity")
        elif rms_delta <= -4.0:
            observations.append("softer_intensity_than_baseline")
        if rate is not None and rate >= 5.2:
            observations.append("faster_speech_delivery")
        elif rate is not None and rate <= 2.8:
            observations.append("slower_measured_delivery")
        if float(np.mean(hi_r[active])) >= 0.22:
            observations.append("elevated_high_frequency_energy")

        # Loudness slope (rising -> building energy/tension).
        mid = len(rms) // 2
        slope_db = float(np.median(rms[mid:]) - np.median(rms[:mid])) if mid >= 3 else 0.0
        slope_term = _clamp01((slope_db + 2.0) / 10.0)
        if slope_db >= 4.0:
            observations.append("rising_loudness_contour")

        # Lower confidence whenever BGM overlaps or voiced speech is scarce.
        hnr_voiced = hnrs[active]
        low_hnr_term = _clamp01((10.0 - float(np.median(hnr_voiced))) / 14.0) if hnr_voiced.size else 0.4
        arousal = _clamp01(0.32 * rms_term + 0.25 * f0_term + 0.18 * f0_spread_term + 0.15 * flux_term + 0.10 * rate_term)
        tension = _clamp01(0.30 * tension_f0 + 0.25 * low_hnr_term + 0.25 * slope_term + 0.20 * float(np.mean(hi_r[active])))

        conf = 0.72
        if voiced.size < 4:
            conf -= 0.22
        if music_overlap_ratio >= 0.45:
            conf -= 0.25
        if speech_ratio < 0.15:
            conf -= 0.15
        conf = round(max(0.15, min(0.88, conf)), 2)

        # Dedupe observations/limitations preserving order.
        obs_u = list(dict.fromkeys(observations))
        lim_u = list(dict.fromkeys(limitations))
        return {
            "arousal": {"value": round(arousal, 2), "band": _band_label(arousal, conf), "confidence": conf},
            "vocal_tension": {"value": round(tension, 2), "band": _band_label(tension, conf), "confidence": conf},
            "valence": {
                "value": None,
                "band": "not_inferred",
                "confidence": 0.0,
                "reason": "prosody_only_cannot_reliably_infer_valence",
            },
            "speaking_rate_syl_per_s": rate,
            "observations": obs_u,
            "limitations": lim_u,
        }

    def _detect_persistent_bgm(self, n_frames: int, active_mask: np.ndarray) -> np.ndarray:
        """Detect soft background music underneath dominant speech via persistent spectral floor.

        Based on rolling 3-second Q20 background power floor B_k = Q_{0.20}(P_{:,k}),
        local-median tonal prominence D_k = 10*log10(B_k / median_{k+-6}(B_j)) > 6 dB
        in 100-4000 Hz, requiring >= 4 distinct peaks persisting (±1 bin) across >= 55%
        of frames in the window (rejecting single-tone stationary hum).
        """
        mask = np.zeros(n_frames, dtype=bool)
        snaps = self._bgm_ring
        fidx = self._bgm_frame_indices
        if len(snaps) < 20:  # < 1 second
            return mask
        win_snaps = 60  # 60 * 50ms = 3.0s
        stride = 10     # evaluate every 0.5s
        eps = 1e-18
        k_half = 6
        for s0 in range(0, len(snaps), stride):
            s1 = min(len(snaps), s0 + win_snaps)
            if s1 - s0 < 20:
                break
            fi0, fi1 = fidx[s0], min(n_frames, fidx[s1 - 1] + 5)
            if not np.any(active_mask[fi0:fi1]):
                continue
            mat = np.stack(snaps[s0:s1], axis=0)  # (T, K)
            # Q20 floor suppresses transient speech syllables and exposes steady BGM bed.
            bg = np.quantile(mat, 0.20, axis=0)
            if float(np.max(bg)) < 1e-10:
                continue
            # Local median across k ± 6 bins.
            n_bins = bg.shape[0]
            med = np.empty_like(bg)
            for j in range(n_bins):
                lo = max(0, j - k_half)
                hi = min(n_bins, j + k_half + 1)
                med[j] = float(np.median(bg[lo:hi]))
            prom_db = 10.0 * np.log10((bg + eps) / (med + eps))
            # Local maxima > 6 dB, enforcing non-adjacent spacing (>= 2 bins) to avoid peak splitting.
            cand_peaks = []
            for j in range(1, n_bins - 1):
                if prom_db[j] > 6.0 and prom_db[j] >= prom_db[j - 1] and prom_db[j] >= prom_db[j + 1]:
                    if not cand_peaks or j - cand_peaks[-1] >= 2:
                        cand_peaks.append(j)
            if len(cand_peaks) < 4:
                continue
            # Require >= 4 peaks to persist within ±1 bin above local frame median across >= 55% of snapshots.
            frame_med = np.median(mat, axis=1, keepdims=True) + eps
            ratio_db = 10.0 * np.log10((mat + eps) / frame_med)
            persistent_count = 0
            for pk in cand_peaks:
                lo = max(0, pk - 1)
                hi = min(n_bins, pk + 2)
                peak_track = np.max(ratio_db[:, lo:hi], axis=1)
                if float(np.mean(peak_track > 3.5)) >= 0.55:
                    persistent_count += 1
            if persistent_count >= 4:
                # Reject trivial single-tone buzz (require non-zero frequency spread across peaks).
                freqs_pk = self._bgm_freqs[self._bgm_bins[cand_peaks]]
                if float(np.max(freqs_pk) - np.min(freqs_pk)) >= 80.0:
                    mask[fi0:fi1] = True
        return mask

    def finalize(self) -> AudioResult:
        frames = self.frames
        if not frames:
            return empty_audio_result()

        rms = np.asarray([f.rms_dbfs for f in frames], dtype=np.float32)
        v_rms = np.asarray([f.vocal_rms_dbfs for f in frames], dtype=np.float32)
        v_rat = np.asarray([f.vocal_ratio for f in frames], dtype=np.float32)
        flat = np.asarray([f.flatness for f in frames], dtype=np.float32)
        flux = np.asarray([f.flux for f in frames], dtype=np.float32)
        hi_r = np.asarray([f.high_ratio for f in frames], dtype=np.float32)

        # Check near-digital silence across the entire clip.
        if float(np.percentile(rms, 98)) < -55.0:
            res = empty_audio_result()
            res.frames = frames
            res.has_audio = True
            res.limitations = ["entire_track_silent"]
            res.affect["limitations"] = ["entire_track_silent"]
            res.summary = {
                "has_audio": True,
                "frame_count": len(frames),
                "status": "silent_track",
                "rms_median_dbfs": round(float(np.median(rms)), 1),
                "noise_floor_dbfs": round(float(np.percentile(rms, 10)), 1),
            }
            return res

        noise_floor = float(max(-65.0, min(-30.0, float(np.percentile(rms, 10)))))
        dyn_range = float(np.percentile(rms, 90) - np.percentile(rms, 10))
        # Only lift the adaptive silence gate above -46 dBFS when the track actually has
        # dynamic modulation (>= 8 dB); otherwise a steady quiet BGM pad gets swallowed as silence!
        if dyn_range >= 8.0:
            silence_thr = max(-46.0, min(-28.0, noise_floor + 8.0))
        else:
            silence_thr = -46.0
        is_silence = rms < silence_thr
        is_active = ~is_silence

        f0s, f0_rejected = self._clean_f0_contour(frames)
        voiced_arr = np.asarray([1 if h is not None else 0 for h in f0s], dtype=np.float32)

        # Rolling 250ms voiced fraction & flatness for speech vs music layer separation.
        win_n = max(5, int(round(250.0 / self.profile.audio_hop_ms)))
        k = np.ones(win_n, dtype=np.float32) / float(win_n)
        voiced_frac = np.convolve(voiced_arr, k, mode="same")
        flat_sm = np.convolve(flat, k, mode="same")
        v_rat_sm = np.convolve(v_rat, k, mode="same")
        rms_std_local = np.abs(rms - np.convolve(rms, k, mode="same"))
        mod_sm = np.convolve(rms_std_local, k, mode="same")

        # Speech-like: active + strong vocal band + (voicing or speech-like envelope modulation).
        speech_mask = is_active & (v_rat_sm >= 0.48) & ((voiced_frac >= 0.14) | (mod_sm >= 2.2)) & (flat_sm < 0.36)
        # Music-like (independent overlapping layers!):
        #   1. Non-speech steady tonal spans (>= 0.8s, flatness < 0.19, mod < 4.5 dB)
        #   2. Persistent spectral floor detector (catches soft BGM underneath dominant narration!)
        music_raw = is_active & (~speech_mask) & (flat_sm < 0.19) & (mod_sm < 4.5)
        music_mask = np.zeros_like(music_raw)
        run_s = None
        min_music_frames = max(10, int(round(800.0 / self.profile.audio_hop_ms)))
        for i, flag in enumerate(music_raw):
            if flag and run_s is None:
                run_s = i
            elif not flag and run_s is not None:
                if i - run_s >= min_music_frames:
                    music_mask[run_s:i] = True
                run_s = None
        if run_s is not None and len(music_raw) - run_s >= min_music_frames:
            music_mask[run_s:] = True
        persistent_bgm = self._detect_persistent_bgm(len(frames), is_active)
        music_mask = music_mask | persistent_bgm

        # Baseline stats for speaker-relative affect estimation.
        active_rms = rms[is_active]
        baseline_rms = float(np.median(active_rms)) if active_rms.size else -30.0
        voiced_vals = np.asarray([h for h in f0s if h is not None], dtype=np.float32)
        baseline_f0 = float(np.median(voiced_vals)) if voiced_vals.size >= 4 else None
        baseline_f0_mad = _mad(voiced_vals) if voiced_vals.size >= 4 else 18.0

        # Detect events: silence gaps, speech/music segments, SFX impacts, vocal bursts.
        events: list[dict] = []
        hop_ms = int(round(self.profile.audio_hop_ms))

        def _emit_runs(mask: np.ndarray, etype: str, min_ms: int, subtype: str = "span", conf: float = 0.75) -> None:
            start_i: Optional[int] = None
            for i, flag in enumerate(mask):
                if flag and start_i is None:
                    start_i = i
                elif not flag and start_i is not None:
                    s_ms = frames[start_i].t_ms
                    e_ms = frames[i - 1].t_ms + hop_ms
                    if e_ms - s_ms >= min_ms:
                        seg_f = frames[start_i:i]
                        seg_f0 = f0s[start_i:i]
                        data: dict = {"duration_ms": e_ms - s_ms}
                        if etype == "speech_segment":
                            seg_aff = self._compute_affect_for_slice(
                                seg_f, seg_f0, speech_mask[start_i:i], music_mask[start_i:i],
                                baseline_rms, baseline_f0, baseline_f0_mad, False,
                            )
                            data["rms_mean_dbfs"] = round(float(np.mean(rms[start_i:i])), 1)
                            data["music_overlap"] = bool(np.mean(music_mask[start_i:i]) >= 0.4)
                            data["arousal"] = seg_aff["arousal"]
                            data["vocal_tension"] = seg_aff["vocal_tension"]
                            data["observations"] = seg_aff["observations"]
                        elif etype == "music_segment":
                            data["rms_mean_dbfs"] = round(float(np.mean(rms[start_i:i])), 1)
                            data["flatness_mean"] = round(float(np.mean(flat[start_i:i])), 3)
                        events.append({
                            "type": etype,
                            "subtype": subtype,
                            "start_ms": s_ms,
                            "end_ms": e_ms,
                            "confidence": conf,
                            "source": "measured",
                            "modality": "audio",
                            "data": data,
                        })
                    start_i = None
            if start_i is not None:
                s_ms = frames[start_i].t_ms
                e_ms = frames[-1].t_ms + hop_ms
                if e_ms - s_ms >= min_ms:
                    events.append({
                        "type": etype,
                        "subtype": subtype,
                        "start_ms": s_ms,
                        "end_ms": e_ms,
                        "confidence": conf,
                        "source": "measured",
                        "modality": "audio",
                        "data": {"duration_ms": e_ms - s_ms},
                    })

        _emit_runs(is_silence, "silence_gap", min_ms=400, subtype="silence", conf=0.88)
        _emit_runs(speech_mask, "speech_segment", min_ms=350, subtype="speech_like", conf=0.72)
        _emit_runs(music_mask, "music_segment", min_ms=1000, subtype="music_like", conf=0.62)

        # SFX impact detection (broadband sharp onset + RMS jump + refractory).
        flux_med = float(np.median(flux))
        flux_mad = max(_mad(flux), 0.03)
        flux_thr = max(0.24, flux_med + 2.8 * flux_mad)
        last_impact_ms = -10_000
        last_burst_ms = -10_000
        for i in range(2, len(frames)):
            f = frames[i]
            rms_jump = f.rms_dbfs - float(np.mean(rms[max(0, i - 4):i]))
            if (
                f.rms_dbfs > silence_thr + 6.0
                and f.flux >= flux_thr
                and rms_jump >= 5.5
                and (f.high_ratio >= 0.16 or f.flatness >= 0.14 or rms_jump >= 11.0)
                and f.t_ms - last_impact_ms >= 90
            ):
                # Measure approximate decay time (up to 350ms).
                conf = min(0.95, 0.45 + 0.18 * (f.flux / flux_thr) + 0.03 * max(0.0, rms_jump - 5.5))
                events.append({
                    "type": "sfx_impact",
                    "subtype": "broadband_transient" if f.high_ratio >= 0.16 else "onset_hit",
                    "start_ms": f.t_ms,
                    "end_ms": f.t_ms + 80,
                    "confidence": round(conf, 2),
                    "source": "measured",
                    "modality": "audio",
                    "data": {
                        "flux": round(f.flux, 3),
                        "rms_dbfs": round(f.rms_dbfs, 1),
                        "rms_jump_db": round(rms_jump, 1),
                        "centroid_hz": round(f.centroid_hz, 0),
                        "flatness": round(f.flatness, 3),
                    },
                })
                last_impact_ms = f.t_ms
            elif (
                speech_mask[i]
                and (f.vocal_rms_dbfs >= baseline_rms + 6.5)
                and (f.t_ms - last_burst_ms >= 350)
            ):
                events.append({
                    "type": "vocal_burst",
                    "subtype": "intensity_surge",
                    "start_ms": f.t_ms,
                    "end_ms": f.t_ms + 180,
                    "confidence": 0.68,
                    "source": "measured",
                    "modality": "audio",
                    "data": {
                        "vocal_dbfs": round(f.vocal_rms_dbfs, 1),
                        "above_baseline_db": round(f.vocal_rms_dbfs - baseline_rms, 1),
                        "f0_hz": round(f0s[i], 1) if f0s[i] is not None else None,
                        "music_overlap": bool(music_mask[i]),
                    },
                })
                last_burst_ms = f.t_ms

        events.sort(key=lambda e: (e["start_ms"], e["type"]))

        overall_affect = self._compute_affect_for_slice(
            frames, f0s, speech_mask, music_mask,
            baseline_rms, baseline_f0, baseline_f0_mad,
            has_global_silence=False,
        )
        overlap_ratio = float(np.mean(speech_mask & music_mask))
        limitations = list(overall_affect["limitations"])
        if overlap_ratio >= 0.15 and "background_music_overlap" not in limitations:
            limitations.append("background_music_overlap")
        speech_ratio_all = float(np.mean(speech_mask))
        music_ratio_all = float(np.mean(music_mask))
        if speech_ratio_all >= 0.5 and music_ratio_all == 0.0:
            limitations.append("soft_bgm_under_dominant_speech_may_be_underdetected")

        summary = {
            "has_audio": True,
            "status": "analyzed",
            "frame_count": len(frames),
            "sample_rate": self.sr,
            "noise_floor_dbfs": round(noise_floor, 1),
            "rms_median_dbfs": round(float(np.median(rms)), 1),
            "rms_p95_dbfs": round(float(np.percentile(rms, 95)), 1),
            "baseline_f0_hz": round(baseline_f0, 1) if baseline_f0 is not None else None,
            "f0_voiced_frames": int(voiced_vals.size),
            "f0_rejected_jumps": f0_rejected,
            "speech_ratio": round(float(np.mean(speech_mask)), 3),
            "music_ratio": round(float(np.mean(music_mask)), 3),
            "overlap_ratio": round(overlap_ratio, 3),
            "silence_ratio": round(float(np.mean(is_silence)), 3),
            "sfx_impacts": sum(1 for e in events if e["type"] == "sfx_impact"),
            "vocal_bursts": sum(1 for e in events if e["type"] == "vocal_burst"),
            "speaking_rate_syl_per_s": overall_affect.get("speaking_rate_syl_per_s"),
        }
        return AudioResult(
            frames=frames,
            events=events,
            affect=overall_affect,
            summary=summary,
            has_audio=True,
            limitations=limitations,
        )

    def affect_window(self, result: AudioResult, start_ms: int, end_ms: int) -> dict:
        """Compute window-specific prosody & probabilistic affect cues from cached frames."""
        if not result.has_audio or not result.frames:
            return result.affect
        sub = [f for f in result.frames if start_ms <= f.t_ms <= end_ms]
        if not sub:
            return {
                "arousal": {"value": None, "band": "insufficient_evidence", "confidence": 0.0},
                "vocal_tension": {"value": None, "band": "insufficient_evidence", "confidence": 0.0},
                "valence": {
                    "value": None,
                    "band": "not_inferred",
                    "confidence": 0.0,
                    "reason": "prosody_only_cannot_reliably_infer_valence",
                },
                "observations": [],
                "limitations": ["no_audio_frames_in_window"],
            }
        # Re-derive clean F0 and local masks using global baseline from summary.
        f0s, _ = self._clean_f0_contour(sub)
        rms = np.asarray([f.rms_dbfs for f in sub], dtype=np.float32)
        v_rat = np.asarray([f.vocal_ratio for f in sub], dtype=np.float32)
        flat = np.asarray([f.flatness for f in sub], dtype=np.float32)
        nf = float(result.summary.get("noise_floor_dbfs", -55.0))
        sil_thr = max(-46.0, nf + 8.0)
        active = rms > sil_thr
        voiced_arr = np.asarray([1 if h is not None else 0 for h in f0s], dtype=np.float32)
        speech_mask = active & (v_rat >= 0.45) & (flat < 0.36) & ((voiced_arr > 0) | (rms > sil_thr + 6.0))
        music_mask = active & (flat < 0.19)
        baseline_rms = float(result.summary.get("rms_median_dbfs", -25.0))
        baseline_f0 = result.summary.get("baseline_f0_hz")
        return self._compute_affect_for_slice(
            sub, f0s, speech_mask, music_mask,
            baseline_rms, float(baseline_f0) if baseline_f0 else None, 18.0,
            has_global_silence=bool(result.summary.get("status") == "silent_track"),
        )
