"""Asynchronous cross-modal audiovisual event fusion on a unified PTS timeline.

Uses psychoacoustic sync tolerances:
  - Impact / transient hit sync: [-80 ms, +80 ms] (audio leading visual 30-80ms = synchronous).
  - Intentional AV offset / mismatch: 80..350 ms between isolated salient peaks.
  - J-cut / audio-leads-cut: audio onset/speech starts 80..600 ms before a scene cut.
  - Smash cut: hard scene cut co-occurring (±120 ms) with an impact or sudden silence drop.
  - Dramatic pause: silence >= 600 ms bounded by speech or a sharp cut/impact.
  - Tension ramp: sustained rise in audio energy + visual motion/cuts over >= 2 s.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..audio import AudioResult
from ..core.config import Profile
from ..core.probe import MediaInfo
from ..visual import VisualResult

METHODOLOGY = {
    "visual_motion": "PTS-normalized mean/p98 abs gray diff + SAD block-matching vectors (zero disk frames)",
    "scene_cuts": "48-bin YRGB histogram Bhattacharyya distance + luma delta",
    "audio_dsp": "Dual-branch 16kHz FFT (full-band + 80-3400Hz vocal), O(N log N) YIN F0, guarded flatness/flux",
    "affect_policy": "Probabilistic speaker-relative arousal & tension cues only; valence is never guessed from prosody",
    "av_sync_windows_ms": {"hit_sync": 80, "mismatch_max": 350, "audio_lead_cut": [80, 600]},
}


@dataclass
class SyncResult:
    timeline_bins: list[dict]
    events: list[dict]
    pacing: dict
    methodology: dict


def _match_av_hits_dp(
    vis_hits: list[dict],
    aud_hits: list[dict],
    sync_tol_ms: int = 80,
    max_tol_ms: int = 350,
) -> list[tuple[int, int, int]]:
    """Optimal monotonic DP assignment maximizing (sync_pairs, total_pairs, -total_abs_offset).

    Fixes greedy nearest-neighbor failure (e.g., visual [0, 70] ms vs audio [-70, 30] ms:
    greedy produces 1 synced pair; DP finds both synced pairs!).
    Returns list of (vi, ai, delta_ms) where delta_ms = audio_ms - visual_ms.
    """
    nv, na = len(vis_hits), len(aud_hits)
    if nv == 0 or na == 0:
        return []
    # Score tuple: (synced_count, matched_count, -total_abs_offset_ms)
    neg_inf = (-1, -1, -10**12)
    dp = [[(0, 0, 0) for _ in range(na + 1)] for _ in range(nv + 1)]
    choice = [[0 for _ in range(na + 1)] for _ in range(nv + 1)]  # 1=skip_v, 2=skip_a, 3=pair

    for i in range(1, nv + 1):
        vt = int(vis_hits[i - 1]["start_ms"])
        vc = float(vis_hits[i - 1].get("confidence", 0.5))
        for j in range(1, na + 1):
            at = int(aud_hits[j - 1]["start_ms"])
            ac = float(aud_hits[j - 1].get("confidence", 0.5))
            best = dp[i - 1][j]
            ch = 1
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
                ch = 2
            delta = at - vt
            ad = abs(delta)
            if ad <= max_tol_ms and (ad <= sync_tol_ms or (vc >= 0.5 and ac >= 0.5)):
                prev = dp[i - 1][j - 1]
                cand = (prev[0] + (1 if ad <= sync_tol_ms else 0), prev[1] + 1, prev[2] - ad)
                if cand > best:
                    best = cand
                    ch = 3
            dp[i][j] = best
            choice[i][j] = ch

    pairs: list[tuple[int, int, int]] = []
    i, j = nv, na
    while i > 0 and j > 0:
        ch = choice[i][j]
        if ch == 3:
            delta = int(aud_hits[j - 1]["start_ms"]) - int(vis_hits[i - 1]["start_ms"])
            pairs.append((i - 1, j - 1, delta))
            i -= 1
            j -= 1
        elif ch == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def fuse_multimodal(
    info: MediaInfo,
    visual: VisualResult,
    audio: AudioResult,
    profile: Profile,
    bin_ms: Optional[int] = None,
) -> SyncResult:
    """Fuse visual and audio observations into one synchronized millisecond timeline."""
    eff_bin = int(bin_ms or profile.timeline_bin_ms)
    eff_bin = max(250, eff_bin)
    duration_ms = info.duration_ms
    if duration_ms == 0:
        v_end = visual.samples[-1].pts_ms + visual.samples[-1].dt_ms if visual.samples else 0
        a_end = audio.frames[-1].t_ms + int(profile.audio_hop_ms) if audio.frames else 0
        duration_ms = max(v_end, a_end, eff_bin)

    base_events: list[dict] = list(visual.events) + list(audio.events)
    cross_events: list[dict] = []

    if visual.samples and audio.has_audio and audio.frames:
        vis_hits = sorted(
            [e for e in visual.events if e["type"] in ("scene_cut", "motion_burst")],
            key=lambda e: int(e["start_ms"]),
        )
        aud_hits = sorted(
            [e for e in audio.events if e["type"] in ("sfx_impact", "vocal_burst")],
            key=lambda e: int(e["start_ms"]),
        )

        # 1. Optimal monotonic DP assignment for hit-sync & AV mismatch.
        for vi, ai, delta in _match_av_hits_dp(vis_hits, aud_hits, sync_tol_ms=80, max_tol_ms=350):
            ve = vis_hits[vi]
            ae = aud_hits[ai]
            best_abs = abs(delta)
            best_delta = delta
            # Psychoacoustic sync tolerance: ±80ms (audio lead 30-80ms counts synchronous).
            if best_abs <= 80:
                if ve["type"] == "scene_cut" and ve.get("subtype") == "hard":
                    cross_events.append({
                        "type": "smash_cut",
                        "subtype": "cut_with_" + ae["type"],
                        "start_ms": ve["start_ms"],
                        "end_ms": max(ve["end_ms"], ae["end_ms"]),
                        "confidence": round(min(ve["confidence"], ae["confidence"]) * 0.95, 2),
                        "source": "measured",
                        "modality": "cross_modal",
                        "data": {"audio_lead_ms": -best_delta, "visual": ve["type"], "audio": ae["type"]},
                    })
                else:
                    cross_events.append({
                        "type": "av_hit_sync",
                        "subtype": "synced_transient",
                        "start_ms": min(ve["start_ms"], ae["start_ms"]),
                        "end_ms": max(ve["end_ms"], ae["end_ms"]),
                        "confidence": round(min(0.95, (1.0 - best_abs / 120.0) * min(ve["confidence"], ae["confidence"]) + 0.25), 2),
                        "source": "measured",
                        "modality": "cross_modal",
                        "data": {
                            "visual_ms": ve["start_ms"],
                            "audio_ms": ae["start_ms"],
                            "offset_ms": best_delta,  # >0 audio lags, <0 audio leads
                            "visual_type": ve["type"],
                            "audio_type": ae["type"],
                        },
                    })
            else:
                cross_events.append({
                    "type": "av_mismatch",
                    "subtype": "audio_leads" if best_delta < 0 else "audio_lags",
                    "start_ms": min(ve["start_ms"], ae["start_ms"]),
                    "end_ms": max(ve["end_ms"], ae["end_ms"]),
                    "confidence": round(min(0.92, min(ve["confidence"], ae["confidence"])), 2),
                    "source": "measured",
                    "modality": "cross_modal",
                    "data": {
                        "visual_ms": ve["start_ms"],
                        "audio_ms": ae["start_ms"],
                        "lead_ms": -best_delta,  # positive => audio leads visual
                        "severity": "moderate" if best_abs < 200 else "strong",
                    },
                })

        # 2. Audio-leads-cut (J-cut: speech/SFX starts 80..600ms before hard scene cut).
        cuts = [e for e in visual.events if e["type"] == "scene_cut" and e.get("subtype") == "hard"]
        speech_starts = [e for e in audio.events if e["type"] in ("speech_segment", "sfx_impact")]
        for ce in cuts:
            for se in speech_starts:
                lead = ce["start_ms"] - se["start_ms"]
                if 80 <= lead <= 600:
                    cross_events.append({
                        "type": "audio_leads_cut",
                        "subtype": f"{se['type']}_before_cut",
                        "start_ms": se["start_ms"],
                        "end_ms": ce["start_ms"],
                        "confidence": 0.65,
                        "source": "measured",
                        "modality": "cross_modal",
                        "data": {"lead_ms": lead},
                    })
                    break

        # 3. Dramatic pause (silence >= 600ms bounded by speech before or impact/cut after).
        silences = [e for e in audio.events if e["type"] == "silence_gap" and (e["end_ms"] - e["start_ms"]) >= 600]
        speeches = [e for e in audio.events if e["type"] == "speech_segment"]
        for sil in silences:
            preceded_by_speech = any(0 <= (sil["start_ms"] - sp["end_ms"]) <= 400 for sp in speeches)
            followed_by_action = any(0 <= (ev["start_ms"] - sil["end_ms"]) <= 500 for ev in vis_hits + speeches + aud_hits)
            if preceded_by_speech and followed_by_action:
                cross_events.append({
                    "type": "dramatic_pause",
                    "subtype": "speech_silence_turn",
                    "start_ms": sil["start_ms"],
                    "end_ms": sil["end_ms"],
                    "confidence": 0.72,
                    "source": "measured",
                    "modality": "cross_modal",
                    "data": {"pause_ms": sil["end_ms"] - sil["start_ms"]},
                })

        # 4. Tone shift (color mood shift + audio spectral centroid/RMS change within 2s).
        mood_shifts = [e for e in visual.events if e["type"] == "color_mood_shift"]
        for ms_ev in mood_shifts:
            t0 = max(0, ms_ev["start_ms"] - 1000)
            t1 = ms_ev["start_ms"] + 1000
            before = [f.rms_dbfs for f in audio.frames if t0 <= f.t_ms < ms_ev["start_ms"]]
            after = [f.rms_dbfs for f in audio.frames if ms_ev["start_ms"] <= f.t_ms <= t1]
            if len(before) >= 5 and len(after) >= 5:
                d_rms = float(np.median(after) - np.median(before))
                if abs(d_rms) >= 4.0:
                    cross_events.append({
                        "type": "tone_shift",
                        "subtype": ms_ev["subtype"],
                        "start_ms": ms_ev["start_ms"],
                        "end_ms": ms_ev["end_ms"],
                        "confidence": 0.66,
                        "source": "measured",
                        "modality": "cross_modal",
                        "data": {"audio_rms_shift_db": round(d_rms, 1), "visual_shift": ms_ev["data"]},
                    })

    all_events = sorted(base_events + cross_events, key=lambda e: (e["start_ms"], e["modality"], e["type"]))

    # Build compact rounded timeline bins for fast LLM consumption.
    bins: list[dict] = []
    t = 0
    while t < duration_ms:
        t_end = min(duration_ms, t + eff_bin)
        v_sub = [s for s in visual.samples if t <= s.pts_ms < t_end]
        a_sub = [f for f in audio.frames if t <= f.t_ms < t_end] if audio.has_audio else []
        ev_sub = [
            f"{e['type']}:{e['subtype']}" if e.get("subtype") else e["type"]
            for e in all_events
            if e["start_ms"] < t_end and e["end_ms"] >= t
        ]
        # Keep unique event labels capped per bin to protect LLM token budget.
        ev_unique = list(dict.fromkeys(ev_sub))[:6]

        v_obj: Optional[dict] = None
        if v_sub:
            dirs = [s.dir_label for s in v_sub if s.dir_label != "stationary"]
            dom_dir = max(set(dirs), key=dirs.count) if dirs else "stationary"
            zones: list[str] = []
            for s in v_sub:
                for z in s.active_regions:
                    if z not in zones:
                        zones.append(z)
            v_obj = {
                "motion": round(float(np.mean([s.motion_rate for s in v_sub])), 3),
                "peak": round(float(np.max([s.motion_peak for s in v_sub])), 3),
                "luma": round(float(np.mean([s.luma for s in v_sub])), 2),
                "dir": dom_dir,
                "zones": zones[:3],
            }

        a_obj: Optional[dict] = None
        if a_sub:
            voiced = [f.f0_hz for f in a_sub if f.f0_hz is not None]
            a_obj = {
                "rms_db": round(float(np.mean([f.rms_dbfs for f in a_sub])), 1),
                "f0_hz": round(float(np.median(voiced)), 0) if voiced else None,
                "flux": round(float(np.max([f.flux for f in a_sub])), 2),
                "flat": round(float(np.mean([f.flatness for f in a_sub])), 2),
            }

        bins.append({
            "start_ms": t,
            "end_ms": t_end,
            "visual": v_obj,
            "audio": a_obj,
            "events": ev_unique,
        })
        t = t_end

    # Detect tension ramps across consecutive timeline bins (rising RMS + rising motion).
    if len(bins) >= 3:
        ramp_start: Optional[int] = None
        for i in range(1, len(bins)):
            prev_b, curr_b = bins[i - 1], bins[i]
            v_up = (
                prev_b["visual"] is not None
                and curr_b["visual"] is not None
                and curr_b["visual"]["motion"] >= prev_b["visual"]["motion"] + 0.004
            )
            a_up = (
                prev_b["audio"] is not None
                and curr_b["audio"] is not None
                and curr_b["audio"]["rms_db"] >= prev_b["audio"]["rms_db"] + 0.8
            )
            if v_up and a_up:
                if ramp_start is None:
                    ramp_start = prev_b["start_ms"]
            else:
                if ramp_start is not None and prev_b["end_ms"] - ramp_start >= 2000:
                    all_events.append({
                        "type": "tension_ramp",
                        "subtype": "rising_av_energy",
                        "start_ms": ramp_start,
                        "end_ms": prev_b["end_ms"],
                        "confidence": 0.65,
                        "source": "measured",
                        "modality": "cross_modal",
                        "data": {"duration_ms": prev_b["end_ms"] - ramp_start},
                    })
                ramp_start = None
        if ramp_start is not None and bins[-1]["end_ms"] - ramp_start >= 2000:
            all_events.append({
                "type": "tension_ramp",
                "subtype": "rising_av_energy",
                "start_ms": ramp_start,
                "end_ms": bins[-1]["end_ms"],
                "confidence": 0.65,
                "source": "measured",
                "modality": "cross_modal",
                "data": {"duration_ms": bins[-1]["end_ms"] - ramp_start},
            })
        all_events.sort(key=lambda e: (e["start_ms"], e["modality"], e["type"]))

    # Compute overall pacing summary.
    dur_s = max(0.001, duration_ms / 1000.0)
    event_counts: dict[str, int] = {}
    for e in all_events:
        event_counts[e["type"]] = event_counts.get(e["type"], 0) + 1

    pacing = {
        "duration_ms": duration_ms,
        "bin_ms": eff_bin,
        "event_count": len(all_events),
        "events_per_min": round(len(all_events) * 60.0 / dur_s, 1),
        "cuts_per_min": visual.summary.get("cuts_per_min", 0.0),
        "avg_motion": visual.summary.get("avg_motion", 0.0),
        "dominant_direction": visual.summary.get("dominant_direction", "stationary"),
        "dominant_mood": visual.summary.get("dominant_mood", "unknown"),
        "audio_status": audio.summary.get("status", "no_audio"),
        "speech_ratio": audio.summary.get("speech_ratio", 0.0),
        "music_ratio": audio.summary.get("music_ratio", 0.0),
        "silence_ratio": audio.summary.get("silence_ratio", 0.0),
        "arousal_band": audio.affect.get("arousal", {}).get("band", "no_audio"),
        "tension_band": audio.affect.get("vocal_tension", {}).get("band", "no_audio"),
        "event_counts": event_counts,
        "limitations": list(dict.fromkeys(audio.limitations)),
    }
    return SyncResult(timeline_bins=bins, events=all_events, pacing=pacing, methodology=METHODOLOGY)
