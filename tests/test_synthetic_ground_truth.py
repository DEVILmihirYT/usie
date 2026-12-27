"""Automated ground-truth test suite for USIE (A1 sync, A2 motion/dir, A3 zero-disk, A4 prosody, A5 edge cases)."""
from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from usie import USIEEngine, probe_media
from usie.audio import StreamingAudioAnalyzer
from usie.core.config import get_profile


def _make_raw_av_clip(out_path: Path, duration_s: float, fps: int, w: int, h: int, frame_fn, audio_fn=None, sr: int = 16000) -> Path:
    """Create a deterministic synthetic MP4 using ffmpeg stdin pipes (no stray JPG/PNG files)."""
    n_frames = int(round(duration_s * fps))
    raw_v = bytearray()
    for i in range(n_frames):
        t = i / float(fps)
        raw_v.extend(frame_fn(t, w, h).astype(np.uint8).tobytes())

    if audio_fn is not None:
        rgb_path = out_path.with_suffix(".tmp.rgb")
        wav_path = out_path.with_suffix(".tmp.wav")
        rgb_path.write_bytes(bytes(raw_v))
        t_arr = np.arange(int(round(duration_s * sr)), dtype=np.float64) / float(sr)
        samples = np.clip(audio_fn(t_arr), -1.0, 1.0)
        pcm16 = (samples * 32767.0).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        cmd = [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", str(rgb_path),
            "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "10",
            "-c:a", "aac", "-ar", "44100", "-b:a", "64k", "-shortest", str(out_path),
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=60)
            assert r.returncode == 0, r.stderr.decode("utf-8", "ignore")
        finally:
            wav_path.unlink(missing_ok=True)
            rgb_path.unlink(missing_ok=True)
    else:
        cmd = [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "10",
            str(out_path),
        ]
        r = subprocess.run(cmd, input=bytes(raw_v), capture_output=True, timeout=60)
        assert r.returncode == 0, r.stderr.decode("utf-8", "ignore")
    return out_path


def test_a1_av_sync_and_offset(tmp_path: Path) -> None:
    """Detect synced hit, intentional +220ms audio lag mismatch, and J-cut audio-leads-cut."""
    def frame_fn(t: float, w: int, h: int) -> np.ndarray:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Background switches scene at 6.0s from dark blue to warm red-orange.
        if t >= 6.0:
            img[:, :] = (200, 90, 40)
        else:
            img[:, :] = (20, 30, 55)
        # Flash #1 at 2.00s..2.12s (synced with beep at 2.02s).
        if 2.00 <= t < 2.12:
            img[10:h - 10, 10:w - 10] = (255, 255, 255)
        # Flash #2 at 4.00s..4.12s (intentional lag: beep at 4.24s).
        if 4.00 <= t < 4.12:
            img[10:h - 10, 10:w - 10] = (255, 255, 255)
        return img

    def audio_fn(t: np.ndarray) -> np.ndarray:
        y = np.zeros_like(t)
        rng = np.random.default_rng(7)
        for center in (2.02, 4.24, 5.72):
            env = np.exp(-np.maximum(0.0, t - center) * 35.0) * (t >= center) * (t < center + 0.14)
            # Broadband click + 1.2 kHz ping gives sharp spectral flux + high-band energy.
            y += env * (0.55 * np.sin(2 * math.pi * 1200 * t) + 0.35 * rng.standard_normal(t.shape))
        return y

    clip = _make_raw_av_clip(tmp_path / "sync.mp4", 7.5, 20, 160, 120, frame_fn, audio_fn)
    work = tmp_path / "work"
    work.mkdir()
    eng = USIEEngine(db_path=work / "mem.sqlite")
    try:
        opened = eng.open_media(str(clip), profile="detailed")
        assert opened["decode_stats"]["used_single_decode_dual_pipe"] is True
        assert opened["decode_stats"]["first_video_ms"] is not None
        assert opened["decode_stats"]["first_video_ms"] < 2500
        assert opened["cache_hit"] is False

        ev = eng.find_moments(opened["session_id"], limit=100)["events"]
        types = {e["type"] for e in ev}
        # Expect scene cut near 6.0s, impacts near 2.02/4.24/5.72s, sync/smash near 2.0s, mismatch near 4.0s.
        assert "sfx_impact" in types, ev
        assert "scene_cut" in types, ev
        assert any(e["type"] in ("av_hit_sync", "smash_cut") and 1800 <= e["start_ms"] <= 2200 for e in ev), ev
        assert any(e["type"] == "av_mismatch" and 3850 <= e["start_ms"] <= 4400 for e in ev), ev
        assert any(e["type"] == "audio_leads_cut" and 5500 <= e["start_ms"] <= 6100 for e in ev), ev

        # A3 zero-disk assertion inside work directory.
        forbidden = [p for p in work.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".wav")]
        assert forbidden == []

        # Cache hit on re-open.
        reopened = eng.open_media(str(clip), profile="detailed")
        assert reopened["cache_hit"] is True
    finally:
        eng.close()


def test_a2_direction_and_transient_motion(tmp_path: Path) -> None:
    """Block matching distinguishes left_to_right vs right_to_left textured motion."""
    rng = np.random.default_rng(42)
    tex = rng.integers(80, 255, size=(48, 48, 3), dtype=np.uint8)

    def frame_fn(t: float, w: int, h: int) -> np.ndarray:
        img = np.full((h, w, 3), 24, dtype=np.uint8)
        # Checker texture background helps show localized vs stationary contrast.
        if t < 1.0:
            x = 20
        elif t < 2.2:
            # Move left -> right steadily (positive dx).
            x = int(20 + (t - 1.0) * 65)
        elif t < 2.8:
            x = 98
        else:
            # Move right -> left steadily (negative dx).
            x = int(98 - (t - 2.8) * 65)
        x = max(4, min(w - 52, x))
        img[36:84, x : x + 48] = tex
        return img

    clip = _make_raw_av_clip(tmp_path / "motion.mp4", 4.0, 20, 160, 120, frame_fn)
    eng = USIEEngine(db_path=":memory:")
    try:
        opened = eng.open_media(str(clip), profile="detailed")
        sid = opened["session_id"]
        assert opened["media"]["has_audio"] is False
        assert opened["pacing"]["audio_status"] == "no_audio"

        w_lr = eng.inspect_window(sid, 1000, 2100, detail="detailed", max_samples=30)
        w_rl = eng.inspect_window(sid, 2800, 3900, detail="detailed", max_samples=30)
        lr_dirs = [s["dir"] for s in w_lr["visual_samples"]]
        rl_dirs = [s["dir"] for s in w_rl["visual_samples"]]
        assert "left_to_right" in lr_dirs, lr_dirs
        assert "right_to_left" in rl_dirs, rl_dirs
        # Confirm window cache hit works.
        w_lr2 = eng.inspect_window(sid, 1000, 2100, detail="detailed", max_samples=30)
        assert w_lr2["cache_hit"] is True
    finally:
        eng.close()


def test_a4_audio_prosody_and_no_fake_emotion() -> None:
    """Validate YIN pitch accuracy, calm vs excited cue separation, silence safety, and valence=None."""
    sr = 16000
    prof = get_profile("balanced")

    def synth_voice(f0_hz: float, amp: float, mod_hz: float, dur_s: float = 3.0) -> np.ndarray:
        t = np.arange(int(sr * dur_s), dtype=np.float64) / sr
        phase = 2 * math.pi * f0_hz * t
        # Glottal-like harmonic series.
        sig = (
            np.sin(phase)
            + 0.6 * np.sin(2 * phase)
            + 0.35 * np.sin(3 * phase)
            + 0.2 * np.sin(4 * phase)
        )
        env = 0.55 + 0.45 * np.sin(2 * math.pi * mod_hz * t)
        return (amp * env * sig / 2.15).astype(np.float32)

    # Calm low voice.
    calm_an = StreamingAudioAnalyzer(prof)
    calm_an.push(0, synth_voice(125.0, 0.14, 2.2))
    calm = calm_an.finalize()
    assert calm.summary["baseline_f0_hz"] is not None
    assert abs(calm.summary["baseline_f0_hz"] - 125.0) < 12.0
    assert calm.affect["valence"]["value"] is None
    assert calm.affect["valence"]["band"] == "not_inferred"

    # Excited high-pitch louder faster modulation.
    exc_an = StreamingAudioAnalyzer(prof)
    exc_an.push(0, synth_voice(265.0, 0.55, 5.5))
    exc = exc_an.finalize()
    assert exc.summary["baseline_f0_hz"] is not None
    assert abs(exc.summary["baseline_f0_hz"] - 265.0) < 15.0
    assert exc.affect["valence"]["value"] is None
    assert exc.summary["rms_median_dbfs"] > calm.summary["rms_median_dbfs"] + 8.0

    # Pure digital silence must never produce pitch or NaN.
    sil_an = StreamingAudioAnalyzer(prof)
    sil_an.push(0, np.zeros(sr * 2, dtype=np.float32))
    sil = sil_an.finalize()
    assert sil.summary["status"] == "silent_track"
    assert "entire_track_silent" in sil.limitations
    assert sil.affect["arousal"]["value"] is None


def test_a5_audio_only_vfr_and_memory_provenance(tmp_path: Path) -> None:
    """Handle audio-only WAV cleanly, test observation provenance tags & keyword query."""
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    sig = (0.3 * np.sin(2 * math.pi * 200.0 * t)).astype(np.float32)
    wav_path = tmp_path / "voice.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((sig * 32767.0).astype(np.int16).tobytes())

    info = probe_media(str(wav_path))
    assert info.has_audio is True and info.has_video is False

    eng = USIEEngine(db_path=tmp_path / "mem.sqlite")
    try:
        opened = eng.open_media(str(wav_path), profile="fast")
        sid = opened["session_id"]
        assert opened["decode_stats"]["used_single_decode_dual_pipe"] is False
        ov = eng.get_overview(sid)
        assert ov["audio_summary"]["has_audio"] is True

        # Provenance separation in memory.
        eng.record_observation(sid, 500, "Character speaks calmly about a secret", end_ms=1500, source="ai", confidence=0.72, tags=["dialogue"])
        eng.record_observation(sid, 800, "Verified Hindi narration cue", source="user", confidence=1.0, tags=["verified"])

        ai_hits = eng.query_memory(sid, query="secret", source="ai")
        assert len(ai_hits["observations"]) == 1
        assert ai_hits["observations"][0]["source"] == "ai"
        usr_hits = eng.query_memory(sid, query="secret", source="user")
        assert len(usr_hits["observations"]) == 0
    finally:
        eng.close()


def test_security_uri_rejection_and_cancel_lifecycle(tmp_path: Path) -> None:
    """Reject unintended URI schemes and verify cooperative FFmpeg cancellation."""
    import threading
    from usie.core.decoder import stream_decode

    for bad in ("http://example.com/v.mp4", "https://example.com/v.mp4", "pipe:0", "concat:a|b"):
        with pytest.raises(ValueError):
            probe_media(bad)

    mp4 = tmp_path / "cancel.mp4"
    r = subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=10:size=160x120:rate=20",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-shortest", str(mp4),
        ],
        capture_output=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()
    info = probe_media(str(mp4))
    cancel = threading.Event()
    frames = [0]

    def on_v(_pts: int, _f) -> None:
        frames[0] += 1
        if frames[0] >= 5:
            cancel.set()

    stats = stream_decode(info, get_profile("balanced"), on_video_frame=on_v, on_audio_chunk=lambda _t, _a: None, cancel_event=cancel)
    assert "cancelled" in stats.warnings
    assert stats.video_frames < 50


def test_dp_av_assignment_and_persistent_soft_bgm() -> None:
    """Verify GPT-6.3 Astra review fixes: optimal DP matching + soft BGM under speech."""
    from usie.sync import _match_av_hits_dp

    # Greedy nearest-neighbor fails on visual [0, 70] vs audio [-70, 30] (gets 1 sync pair);
    # monotonic DP must find BOTH synchronized pairs (0,-70) and (70,30).
    vis = [{"start_ms": 0, "confidence": 0.9}, {"start_ms": 70, "confidence": 0.9}]
    aud = [{"start_ms": -70, "confidence": 0.9}, {"start_ms": 30, "confidence": 0.9}]
    pairs = _match_av_hits_dp(vis, aud, sync_tol_ms=80, max_tol_ms=350)
    assert len(pairs) == 2
    assert all(abs(d) <= 80 for _, _, d in pairs)

    # Persistent spectral floor catches soft 4-tone BGM bed underneath dominant narration.
    sr = 16000
    t = np.arange(int(sr * 6.0), dtype=np.float64) / sr
    prof = get_profile("balanced")
    f0 = 170.0 + 15.0 * np.sin(2 * math.pi * 1.4 * t)
    ph = np.cumsum(2 * math.pi * f0 / sr)
    voice = 0.40 * (0.35 + 0.65 * np.maximum(0.0, np.sin(2 * math.pi * 4.5 * t))) * (
        (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph)) / 1.8
    )
    bgm = 0.08 * (
        np.sin(2 * math.pi * 220 * t)
        + np.sin(2 * math.pi * 330 * t)
        + np.sin(2 * math.pi * 494 * t)
        + np.sin(2 * math.pi * 659 * t)
    ) / 4.0

    # Quiet steady BGM alone must NOT be classified as 100% silence.
    an_bgm = StreamingAudioAnalyzer(prof)
    an_bgm.push(0, bgm.astype(np.float32))
    r_bgm = an_bgm.finalize()
    assert r_bgm.summary["silence_ratio"] < 0.2, r_bgm.summary
    assert r_bgm.summary["music_ratio"] > 0.5, r_bgm.summary

    # Speech + soft BGM must preserve speech_ratio AND detect overlapping music_ratio!
    an_mix = StreamingAudioAnalyzer(prof)
    an_mix.push(0, (voice + bgm).astype(np.float32))
    r_mix = an_mix.finalize()
    assert r_mix.summary["speech_ratio"] > 0.4, r_mix.summary
    assert r_mix.summary["music_ratio"] > 0.3, r_mix.summary
    assert r_mix.summary["overlap_ratio"] > 0.2, r_mix.summary


def test_keyframe_signature_similarity_recurring_scene(tmp_path: Path) -> None:
    """Zero-disk keyframe descriptors rank recurring scene A above contrasting scene B."""
    def frame_fn(t: float, w: int, h: int) -> np.ndarray:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        if t < 2.0 or t >= 4.0:
            # Recurring Scene A: bright warm gold sky + dark blue lower band.
            img[: h // 2, :] = (235, 190, 70)
            img[h // 2 :, :] = (25, 45, 110)
        else:
            # Contrasting Scene B: dark emerald/teal vertical bars.
            img[:, : w // 2] = (15, 70, 55)
            img[:, w // 2 :] = (30, 140, 90)
        return img

    clip = _make_raw_av_clip(tmp_path / "recurring.mp4", 6.0, 10, 160, 120, frame_fn)
    eng = USIEEngine(db_path=":memory:")
    try:
        opened = eng.open_media(str(clip), profile="balanced")
        sid = opened["session_id"]
        kfs = eng.list_keyframes(sid)
        assert kfs["total_keyframes"] >= 3, kfs
        res = eng.find_similar_moments(sid, timestamp_ms=0, top_k=5, exclude_within_ms=1000)
        assert res["descriptor"] == "visual_signature_v1"
        assert len(res["matches"]) >= 1
        # Top match for Scene A (t=0s) must be recurring Scene A (t>=4.0s), NOT Scene B (2..4s)!
        top = res["matches"][0]
        assert top["pts_ms"] >= 3900, res
        assert top["similarity"] > 0.95, res
    finally:
        eng.close()
