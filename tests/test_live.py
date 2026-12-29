"""Tests for USIE v0.5.0 live streaming, FFT pan-invariant change-gate,
caption overlap deduplication, security URI checks, and Gemini Live setup payloads.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from usie.live import CaptionRingBuffer, GateConfig, LiveGeminiClient, SmartChangeGate, resolve_stream_source, run_live_session
from usie.live.session import build_live_ffmpeg_cmd
from usie.live.sources import StreamTarget, merge_overlap_text


def test_l1_pan_invariance_vs_scene_cut() -> None:
    """FFT phase-correlation suppresses smooth camera pan while catching hard cuts."""
    rng = np.random.default_rng(12)
    canvas = rng.integers(30, 220, size=(120, 260, 3), dtype=np.uint8)
    gate = SmartChangeGate(GateConfig(residual_floor=6.0, cooldown_ms=1000))

    fired_during_pan = 0
    for i in range(15):
        x = i * 3
        frame = canvas[15:105, x : x + 160]
        d = gate.evaluate(i * 200, frame)
        if i >= 2 and d.fire:
            fired_during_pan += 1
    assert fired_during_pan == 0, f"Camera pan should not spam triggers, fired={fired_during_pan}"
    assert gate.pan_frames_suppressed >= 5

    # Hard scene cut (completely different brightness/color) MUST fire immediately even inside cooldown!
    cut_frame = np.full((90, 160, 3), 12, dtype=np.uint8)
    cut_dec = gate.evaluate(3100, cut_frame)
    assert cut_dec.fire is True and "scene_cut" in cut_dec.reasons


def test_l2_subtle_text_edge_change_and_l3_independent_audio() -> None:
    """Localized text popup triggers edge change; static video + loud audio triggers audio_spike."""
    gate = SmartChangeGate(GateConfig(edge_tile_thr=0.06, edge_persist_frames=1, cooldown_ms=500))
    base = np.full((90, 160, 3), 25, dtype=np.uint8)
    assert gate.evaluate(0, base, audio_rms_db=-45.0).fire is True  # stream_start

    # Seed steady quiet audio floor.
    for i in range(1, 7):
        gate.evaluate(i * 200, base, audio_rms_db=-44.0)

    # Completely static video + loud audio spike MUST fire independently!
    aud_dec = gate.evaluate(1600, base, audio_rms_db=-14.0)
    assert aud_dec.fire is True and "audio_spike" in aud_dec.reasons

    # Localized crisp high-contrast stripes simulating text popping up in bottom-left tile.
    txt_frame = base.copy()
    for y in range(70, 86, 2):
        txt_frame[y, 6:36] = (250, 250, 250)
    txt_dec = gate.evaluate(2500, txt_frame, audio_rms_db=-44.0)
    assert txt_dec.fire is True and "text_or_edge_change" in txt_dec.reasons


def test_l4_caption_overlap_dedupe_and_ring_eviction() -> None:
    assert merge_overlap_text("hello world how", "world how are you") == "hello world how are you"
    ring = CaptionRingBuffer(window_ms=5000)
    d1 = ring.push(1000, "bhai dekho Herobrine")
    assert d1 == "bhai dekho Herobrine"
    d2 = ring.push(2000, "dekho Herobrine aa gaya")
    assert d2 == "aa gaya"
    # Duplicate update returns empty string.
    assert ring.push(2500, "Herobrine aa gaya") == ""
    # Eviction after window_ms removes old tokens.
    ring.push(9000, "naya scene")
    assert "bhai" not in ring.recent_text(9000)
    assert "naya scene" in ring.recent_text(9000)


def test_l5_live_session_and_security_uri_and_bidi_payload(tmp_path: Path) -> None:
    """Validate unsafe URI rejection, FFmpeg live flags, zero-disk live session, and Bidi setup."""
    for bad in ("concat:a|b", "pipe:0", "file:///etc/passwd", "data:video/mp4;base64,AA=="):
        with pytest.raises(ValueError):
            resolve_stream_source(bad)

    hls_target = StreamTarget(original_url="https://example.com/live.m3u8", stream_url="https://example.com/live.m3u8", source_type="direct_live", is_live=True)
    cmd = build_live_ffmpeg_cmd(hls_target, audio_fd=3)
    assert "-reconnect" in cmd and "-fflags" in cmd and "nobuffer" in cmd

    rtsp_target = StreamTarget(original_url="rtsp://example.com/cam", stream_url="rtsp://example.com/cam", source_type="direct_live", is_live=True)
    cmd_r = build_live_ffmpeg_cmd(rtsp_target, audio_fd=3)
    assert "-rtsp_transport" in cmd_r and "tcp" in cmd_r

    # Run real zero-disk live session over a static+cut synthetic file.
    mp4 = tmp_path / "live_sim.mp4"
    r = subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=10:d=2",
            "-f", "lavfi", "-i", "color=c=red:s=160x90:r=10:d=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]",
            "-map", "[v]", "-map", "2:a",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-shortest", str(mp4),
        ],
        capture_output=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()
    target = resolve_stream_source(str(mp4))
    work = tmp_path / "work"
    work.mkdir()
    res = run_live_session(target, max_seconds=8.0, fps=5.0)
    assert res.gate_stats["frames_seen"] >= 10
    assert any("stream_start" in e["reasons"] for e in res.events)
    assert any("scene_cut" in e["reasons"] for e in res.events)
    assert res.gate_stats["triggers_fired"] < res.gate_stats["frames_seen"]
    assert list(work.rglob("*.jpg")) == [] and list(work.rglob("*.png")) == []

    # Empty gate must report 0.0 saved ratio (never misleading 1.0 on failed streams).
    empty_stats = SmartChangeGate().stats(duration_ms=8000)
    assert empty_stats["calls_saved_ratio"] == 0.0 and empty_stats["estimated_blind_1s_calls"] == 0

    # Video-only local file must succeed without audio pipe failure.
    vo_mp4 = tmp_path / "video_only.mp4"
    rv = subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", "color=c=green:s=160x90:r=10:d=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(vo_mp4),
        ],
        capture_output=True,
        timeout=30,
    )
    assert rv.returncode == 0, rv.stderr.decode()
    vo_res = run_live_session(resolve_stream_source(str(vo_mp4)), max_seconds=6.0, fps=5.0)
    assert vo_res.gate_stats["frames_seen"] >= 5 and vo_res.warnings == []

    # Validate unsafe URI rejection (including Android content://), headers, and split DASH audio_url.
    for bad in ("concat:a|b", "pipe:0", "file:///etc/passwd", "data:video/mp4;base64,AA==", "content://com.whatsapp.provider/media/1"):
        with pytest.raises(ValueError):
            resolve_stream_source(bad)

    dash_target = StreamTarget(
        original_url="https://www.youtube.com/watch?v=abc123def45",
        stream_url="https://example.com/v.mp4",
        audio_url="https://example.com/a.m4a",
        http_headers={"User-Agent": "TestUA/1.0\r\nEvil: injected"},
        source_type="youtube_vod",
        is_live=False,
    )
    cmd_dash = build_live_ffmpeg_cmd(dash_target, audio_fd=3)
    assert cmd_dash.count("-i") == 2 and "1:a:0" in cmd_dash and "-headers" in cmd_dash
    hdr_val = cmd_dash[cmd_dash.index("-headers") + 1]
    assert hdr_val.count("\r\n") == 1  # sanitized header injection

    # BidiGenerateContent wire payload check.
    gc = LiveGeminiClient(api_key="AQ.dummy_test_key_1234567890")
    setup = gc.build_setup_message()
    assert setup["setup"]["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert "outputAudioTranscription" not in setup["setup"]["generationConfig"]
    assert setup["setup"]["outputAudioTranscription"] == {}
    chunk_msg = gc.build_audio_chunk_message(np.zeros(1600, dtype=np.float32))
    assert chunk_msg["realtimeInput"]["mediaChunks"][0]["mimeType"] == "audio/pcm;rate=16000"


def test_l6_caption_generator_srt_vtt_and_acoustic_cues(tmp_path: Path) -> None:
    """Verify SRT/VTT/TXT formatting, acoustic loud/pause cues, and zero-disk generate_captions."""
    import json as _json
    from usie.live.captions import _annotate_acoustic_cues, format_srt, format_txt, format_vtt, generate_captions
    from usie.core.streamer import ClipPayload

    # Build 4 s WAV: 1 s quiet, 1.5 s silence gap, 1.5 s loud tone.
    sr = 16000
    t1 = np.arange(sr, dtype=np.float32) / sr
    t2 = np.arange(int(1.5 * sr), dtype=np.float32) / sr
    pcm = np.concatenate([
        0.04 * np.sin(2 * np.pi * 220 * t1),
        np.zeros(int(1.5 * sr), dtype=np.float32),
        0.45 * np.sin(2 * np.pi * 440 * t2),
    ])
    pcm16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
    wav = ClipPayload(data=b"RIFF" + b"\x00" * 40 + pcm16.tobytes(), fmt="wav", mime_type="audio/wav", mode="audio", start_ms=0, end_ms=4000, duration_ms=4000, sha256="w")

    segs = [
        {"start_ms": 0, "end_ms": 1000, "text": "Shuru me shant", "tone": "calm", "tags": []},
        {"start_ms": 2500, "end_ms": 4000, "text": "Bhaago!", "tone": "excited", "tags": []},
    ]
    _annotate_acoustic_cues(segs, wav)
    assert "pause-before" in segs[1]["tags"] and "loud" in segs[1]["tags"]
    srt = format_srt(segs, include_tone_tags=True)
    assert "00:00:00,000 --> 00:00:01,000" in srt and "[excited]" in srt and "Bhaago!" in srt
    assert format_vtt(segs).startswith("WEBVTT")
    assert "[00:00:02-00:00:04]" in format_txt(segs)

    mp4 = tmp_path / "cap_src.mp4"
    r = subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:r=10:d=3",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-shortest", str(mp4),
        ],
        capture_output=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()

    class _FakeCapAdapter:
        model = "fake-cap"
        def ask(self, pack):
            return {"model": "fake-cap", "answer": _json.dumps({
                "language": "hi-en",
                "segments": [{"start_s": 0.0, "end_s": 2.0, "text": "Test caption line", "tone": "tense"}],
            })}

    out_srt = tmp_path / "out.srt"
    res = generate_captions(str(mp4), provider="gemini", fmt="srt", out_path=str(out_srt), adapter_override=_FakeCapAdapter())
    assert res["ok"] is True and res["segment_count"] == 1 and res["zero_disk_frames"] is True
    assert out_srt.is_file() and "[tense] Test caption line" in out_srt.read_text(encoding="utf-8")
    assert list(tmp_path.rglob("*.jpg")) == [] and list(tmp_path.rglob("*.png")) == []
