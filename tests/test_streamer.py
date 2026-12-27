"""Tests for zero-disk in-memory encoded clip slicing (fMP4 / WAV / downgrade)."""
from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import numpy as np

from usie import USIEEngine, probe_media, slice_clip


def _ffprobe_stdin(data: bytes) -> str:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=format_name,duration:stream=codec_type,codec_name", "-of", "compact", "pipe:0"],
        input=data,
        capture_output=True,
        timeout=15,
    )
    assert r.returncode == 0, r.stderr.decode("utf-8", "ignore")
    return r.stdout.decode("utf-8", "ignore")


def test_clip_fmp4_and_wav_in_memory(tmp_path: Path) -> None:
    sr = 16000
    wav = tmp_path / "src.wav"
    t = np.arange(sr * 3, dtype=np.float64) / sr
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((0.4 * np.sin(2 * math.pi * 440 * t) * 32767).astype(np.int16).tobytes())

    mp4 = tmp_path / "src.mp4"
    r = subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=20",
            "-i", str(wav),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(mp4),
        ],
        capture_output=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()

    info = probe_media(str(mp4))
    av = slice_clip(info, 500, 2200, mode="av", fmt="mp4", max_dim=320)
    assert av.byte_size > 1000
    probed = _ffprobe_stdin(av.data)
    assert "codec_type=video" in probed and "codec_type=audio" in probed

    aud = slice_clip(info, 500, 2000, mode="audio", fmt="wav")
    assert aud.byte_size > 1000
    probed_a = _ffprobe_stdin(aud.data)
    assert "codec_type=audio" in probed_a

    # Audio-only clip requested with mode='av' should auto-downgrade cleanly.
    winfo = probe_media(str(wav))
    wd = slice_clip(winfo, 200, 1200, mode="av")
    assert wd.mode == "audio"
    assert "source_has_no_video_downgraded_to_audio" in wd.notes
