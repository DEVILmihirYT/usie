"""Tests for universal AI adapters and transport negotiation."""
from __future__ import annotations

import subprocess
from pathlib import Path

from usie import USIEEngine
from usie.adapters import ask_video, build_openai_content, build_perception_pack


class _FakeAdapter:
    def __init__(self, caps):
        self.capabilities = caps
        self.model = "fake-model"
        self.seen_pack = None

    def ask(self, pack):
        self.seen_pack = pack
        return {
            "provider": "fake",
            "model": self.model,
            "transport": pack.transport,
            "answer": "Verified test observation from perception pack.",
            "limitations": pack.limitations,
        }


def test_adapter_transport_negotiation(tmp_path: Path) -> None:
    mp4 = tmp_path / "adapt.mp4"
    r = subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=2.5:size=240x180:rate=15",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=2.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(mp4),
        ],
        capture_output=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()

    eng = USIEEngine(db_path=":memory:")
    try:
        sid = eng.open_media(str(mp4), profile="fast")["session_id"]

        omni = build_perception_pack(eng, sid, "Describe hits", capabilities=["text", "image", "audio", "video"])
        assert omni.transport == "native_av_mp4" and omni.clip is not None
        blocks = build_openai_content(omni)
        assert any(b.get("type") == "video_url" for b in blocks)

        vl = build_perception_pack(eng, sid, "Describe motion", capabilities=["text", "image", "video"])
        assert vl.transport == "native_video_plus_affect" and vl.clip is not None and vl.clip.mode == "video"

        aud = build_perception_pack(eng, sid, "Listen to tone", capabilities=["text", "audio"])
        assert aud.transport == "native_audio_plus_timeline" and aud.audio_clip is not None

        fake = _FakeAdapter(["text"])
        resp = ask_video(eng, sid, "Summarize pacing", fake, record=True)
        assert resp["transport"] == "structured_timeline"
        assert fake.seen_pack.clip is None
        mem = eng.query_memory(sid, query="Verified", source="ai")
        assert len(mem["observations"]) == 1
    finally:
        eng.close()
