"""Tests for universal AI adapters and transport negotiation."""
from __future__ import annotations

import subprocess
from pathlib import Path

from usie import USIEEngine
from usie.adapters import (
    GeminiAdapter,
    ask_video,
    build_openai_content,
    build_perception_pack,
    understand_media,
)
from usie.core.config import load_user_env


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


def test_understand_media_and_env_loader(tmp_path: Path, monkeypatch) -> None:
    """Verify understand_media JSON scene fusion + memory persistence + .env loader."""
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nUSIE_TEST_DUMMY=abc123\n")
    monkeypatch.delenv("USIE_TEST_DUMMY", raising=False)
    loaded = load_user_env(env_file)
    assert loaded == ["USIE_TEST_DUMMY"]
    assert __import__("os").environ["USIE_TEST_DUMMY"] == "abc123"

    # GeminiAdapter must keep the key in x-goog-api-key header, never in the URL query string.
    ga = GeminiAdapter(api_key="AQ.test_dummy_token_value_1234567890")
    assert ga.model == "gemini-3.5-flash-lite"
    assert "gemini-omni-1.2-flash" not in ga.DEFAULT_FALLBACKS
    assert ga._parse_retry_delay_s('{"retryDelay": "23.5s"}') == 23.5
    assert ga._parse_retry_delay_s("Please retry in 12s.") == 12.0

    # Custom endpoint URL validation & 4-key Groq fallback rotation (zero network).
    from io import BytesIO
    import json as _json
    import urllib.error
    import urllib.request
    import pytest
    from usie.adapters import GroqWhisperAdapter
    from usie.core.config import get_groq_api_keys, save_user_env_vars, validate_custom_base_url
    from usie.core.streamer import ClipPayload

    assert validate_custom_base_url("api.example.com/v1/") == "https://api.example.com/v1"
    assert validate_custom_base_url("http://localhost:11434/v1") == "http://localhost:11434/v1"
    for bad_u in ("file:///etc/passwd", "javascript:alert(1)", "http://evil.com/v1"):
        with pytest.raises(ValueError):
            validate_custom_base_url(bad_u)

    env_p = tmp_path / "custom.env"
    save_user_env_vars({"GROQ_API_KEY": "gsk_1_dummy", "GROQ_API_KEY_2": "gsk_2_dummy"}, path=env_p)
    assert (env_p.stat().st_mode & 0o777) == 0o600
    monkeypatch.setenv("GROQ_API_KEY", "gsk_key_one_1234567890")
    monkeypatch.setenv("GROQ_API_KEY_2", "gsk_key_two_1234567890")
    monkeypatch.setenv("GROQ_API_KEY_3", "gsk_key_three_1234567890")
    monkeypatch.setenv("GROQ_API_KEY_4", "gsk_key_four_1234567890")
    assert len(get_groq_api_keys()) == 4

    calls = []
    class _FakeResp:
        def __init__(self, body): self._b = body
        def read(self): return self._b
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def _fake_urlopen(req, timeout=60):
        idx = len(calls) + 1
        calls.append(req.headers.get("Authorization", ""))
        if idx == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, BytesIO(b'{"error":"rate limit"}'))
        if idx == 2:
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, BytesIO(b'{"error":"busy"}'))
        return _FakeResp(_json.dumps({"text": "Ash chose Pikachu", "segments": []}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    gw = GroqWhisperAdapter()
    dummy_wav = ClipPayload(data=b"RIFF" + b"\x00" * 44, fmt="wav", mime_type="audio/wav", mode="audio", start_ms=0, end_ms=1000, duration_ms=1000, sha256="x")
    tr = gw.transcribe_wav(dummy_wav)
    assert tr["text"] == "Ash chose Pikachu"
    assert tr["_groq_key_slot_used"] == 3 and len(tr["_groq_fallback_rotated"]) == 2

    mp4 = tmp_path / "und.mp4"
    r = subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=2.0:size=160x120:rate=15",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=2.0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-shortest", str(mp4),
        ],
        capture_output=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()

    class _MockOmni:
        capabilities = ["text", "image", "audio", "video"]
        model = "mock-omni"

        def ask(self, pack):
            assert pack.clip is not None and pack.clip.mode == "av"
            return {
                "answer": '```json\n{"window_ms":[0,2000],"summary":"Herobrine raises sword","characters_and_objects":["Herobrine","sword"],"actions":["raises sword"],"spoken_text":"Bhaago!","language":"hi","emotion_and_sarcasm":{"label":"tense","is_sarcastic_likely":false,"confidence":0.78,"evidence":"urgent shout + raised sword + high pitch"},"uncertainties":[]}\n```',
                "limitations": [],
            }

    eng = USIEEngine(db_path=":memory:")
    try:
        sid = eng.open_media(str(mp4), profile="fast")["session_id"]
        res = understand_media(eng, sid, adapter_override=_MockOmni(), max_chunks=2)
        assert res["windows_analyzed"] == 1
        assert "Bhaago!" in res["transcript"]
        assert res["scenes"][0]["emotion_and_sarcasm"]["label"] == "tense"
        # Saved into SQLite memory so keyword retrieval works!
        q = eng.query_memory(sid, query="Herobrine", source="ai")
        assert len(q["observations"]) == 1
        assert "Bhaago!" in q["observations"][0]["observation"]
    finally:
        eng.close()


def test_understand_needs_key_and_groq_only(tmp_path: Path, monkeypatch) -> None:
    """When no key is set, return structured needs_api_key prompt; Groq-only mode fuses words + local affect."""
    for v in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(v, raising=False)

    mp4 = tmp_path / "groq.mp4"
    r = subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=2.0:size=160x120:rate=15",
            "-f", "lavfi", "-i", "sine=frequency=300:duration=2.0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-shortest", str(mp4),
        ],
        capture_output=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()

    eng = USIEEngine(db_path=":memory:")
    try:
        sid = eng.open_media(str(mp4), profile="fast")["session_id"]
        # 1. No key -> structured onboarding prompt (never crashes!).
        ask_key = understand_media(eng, sid)
        assert ask_key["ok"] is False
        assert ask_key["needs_api_key"] is True
        assert ask_key["brain_ready"] is False
        assert any(o["provider"] == "gemini" for o in ask_key["free_options"])
        assert any(o["provider"] == "groq" for o in ask_key["free_options"])

        # 2. Groq-only mode fuses exact words + USIE local affect & records to memory.
        monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_key_1234567890")
        from usie import adapters as ad
        monkeypatch.setattr(ad.GroqWhisperAdapter, "transcribe_wav", lambda self, clip, language=None, timeout_s=60: {"text": "Arre bhai bhaago!"})
        res = understand_media(eng, sid, provider="auto", max_chunks=1)
        assert res["ok"] is True and res["provider"] == "groq"
        assert "Arre bhai bhaago!" in res["transcript"]
        assert "visual_character_id_unavailable_without_gemini_or_openrouter" in res["limitations"]
        q = eng.query_memory(sid, query="bhaago", source="ai")
        assert len(q["observations"]) == 1
    finally:
        eng.close()
