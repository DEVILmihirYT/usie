"""Universal free-first AI provider adapters with transport negotiation.

Connects ANY AI model to USIE without locking the core engine to one vendor:
  - Native Omni (video+audio+text): e.g. nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free
  - Native Video+Vision (video+text + USIE audio affect): nemotron-3.5-super-vl:free, gemma-4-26b-a4b-it:free
  - Text-only Reasoning (structured synchronized timeline + events + prosody cues):
      prime-intellect/intellect-4:free, nvidia/nemotron-3-ultra-550b-a55b:free, z-ai/glm-5.3:free
  - Optional Gemini native inline MP4/WAV free tier (GEMINI_API_KEY)
  - Optional Groq free Whisper ASR (GROQ_API_KEY)
  - Optional local OpenCode CLI bridge (uses already-configured free models, zero key copying!)
  - Generic OpenAI-compatible endpoint (Ollama, LM Studio, vLLM, etc.)

No paid APIs are ever called implicitly. All network calls use stdlib urllib.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from ..core.engine import USIEEngine
from ..core.streamer import ClipPayload

FREE_MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free": {
        "provider": "openrouter",
        "capabilities": ["text", "image", "audio", "video"],
        "transport": "native_av_mp4",
        "context": 256000,
    },
    "nvidia/nemotron-3.5-super-vl:free": {
        "provider": "openrouter",
        "capabilities": ["text", "image", "video"],
        "transport": "native_video_plus_affect",
        "context": 1000000,
    },
    "google/gemma-4-26b-a4b-it:free": {
        "provider": "openrouter",
        "capabilities": ["text", "image", "video"],
        "transport": "native_video_plus_affect",
        "context": 262144,
    },
    "google/gemma-4-31b-it:free": {
        "provider": "openrouter",
        "capabilities": ["text", "image"],
        "transport": "structured_timeline",
        "context": 262144,
    },
    "prime-intellect/intellect-4:free": {
        "provider": "openrouter",
        "capabilities": ["text"],
        "transport": "structured_timeline",
        "context": 1000000,
    },
    "nvidia/nemotron-3-ultra-550b-a55b:free": {
        "provider": "openrouter",
        "capabilities": ["text"],
        "transport": "structured_timeline",
        "context": 1000000,
    },
    "z-ai/glm-5.3:free": {
        "provider": "openrouter",
        "capabilities": ["text"],
        "transport": "structured_timeline",
        "context": 1048576,
    },
    "opencode/deepseek-v4.1-flash-free": {
        "provider": "opencode",
        "capabilities": ["text"],
        "transport": "structured_timeline",
        "context": 128000,
    },
}


@dataclass
class PerceptionPack:
    """Portable synchronized perception bundle negotiated for a target AI's modalities."""

    session_id: str
    transport: str
    prompt_text: str
    clip: Optional[ClipPayload] = None
    audio_clip: Optional[ClipPayload] = None
    limitations: list[str] = field(default_factory=list)


def _infer_transport(capabilities: list[str]) -> str:
    caps = set(c.lower() for c in capabilities)
    if "video" in caps and "audio" in caps:
        return "native_av_mp4"
    if "video" in caps:
        return "native_video_plus_affect"
    if "audio" in caps:
        return "native_audio_plus_timeline"
    return "structured_timeline"


def build_perception_pack(
    engine: USIEEngine,
    session_id: str,
    question: str,
    capabilities: Optional[list[str]] = None,
    start_ms: int = 0,
    end_ms: Optional[int] = None,
    max_bins: int = 32,
    max_events: int = 40,
    max_dim: int = 360,
    max_bytes: int = 1_500_000,
    clip_fps: Optional[float] = None,
) -> PerceptionPack:
    """Build a token-bounded multimodal context pack tailored to model capabilities."""
    caps = list(capabilities or ["text"])
    transport = _infer_transport(caps)
    overview = engine.get_overview(session_id)
    dur_ms = int(overview["media"]["duration_ms"] or 0)
    s_ms = max(0, int(start_ms))
    e_ms = int(end_ms) if end_ms is not None else dur_ms
    if dur_ms > 0:
        e_ms = min(e_ms, dur_ms)

    # Fetch full window (up to 200 bins/events) and uniformly sample across the entire arc
    # so long videos never lose their second half to head-only truncation.
    scan = engine.scan_timeline(session_id, start_ms=s_ms, end_ms=e_ms or None, limit=200)
    all_bins = scan["bins"]
    bins_sampled = False
    if len(all_bins) > max_bins:
        bins_sampled = True
        step = len(all_bins) / float(max_bins)
        all_bins = [all_bins[int(i * step)] for i in range(max_bins)]

    moments = engine.find_moments(session_id, start_ms=s_ms, end_ms=e_ms or None, limit=200)
    all_events = moments["events"]
    events_sampled = False
    if len(all_events) > max_events:
        events_sampled = True
        # Prioritize cross-modal & high-salience events while keeping temporal coverage.
        priority = {
            "smash_cut": 3, "dramatic_pause": 3, "av_hit_sync": 3, "av_mismatch": 2,
            "tone_shift": 2, "audio_leads_cut": 2, "tension_ramp": 2, "scene_cut": 2,
            "vocal_burst": 1, "sfx_impact": 1, "color_mood_shift": 1,
        }
        ranked = sorted(
            enumerate(all_events),
            key=lambda it: (priority.get(it[1]["type"], 0), float(it[1].get("confidence", 0.0))),
            reverse=True,
        )
        chosen_idx = sorted(i for i, _ in ranked[:max_events])
        all_events = [all_events[i] for i in chosen_idx]

    mem = engine.query_memory(session_id, start_ms=s_ms, end_ms=e_ms or None, limit=15)

    structured = {
        "session_id": session_id,
        "window_ms": [s_ms, e_ms],
        "media": overview["media"],
        "pacing": overview["pacing"],
        "visual_summary": overview["visual_summary"],
        "audio_summary": overview["audio_summary"],
        "audio_affect": overview["audio_affect"],
        "timeline_bins": all_bins,
        "timeline_coverage": {"total_bins": scan["total_bins"], "included_bins": len(all_bins), "uniformly_sampled": bins_sampled},
        "events": all_events,
        "events_coverage": {"total_events": moments["total_matches"], "included_events": len(all_events), "salience_sampled": events_sampled},
        "prior_observations": mem["observations"],
        "methodology": overview["methodology"],
    }

    limitations: list[str] = list(overview["pacing"].get("limitations") or [])
    if bins_sampled:
        limitations.append(f"timeline_uniformly_sampled_{len(all_bins)}_of_{scan['total_bins']}_bins")
    if events_sampled:
        limitations.append(f"events_salience_sampled_{len(all_events)}_of_{moments['total_matches']}_events")
    clip: Optional[ClipPayload] = None
    audio_clip: Optional[ClipPayload] = None

    if transport in ("native_av_mp4", "native_video_plus_affect") and overview["media"]["has_video"]:
        clip_end = min(e_ms, s_ms + 20_000) if e_ms > s_ms else s_ms + 4000
        if e_ms - s_ms > 20_000:
            limitations.append(f"native_clip_capped_to_first_20s_of_window_{s_ms}_{clip_end}ms")
        mode = "av" if (transport == "native_av_mp4" and overview["media"]["has_audio"]) else "video"
        clip = engine.get_media_clip(
            session_id,
            start_ms=s_ms,
            end_ms=clip_end,
            mode=mode,
            fmt="mp4",
            max_dim=max_dim,
            max_bytes=max_bytes,
            fps=clip_fps,
        )
        limitations.extend(clip.notes)
    elif transport == "native_audio_plus_timeline" and overview["media"]["has_audio"]:
        clip_end = min(e_ms, s_ms + 20_000) if e_ms > s_ms else s_ms + 4000
        audio_clip = engine.get_media_clip(
            session_id,
            start_ms=s_ms,
            end_ms=clip_end,
            mode="audio",
            fmt="wav",
            max_bytes=max_bytes,
        )
        limitations.extend(audio_clip.notes)
    elif transport == "structured_timeline":
        limitations.append("text_only_model_receives_structured_perception_not_raw_pixels_or_waveform")

    policy = (
        "You are answering using USIE (Universal Sensory Intelligence Engine) synchronized perception data. "
        "Cite exact timestamps in seconds/ms. Distinguish measured acoustics/motion from inference. "
        "Never claim definitive hidden emotions (e.g., angry/sad) solely from acoustic prosody; respect `limitations`."
    )
    prompt_text = (
        f"{policy}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        f"USIE PERCEPTION DATA (JSON):\n{json.dumps(structured, separators=(',', ':'))}"
    )
    return PerceptionPack(
        session_id=session_id,
        transport=transport,
        prompt_text=prompt_text,
        clip=clip,
        audio_clip=audio_clip,
        limitations=list(dict.fromkeys(limitations)),
    )


def _post_json(url: str, payload: dict, headers: dict[str, str], timeout_s: int = 90) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", "ignore")[:500]
        raise RuntimeError(f"HTTP {e.code} from {url}: {err_body}") from e


def build_openai_content(pack: PerceptionPack, audio_as_input_audio: bool = True) -> list[dict]:
    """Convert a PerceptionPack into OpenAI/OpenRouter chat content blocks."""
    content: list[dict] = [{"type": "text", "text": pack.prompt_text}]
    if pack.clip is not None:
        content.append({
            "type": "video_url",
            "video_url": {"url": pack.clip.to_data_url()},
        })
    if pack.audio_clip is not None and audio_as_input_audio:
        content.append({
            "type": "input_audio",
            "input_audio": {"data": pack.audio_clip.to_base64(), "format": pack.audio_clip.fmt},
        })
    return content


class OpenAICompatibleAdapter:
    """Adapter for OpenRouter, Ollama, LM Studio, vLLM, or any OpenAI-compatible API."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://openrouter.ai/api/v1",
        api_key: Optional[str] = None,
        capabilities: Optional[list[str]] = None,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        meta = FREE_MODEL_CATALOG.get(model)
        self.capabilities = list(capabilities or (meta["capabilities"] if meta else ["text"]))
        self.extra_headers = dict(extra_headers or {})

    def ask(self, pack: PerceptionPack, max_tokens: int = 800, temperature: float = 0.2, timeout_s: int = 90) -> dict:
        headers = dict(self.extra_headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": build_openai_content(pack)}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        data = _post_json(f"{self.base_url}/chat/completions", payload, headers, timeout_s=timeout_s)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        return {
            "provider": self.base_url,
            "model": self.model,
            "transport": pack.transport,
            "answer": msg.get("content") or "",
            "limitations": pack.limitations,
            "usage": data.get("usage"),
        }


class OpenRouterAdapter(OpenAICompatibleAdapter):
    """OpenRouter free-first adapter (reads OPENROUTER_API_KEY env var)."""

    def __init__(
        self,
        model: str = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        api_key: Optional[str] = None,
        capabilities: Optional[list[str]] = None,
    ) -> None:
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY not set (no key is hardcoded or read from other apps).")
        super().__init__(
            model=model,
            base_url="https://openrouter.ai/api/v1",
            api_key=key,
            capabilities=capabilities,
            extra_headers={"HTTP-Referer": "https://github.com/DEVILmihirYT/usie", "X-Title": "USIE"},
        )


class GeminiAdapter:
    """Optional Google AI Studio / Gemini native video+audio inlineData adapter."""

    def __init__(self, model: str = "gemini-2.5-flash", api_key: Optional[str] = None) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not set.")
        self.model = model
        self.api_key = key
        self.capabilities = ["text", "image", "audio", "video"]

    def ask(self, pack: PerceptionPack, max_tokens: int = 800, timeout_s: int = 90) -> dict:
        parts: list[dict] = [{"text": pack.prompt_text}]
        media = pack.clip or pack.audio_clip
        if media is not None:
            parts.append({"inlineData": {"mimeType": media.mime_type, "data": media.to_base64()}})
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = {"contents": [{"parts": parts}], "generationConfig": {"maxOutputTokens": max_tokens}}
        data = _post_json(url, payload, {}, timeout_s=timeout_s)
        cands = data.get("candidates") or [{}]
        text_parts = ((cands[0].get("content") or {}).get("parts")) or []
        answer = "\n".join(p.get("text", "") for p in text_parts if "text" in p).strip()
        return {
            "provider": "gemini",
            "model": self.model,
            "transport": pack.transport,
            "answer": answer,
            "limitations": pack.limitations,
        }


class GroqWhisperAdapter:
    """Optional Groq free-tier Whisper ASR helper (speech-to-text ONLY, not emotion!)."""

    def __init__(self, model: str = "whisper-large-v3-turbo", api_key: Optional[str] = None) -> None:
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY not set.")
        self.model = model
        self.api_key = key

    def transcribe_wav(self, audio_clip: ClipPayload, language: Optional[str] = None, timeout_s: int = 60) -> dict:
        boundary = f"----usie-{uuid.uuid4().hex}"
        chunks: list[bytes] = []

        def add_field(name: str, val: str) -> None:
            chunks.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode("utf-8")
            )

        add_field("model", self.model)
        add_field("response_format", "verbose_json")
        if language:
            add_field("language", language)
        filename = f"clip.{audio_clip.fmt}"
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {audio_clip.mime_type}\r\n\r\n".encode("utf-8")
        )
        chunks.append(audio_clip.data)
        chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(chunks)

        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))


class OpenCodeCLIAdapter:
    """Bridge to locally configured free models via `opencode run` (no key extraction)."""

    def __init__(self, model: str = "opencode/deepseek-v4.1-flash-free") -> None:
        if not shutil.which("opencode"):
            raise RuntimeError("`opencode` CLI not found on PATH.")
        self.model = model
        self.capabilities = ["text"]

    def ask(self, pack: PerceptionPack, timeout_s: int = 120) -> dict:
        prompt = (
            "Do NOT use any tools. Answer directly and concisely from the perception data below.\n\n"
            + pack.prompt_text
        )
        r = subprocess.run(
            ["opencode", "run", "--model", self.model, prompt],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if r.returncode != 0:
            raise RuntimeError(f"opencode run failed (rc={r.returncode}): {(r.stderr or r.stdout)[:400]}")
        return {
            "provider": "opencode-cli",
            "model": self.model,
            "transport": pack.transport,
            "answer": r.stdout.strip(),
            "limitations": pack.limitations,
        }


def ask_video(
    engine: USIEEngine,
    session_id: str,
    question: str,
    adapter: Any,
    start_ms: int = 0,
    end_ms: Optional[int] = None,
    record: bool = True,
) -> dict:
    """Build a capability-negotiated pack, ask the adapter, and optionally save AI provenance."""
    pack = build_perception_pack(
        engine,
        session_id=session_id,
        question=question,
        capabilities=getattr(adapter, "capabilities", ["text"]),
        start_ms=start_ms,
        end_ms=end_ms,
    )
    resp = adapter.ask(pack)
    if record and resp.get("answer"):
        engine.record_observation(
            session_id=session_id,
            start_ms=start_ms,
            end_ms=end_ms,
            observation=f"[Q: {question[:140]}] {resp['answer'][:1700]}",
            source="ai",
            confidence=0.7,
            tags=[f"model:{resp.get('model', 'unknown')}", f"transport:{resp.get('transport', 'unknown')}"],
        )
    return resp
