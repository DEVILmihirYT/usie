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
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from ..core.config import get_custom_api_config, get_groq_api_keys, validate_custom_base_url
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
    max_clip_ms: int = 20_000,
    include_prior_observations: bool = True,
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

    mem = engine.query_memory(session_id, start_ms=s_ms, end_ms=e_ms or None, limit=15) if include_prior_observations else {"observations": []}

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
        cap_ms = max(2000, min(int(max_clip_ms), 65_000))
        clip_end = min(e_ms, s_ms + cap_ms) if e_ms > s_ms else s_ms + 4000
        if e_ms - s_ms > cap_ms:
            limitations.append(f"native_clip_capped_to_first_{cap_ms // 1000}s_of_window_{s_ms}_{clip_end}ms")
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
            max_duration_ms=max(65_000, cap_ms + 5000),
        )
        limitations.extend(clip.notes)
    elif transport == "native_audio_plus_timeline" and overview["media"]["has_audio"]:
        cap_ms = max(2000, min(int(max_clip_ms), 65_000))
        clip_end = min(e_ms, s_ms + cap_ms) if e_ms > s_ms else s_ms + 4000
        audio_clip = engine.get_media_clip(
            session_id,
            start_ms=s_ms,
            end_ms=clip_end,
            mode="audio",
            fmt="wav",
            max_bytes=max_bytes,
            max_duration_ms=max(65_000, cap_ms + 5000),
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
    """Optional Google AI Studio / Gemini native video+audio inlineData adapter.

    Uses the `x-goog-api-key` header (supports both new `AQ.` keys and legacy `AIza` keys
    without placing secrets in request URLs). Automatically rotates to fallback Flash
    models on temporary HTTP 503/429 spikes or timeouts when using the default model.
    """

    DEFAULT_FALLBACKS = (
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
    )

    def __init__(self, model: str = "gemini-3.5-flash-lite", api_key: Optional[str] = None) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not set. Save a free key in ~/.config/usie/.env or run `usie auth set gemini`.")
        self.model = model
        self.api_key = key
        self.capabilities = ["text", "image", "audio", "video"]

    @staticmethod
    def _parse_retry_delay_s(msg: str) -> Optional[float]:
        for pat in (r'"retryDelay"\s*:\s*"([0-9]+(?:\.[0-9]+)?)s"', r"retry in ([0-9]+(?:\.[0-9]+)?)s"):
            m = re.search(pat, msg, re.I)
            if m:
                try:
                    return float(m.group(1))
                except ValueError:
                    return None
        return None

    def ask(self, pack: PerceptionPack, max_tokens: int = 2500, timeout_s: int = 90) -> dict:
        parts: list[dict] = [{"text": pack.prompt_text}]
        media = pack.clip or pack.audio_clip
        if media is not None:
            parts.append({"inlineData": {"mimeType": media.mime_type, "data": media.to_base64()}})
        candidates = [self.model] + [m for m in self.DEFAULT_FALLBACKS if m != self.model]
        payload = {"contents": [{"parts": parts}], "generationConfig": {"maxOutputTokens": max_tokens}}
        last_err: Optional[Exception] = None
        slept_once = False
        for idx, mdl in enumerate(candidates):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent"
            for attempt in range(2):
                try:
                    data = _post_json(url, payload, {"x-goog-api-key": self.api_key}, timeout_s=timeout_s)
                    cands = data.get("candidates") or [{}]
                    text_parts = ((cands[0].get("content") or {}).get("parts")) or []
                    answer = "\n".join(p.get("text", "") for p in text_parts if "text" in p).strip()
                    lims = list(pack.limitations)
                    if idx > 0:
                        lims.append(f"gemini_fallback_used:{self.model}->{mdl}")
                    return {
                        "provider": "gemini",
                        "model": mdl,
                        "transport": pack.transport,
                        "answer": answer,
                        "limitations": lims,
                    }
                except Exception as exc:
                    last_err = exc
                    msg = str(exc)
                    if "HTTP 429" in msg and not slept_once and attempt == 0:
                        delay = self._parse_retry_delay_s(msg) or 15.0
                        if delay <= 45.0:
                            time.sleep(delay + 1.0)
                            slept_once = True
                            continue
                    # Retry next Flash model only on transient demand/rate/timeout issues.
                    if any(tok in msg for tok in ("HTTP 503", "HTTP 429", "HTTP 500", "timed out", "UNAVAILABLE")):
                        break
                    raise
        assert last_err is not None
        raise last_err


class CustomEndpointAdapter(OpenAICompatibleAdapter):
    """User-configured custom platform endpoint (any URL + API key + optional model)."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        capabilities: Optional[list[str]] = None,
    ) -> None:
        cfg = get_custom_api_config()
        raw_url = base_url or cfg["base_url"]
        if not raw_url:
            raise RuntimeError("CUSTOM_API_BASE_URL not set. Run `usie auth set custom` first.")
        norm_url = validate_custom_base_url(raw_url)
        key = api_key or cfg["api_key"] or None
        if not key:
            raise RuntimeError("CUSTOM_API_KEY not set. Run `usie auth set custom` first.")
        mdl = (model or cfg["model"] or "gpt-4o-mini").strip()
        super().__init__(
            model=mdl,
            base_url=norm_url,
            api_key=key,
            capabilities=list(capabilities or ["text", "image", "audio", "video"]),
        )


class GroqWhisperAdapter:
    """Groq free-tier Whisper ASR helper with automatic 4-key fallback rotation.

    Reads GROQ_API_KEY, GROQ_API_KEY_2, GROQ_API_KEY_3, GROQ_API_KEY_4 (and optional
    comma-separated GROQ_API_KEYS). On HTTP 429/401/403/500/503 or timeout, automatically
    switches to the next key slot without ever printing or logging any secret value.
    """

    def __init__(
        self,
        model: str = "whisper-large-v3-turbo",
        api_key: Optional[str] = None,
        api_keys: Optional[list[str]] = None,
    ) -> None:
        if api_keys is not None:
            keys = [k.strip() for k in api_keys if k and k.strip()][:4]
        elif api_key:
            keys = [api_key.strip()]
        else:
            keys = get_groq_api_keys()
        if not keys:
            raise RuntimeError("No Groq API key configured. Run `usie auth setup-groq` (up to 4 free keys).")
        self.model = model
        self.api_keys = keys
        self.api_key = keys[0]

    def _build_request(self, audio_clip: ClipPayload, key: str, language: Optional[str]) -> urllib.request.Request:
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

        return urllib.request.Request(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "usie/0.10.1",
                "Accept": "application/json",
            },
            method="POST",
        )

    def transcribe_wav(self, audio_clip: ClipPayload, language: Optional[str] = None, timeout_s: int = 60) -> dict:
        last_err: Optional[Exception] = None
        rotated: list[str] = []
        for idx, key in enumerate(self.api_keys):
            req = self._build_request(audio_clip, key=key, language=language)
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                data["_groq_key_slot_used"] = idx + 1
                data["_groq_keys_total"] = len(self.api_keys)
                if rotated:
                    data["_groq_fallback_rotated"] = rotated
                return data
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", "ignore").replace(key, "<REDACTED>")[:200]
                last_err = RuntimeError(f"Groq HTTP {exc.code} (slot {idx + 1}): {err_body}")
                if exc.code in (429, 401, 403, 500, 502, 503) and idx + 1 < len(self.api_keys):
                    rotated.append(f"slot_{idx + 1}_http_{exc.code}->slot_{idx + 2}")
                    continue
                raise last_err from exc
            except Exception as exc:
                safe_msg = str(exc).replace(key, "<REDACTED>")[:180]
                last_err = RuntimeError(f"Groq error (slot {idx + 1}): {type(exc).__name__}: {safe_msg}")
                if idx + 1 < len(self.api_keys):
                    rotated.append(f"slot_{idx + 1}_{type(exc).__name__}->slot_{idx + 2}")
                    continue
                raise last_err from exc
        assert last_err is not None
        raise last_err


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


def _extract_json_block(text: str) -> Optional[dict]:
    """Best-effort parse of JSON object from LLM text (handles markdown code fences)."""
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        i = raw.find("{")
        j = raw.rfind("}")
        if 0 <= i < j:
            try:
                obj = json.loads(raw[i : j + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def understand_media(
    engine: USIEEngine,
    session_id: str,
    provider: str = "auto",
    model: Optional[str] = None,
    start_ms: int = 0,
    end_ms: Optional[int] = None,
    chunk_ms: int = 20_000,
    max_chunks: int = 3,
    clip_fps: Optional[float] = None,
    language: Optional[str] = None,
    record: bool = True,
    adapter_override: Optional[Any] = None,
) -> dict:
    """Deep multimodal understanding fusing:
      1. Visuals (characters, objects, actions, on-screen text)
      2. Exact speech transcript (Hindi / English / code-switched)
      3. Tone, emotion & sarcasm cues combining visuals + words + USIE measured prosody!

    Provider auto-selection:
      - GEMINI_API_KEY set     -> native video+audio Gemini (`gemini-3.6-flash`)
      - OPENROUTER_API_KEY set -> native video+audio Omni (+ optional Groq Whisper)
      - GROQ_API_KEY only      -> Groq Whisper exact Hindi/English words + USIE local timeline/prosody
      - No key set             -> returns structured `needs_api_key: true` prompt (never crashes!)
    """
    ov = engine.get_overview(session_id)
    dur_ms = int(ov["media"]["duration_ms"] or 0)
    s_ms = max(0, int(start_ms))
    e_ms = int(end_ms) if end_ms is not None else dur_ms
    if dur_ms > 0:
        e_ms = min(e_ms, dur_ms)
    if e_ms <= s_ms:
        raise ValueError(f"Invalid window for understand_media: {s_ms}..{e_ms} ms")

    chosen_provider = provider
    adapter = adapter_override
    groq: Optional[GroqWhisperAdapter] = None
    if adapter is None:
        if provider == "auto":
            if os.environ.get("GEMINI_API_KEY"):
                chosen_provider = "gemini"
            elif os.environ.get("OPENROUTER_API_KEY"):
                chosen_provider = "openrouter"
            elif get_groq_api_keys():
                chosen_provider = "groq"
            elif get_custom_api_config()["base_url"] and get_custom_api_config()["api_key"]:
                chosen_provider = "custom"
            else:
                return {
                    "ok": False,
                    "needs_api_key": True,
                    "brain_ready": False,
                    "session_id": session_id,
                    "prompt_user": (
                        "USIE needs a FREE API key (never paste keys in chat!): "
                        "`usie auth setup-groq` (up to 4 free Groq keys with auto-fallback) OR "
                        "`usie auth set gemini` (all-in-one, free at https://aistudio.google.com) OR "
                        "`usie auth set custom` (bring your own platform URL + API key) OR "
                        "`usie auth set openrouter`. Or use zero-key `watch_visual_atlas` visual Atlas mode."
                    ),
                    "free_options": [
                        {"provider": "groq", "capabilities": "exact Hindi/English words (4-key auto-fallback) + visual Atlas", "command": "usie auth setup-groq", "url": "https://console.groq.com"},
                        {"provider": "gemini", "capabilities": "characters + exact words + emotion/sarcasm", "command": "usie auth set gemini", "url": "https://aistudio.google.com"},
                        {"provider": "custom", "capabilities": "bring any custom platform URL + API key", "command": "usie auth set custom", "url": None},
                        {"provider": "openrouter", "capabilities": "free Omni video+audio models", "command": "usie auth set openrouter", "url": "https://openrouter.ai/keys"},
                    ],
                    "local_fallback_available": True,
                }
        if chosen_provider == "gemini":
            adapter = GeminiAdapter(model=model or "gemini-3.5-flash-lite")
        elif chosen_provider == "openrouter":
            adapter = OpenRouterAdapter(model=model or "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")
            if get_groq_api_keys():
                groq = GroqWhisperAdapter()
        elif chosen_provider == "custom":
            adapter = CustomEndpointAdapter(model=model)
            if get_groq_api_keys():
                groq = GroqWhisperAdapter()
        elif chosen_provider == "groq":
            groq = GroqWhisperAdapter(model=model or "whisper-large-v3-turbo")
        else:
            raise ValueError(f"Unsupported provider for understand_media: {chosen_provider}")

    # Chunk across [s_ms, e_ms]. max_chunks <= 0 covers the FULL video (safety cap 30 chunks).
    step = max(5000, min(int(chunk_ms), 60_000))
    limit_chunks = 30 if int(max_chunks) <= 0 else int(max_chunks)
    windows: list[tuple[int, int]] = []
    cur = s_ms
    while cur < e_ms and len(windows) < limit_chunks:
        nxt = min(e_ms, cur + step)
        windows.append((cur, nxt))
        cur = nxt

    # Groq-only fast path: exact Hindi/English transcript fused with USIE local prosody/timeline.
    if chosen_provider == "groq" and adapter is None:
        assert groq is not None
        scenes: list[dict] = []
        transcripts: list[str] = []
        lims: list[str] = ["visual_character_id_unavailable_without_gemini_or_openrouter"]
        for w0, w1 in windows:
            text = ""
            if ov["media"]["has_audio"]:
                wav = engine.get_media_clip(session_id, w0, w1, mode="audio", fmt="wav", max_bytes=1_800_000)
                tr = groq.transcribe_wav(wav, language=language)
                text = str(tr.get("text") or "").strip()
            else:
                lims.append("no_audio")
            aff = engine.get_audio_affect(session_id, start_ms=w0, end_ms=w1).get("affect", {})
            scene = {
                "window_ms": [w0, w1],
                "spoken_text": text,
                "affect_cues": aff,
                "characters_and_objects": [],
                "uncertainties": ["groq_whisper_is_audio_only_no_visual_object_recognition"],
            }
            scenes.append(scene)
            if text:
                transcripts.append(f"[{w0/1000:.1f}s-{w1/1000:.1f}s] {text}")
            if record and text:
                engine.record_observation(
                    session_id=session_id,
                    start_ms=w0,
                    end_ms=w1,
                    observation=f"Words (Groq Whisper): {text[:1200]}",
                    source="ai",
                    confidence=0.85,
                    tags=["understand", "provider:groq", f"model:{groq.model}"],
                )
        if e_ms > windows[-1][1]:
            lims.append(f"capped_to_first_{len(windows)}_chunks_of_{step}ms_up_to_{windows[-1][1]}ms")
        return {
            "ok": True,
            "session_id": session_id,
            "provider": "groq",
            "model": groq.model,
            "windows_analyzed": len(windows),
            "transcript": "\n".join(transcripts),
            "scenes": scenes,
            "limitations": list(dict.fromkeys(lims)),
        }

    scene_results: list[dict] = []
    all_transcripts: list[str] = []
    raw_answers: list[str] = []
    used_limitations: list[str] = []

    for w0, w1 in windows:
        whisper_text = ""
        if groq is not None and ov["media"]["has_audio"]:
            try:
                wav = engine.get_media_clip(session_id, w0, w1, mode="audio", fmt="wav", max_bytes=1_800_000)
                tr = groq.transcribe_wav(wav, language=language)
                whisper_text = str(tr.get("text") or "").strip()
            except Exception as exc:
                used_limitations.append(f"groq_asr_skipped:{type(exc).__name__}")

        prompt = (
            "Analyze the attached video/audio clip together with the USIE measured prosody/timeline data. "
            "Combine (1) visuals (characters, objects, actions, on-screen text), (2) exact spoken words "
            "(Hindi/English/code-switched), and (3) USIE acoustic prosody (pitch, energy, pauses, BGM overlap) "
            "to infer likely emotion, humor, or sarcasm carefully (state confidence and uncertainty honestly!). "
            "Respond with STRICT JSON only using this schema:\n"
            "{\n"
            f'  "window_ms": [{w0}, {w1}],\n'
            '  "summary": "short 1-2 sentence summary",\n'
            '  "characters_and_objects": ["list of visible characters/objects/settings"],\n'
            '  "actions": ["key timestamped actions"],\n'
            '  "spoken_text": "exact words spoken in original language (empty if none)",\n'
            '  "language": "hi|en|hi-en|none|other",\n'
            '  "emotion_and_sarcasm": {\n'
            '    "label": "calm|excited|angry|sad|tense|humorous|sarcastic|neutral|mixed|uncertain",\n'
            '    "is_sarcastic_likely": false,\n'
            '    "confidence": 0.0,\n'
            '    "evidence": "tie visual + spoken words + USIE vocal tone cues together"\n'
            '  },\n'
            '  "uncertainties": ["anything unclear or unverified"]\n'
            "}"
        )
        if whisper_text:
            prompt += f"\n\nVERIFIED WHISPER ASR TRANSCRIPT FOR THIS WINDOW:\n{whisper_text}"

        pack = build_perception_pack(
            engine,
            session_id=session_id,
            question=prompt,
            capabilities=getattr(adapter, "capabilities", ["text", "image", "audio", "video"]),
            start_ms=w0,
            end_ms=w1,
            max_bins=16,
            max_events=20,
            max_dim=360,
            max_bytes=4_000_000,
            clip_fps=clip_fps,
            max_clip_ms=step,
            include_prior_observations=False,
        )
        resp = adapter.ask(pack)
        ans = str(resp.get("answer") or "").strip()
        raw_answers.append(ans)
        used_limitations.extend(resp.get("limitations") or [])
        parsed = _extract_json_block(ans)
        if parsed is None:
            parsed = {
                "window_ms": [w0, w1],
                "summary": ans[:400],
                "spoken_text": whisper_text,
                "raw_unparsed": True,
            }
        elif whisper_text and not parsed.get("spoken_text"):
            parsed["spoken_text"] = whisper_text
        scene_results.append(parsed)
        if parsed.get("spoken_text"):
            all_transcripts.append(f"[{w0/1000:.1f}s-{w1/1000:.1f}s] {parsed['spoken_text']}")

        if record:
            emo = (parsed.get("emotion_and_sarcasm") or {}) if isinstance(parsed.get("emotion_and_sarcasm"), dict) else {}
            obs_parts = [f"Scene: {parsed.get('summary', '')[:300]}"]
            if parsed.get("characters_and_objects"):
                obs_parts.append("Entities: " + ", ".join(str(x) for x in parsed["characters_and_objects"][:8]))
            if parsed.get("spoken_text"):
                obs_parts.append(f"Words: {str(parsed['spoken_text'])[:350]}")
            if emo.get("label"):
                obs_parts.append(
                    f"Tone/Emotion: {emo['label']} (sarcasm={emo.get('is_sarcastic_likely', False)}, conf={emo.get('confidence', 0.0)})"
                )
            engine.record_observation(
                session_id=session_id,
                start_ms=w0,
                end_ms=w1,
                observation=" | ".join(obs_parts),
                source="ai",
                confidence=float(emo.get("confidence", 0.65) or 0.65),
                tags=["understand", f"provider:{chosen_provider}", f"model:{getattr(adapter, 'model', 'unknown')}"],
            )

    if e_ms > windows[-1][1]:
        used_limitations.append(f"capped_to_first_{len(windows)}_chunks_of_{step}ms_up_to_{windows[-1][1]}ms")

    return {
        "session_id": session_id,
        "provider": chosen_provider,
        "model": getattr(adapter, "model", "unknown"),
        "windows_analyzed": len(windows),
        "transcript": "\n".join(all_transcripts),
        "scenes": scene_results,
        "limitations": list(dict.fromkeys(used_limitations)),
    }
