"""USIE v0.8.0 universal & live streaming subsystem:
  - One-install universal extractor (`yt-dlp` bundled + pure-Python YouTube fallback)
  - Supports YouTube Live/VOD/Shorts, Instagram public, direct HLS/RTSP/RTMP, & WhatsApp/local files
  - FFT phase-correlation SmartChangeGate + bounded audio/caption ring buffers
  - Zero-disk in-memory fMP4 stream capture + AI understanding (`watch_any_video`)
  - Visual Atlas Mode (`watch_visual_atlas`): in-memory full-timeline Atlas image + 4-key Groq Whisper
  - Optional Gemini Live BidiGenerateContent WebSocket client
"""
from .atlas import build_delta_atlas_memory, show_media_to_agent, watch_visual_atlas
from .captions import format_srt, format_txt, format_vtt, generate_captions
from .gate import GateConfig, GateDecision, SmartChangeGate
from .session import (
    LiveGeminiClient,
    LiveStreamResult,
    capture_stream_clip_memory,
    run_live_session,
)
from .sources import CaptionRingBuffer, StreamTarget, resolve_stream_source
from .universal import watch_any_video

__all__ = [
    "GateConfig",
    "GateDecision",
    "SmartChangeGate",
    "CaptionRingBuffer",
    "StreamTarget",
    "resolve_stream_source",
    "LiveGeminiClient",
    "LiveStreamResult",
    "run_live_session",
    "capture_stream_clip_memory",
    "watch_any_video",
    "build_delta_atlas_memory",
    "watch_visual_atlas",
    "show_media_to_agent",
    "generate_captions",
    "format_srt",
    "format_vtt",
    "format_txt",
]
