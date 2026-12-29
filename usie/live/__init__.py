"""USIE v0.5.0 Live streaming subsystem: zero-download ingestion, YouTube resolver,
FFT phase-correlation smart change-gate, bounded audio/caption ring buffers,
and optional Gemini Live BidiGenerateContent WebSocket client.
"""
from .gate import GateConfig, GateDecision, SmartChangeGate
from .session import LiveGeminiClient, LiveStreamResult, run_live_session
from .sources import CaptionRingBuffer, StreamTarget, resolve_stream_source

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
]
