"""Zero-download live stream session: FFmpeg dual-pipe + SmartChangeGate + bounded rings
+ optional Gemini Live BidiGenerateContent WebSocket client (via aiohttp).

Guarantees:
  - ZERO downloaded media files and ZERO extracted JPG/PNG frame files on disk.
  - Bounded 15 s audio/caption rings + latest-frame-wins queue (backpressure drops stale frames).
  - HTTP/HLS reconnect flags + RTSP TCP + PTS stalled watchdog.
  - Process-group termination (SIGTERM -> timeout -> SIGKILL -> wait) = zero zombies on Termux.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Deque, Optional

import numpy as np

from .gate import GateConfig, SmartChangeGate
from .sources import CaptionRingBuffer, StreamTarget, fetch_youtube_captions

_PTS_RE = re.compile(r"pts_time:(-?[0-9]+(?:\.[0-9]+)?)")


def _terminate_pg(proc: subprocess.Popen, grace_s: float = 1.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except OSError:
            return
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.05)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        c = stream.read(n - len(buf))
        if not c:
            break
        buf.extend(c)
    return bytes(buf)


def _ffmpeg_header_args(url: str, headers: dict[str, str]) -> list[str]:
    low = url.lower()
    if not headers or not low.startswith(("http://", "https://")):
        return []
    lines = []
    for k, v in headers.items():
        ks = str(k).replace("\r", "").replace("\n", "").strip()
        vs = str(v).replace("\r", "").replace("\n", "").strip()
        if ks and vs:
            lines.append(f"{ks}: {vs}")
    if not lines:
        return []
    return ["-headers", "\r\n".join(lines) + "\r\n"]


def _net_input_flags(url: str, is_live: bool, headers: dict[str, str]) -> list[str]:
    low = url.lower()
    out: list[str] = []
    if is_live:
        out += ["-fflags", "nobuffer", "-flags", "low_delay"]
    if low.startswith(("http://", "https://")):
        out += [
            "-reconnect", "1",
            "-reconnect_streamed", "1",
            "-reconnect_on_network_error", "1",
            "-reconnect_delay_max", "5",
        ]
        out += _ffmpeg_header_args(url, headers)
    elif low.startswith("rtsp://"):
        out += ["-rtsp_transport", "tcp"]
    return out


def build_live_ffmpeg_cmd(
    target: StreamTarget,
    out_w: int = 160,
    out_h: int = 90,
    fps: float = 5.0,
    audio_sr: int = 16000,
    audio_fd: Optional[int] = None,
    has_audio: bool = True,
) -> list[str]:
    """Build low-latency FFmpeg live command with reconnect, headers, split DASH & TCP guardrails."""
    url = target.stream_url or ""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-threads", "2"]
    cmd += _net_input_flags(url, is_live=target.is_live, headers=target.http_headers)
    cmd += ["-i", url]
    split_audio = bool(target.audio_url)
    if split_audio and has_audio and audio_fd is not None:
        cmd += _net_input_flags(target.audio_url or "", is_live=target.is_live, headers=target.http_headers)
        cmd += ["-i", target.audio_url or ""]
    cmd += [
        "-map", "0:v:0",
        "-vf", f"fps={fps:.2f},scale={out_w}:{out_h},showinfo",
        "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    if has_audio and audio_fd is not None:
        amap = "1:a:0" if split_audio else "0:a:0?"
        cmd += [
            "-map", amap, "-vn",
            "-ac", "1", "-ar", str(audio_sr),
            "-f", "f32le", f"pipe:{audio_fd}",
        ]
    return cmd


def capture_stream_clip_memory(
    target: StreamTarget,
    duration_s: float = 60.0,
    start_s: float = 0.0,
    max_dim: int = 360,
    fps: float = 2.0,
    max_bytes: int = 4_000_000,
    timeout_s: float = 65.0,
):
    """Capture a bounded continuous fMP4 AV clip straight from ANY live/VOD stream URL into RAM.

    ZERO downloaded media files and ZERO extracted JPG/PNG frames on disk.
    Uses `-ar 44100` for AAC on Android/Termux FFmpeg 9.1 (avoids 16 kHz silence hang).
    """
    import hashlib
    from ..core.streamer import ClipPayload

    if not target.stream_url:
        raise ValueError("No playable stream_url available to capture clip.")
    dur = max(2.0, min(float(duration_s), 60.0))
    offset = max(0.0, float(start_s)) if not target.is_live else 0.0
    use_audio = bool(target.has_audio)
    if target.source_type == "local_file" and use_audio:
        use_audio = _probe_local_has_audio(target.stream_url)
    split_audio = bool(target.audio_url) and use_audio

    def _run_once(with_audio: bool) -> subprocess.CompletedProcess:
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "2"]
        cmd += _net_input_flags(target.stream_url or "", is_live=target.is_live, headers=target.http_headers)
        if offset > 0.0:
            cmd += ["-ss", f"{offset:.3f}"]
        cmd += ["-i", target.stream_url or ""]
        if split_audio and with_audio:
            cmd += _net_input_flags(target.audio_url or "", is_live=target.is_live, headers=target.http_headers)
            if offset > 0.0:
                cmd += ["-ss", f"{offset:.3f}"]
            cmd += ["-i", target.audio_url or ""]
        cmd += ["-t", f"{dur:.2f}", "-map", "0:v:0"]
        if with_audio:
            cmd += ["-map", "1:a:0" if split_audio else "0:a:0?"]
        else:
            cmd += ["-an"]
        cmd += [
            "-vf", f"fps={fps:.2f},scale='if(gte(iw,ih),min({max_dim},iw),-2)':'if(gte(iw,ih),-2,min({max_dim},ih))'",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "32", "-pix_fmt", "yuv420p",
        ]
        if with_audio:
            cmd += ["-c:a", "aac", "-b:a", "48k", "-ac", "1", "-ar", "44100"]
        cmd += ["-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1"]
        return subprocess.run(cmd, capture_output=True, timeout=timeout_s)

    r = _run_once(use_audio)
    if (r.returncode != 0 or not r.stdout) and use_audio:
        r = _run_once(False)
        use_audio = False
    if r.returncode != 0 or not r.stdout:
        err = (r.stderr or b"").decode("utf-8", "ignore")[-240:]
        raise RuntimeError(f"Failed to capture in-memory stream clip: {err}")

    data = r.stdout
    return ClipPayload(
        data=data,
        fmt="mp4",
        mime_type="video/mp4",
        mode="av" if use_audio else "video",
        start_ms=int(round(offset * 1000)),
        end_ms=int(round((offset + dur) * 1000)),
        duration_ms=int(round(dur * 1000)),
        sha256=hashlib.sha256(data).hexdigest(),
        fps=fps,
        compressed_downscaled=True,
        exceeds_budget=len(data) > max_bytes,
        notes=["zero_disk_live_fmp4_capture"] + ([] if use_audio else ["video_only"]),
    )


class LiveGeminiClient:
    """Minimal BidiGenerateContent WebSocket client using aiohttp (zero extra deps).

    Streams 16 kHz mono PCM16LE in 100 ms chunks, keeps alive with 20 s WebSocket heartbeat,
    waits for `setupComplete`, and handles GoAway / 429 / 503 cleanly.
    """

    WS_URL = (
        "wss://generativelanguage.googleapis.com/ws/"
        "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "models/gemini-live-1",
        system_prompt: str = "Observe this live video/audio stream concisely. State key actions, words, and tone shifts.",
    ) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY required for Gemini Live WebSocket.")
        self.api_key = key
        self.model = model
        self.system_prompt = system_prompt

    def build_setup_message(self) -> dict[str, Any]:
        return {
            "setup": {
                "model": self.model,
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                },
                "outputAudioTranscription": {},
                "systemInstruction": {"parts": [{"text": self.system_prompt}]},
            }
        }

    def build_audio_chunk_message(self, pcm_f32: np.ndarray, sr: int = 16000) -> dict[str, Any]:
        pcm16 = (np.clip(pcm_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
        b64 = base64.b64encode(pcm16.tobytes()).decode("ascii")
        return {
            "realtimeInput": {
                "mediaChunks": [{"mimeType": f"audio/pcm;rate={sr}", "data": b64}],
            }
        }

    async def probe_and_stream(
        self,
        pcm_chunks: list[np.ndarray],
        timeout_s: float = 12.0,
    ) -> dict[str, Any]:
        """Connect, await setupComplete, send bounded 100 ms PCM chunks, collect replies/GoAway."""
        import aiohttp

        url = f"{self.WS_URL}?key={self.api_key}"
        transcripts: list[str] = []
        notes: list[str] = []
        setup_ok = False
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(url, heartbeat=20, timeout=timeout_s) as ws:
                    await ws.send_json(self.build_setup_message())
                    # Wait for setupComplete (Gemini Live sends JSON in BINARY or TEXT frames).
                    setup_msg = await asyncio.wait_for(ws.receive(), timeout=timeout_s)
                    if setup_msg.type in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                        raw_txt = (
                            setup_msg.data.decode("utf-8", "ignore")
                            if isinstance(setup_msg.data, (bytes, bytearray))
                            else str(setup_msg.data)
                        )
                        body = json.loads(raw_txt)
                        if "setupComplete" in body:
                            setup_ok = True
                        else:
                            notes.append(f"unexpected_setup_reply:{list(body.keys())}")
                    elif setup_msg.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSING,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        detail = str(setup_msg.extra or "").replace(self.api_key, "<REDACTED>")[:180]
                        return {
                            "ok": False,
                            "setup_complete": False,
                            "fallback": "gated_generate_content",
                            "notes": [f"ws_closed_during_setup:{setup_msg.type.name}:{setup_msg.data}:{detail}"],
                        }

                    if not setup_ok:
                        return {"ok": False, "setup_complete": False, "fallback": "gated_generate_content", "notes": notes}

                    for ch in pcm_chunks:
                        await ws.send_json(self.build_audio_chunk_message(ch))
                    await ws.send_json({"realtimeInput": {"audioStreamEnd": True}})

                    end_t = time.monotonic() + min(timeout_s, 6.0)
                    while time.monotonic() < end_t:
                        try:
                            msg = await asyncio.wait_for(ws.receive(), timeout=1.5)
                        except asyncio.TimeoutError:
                            break
                        if msg.type in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                            raw_txt = (
                                msg.data.decode("utf-8", "ignore")
                                if isinstance(msg.data, (bytes, bytearray))
                                else str(msg.data)
                            )
                            data = json.loads(raw_txt)
                            if "goAway" in data:
                                notes.append("server_go_away")
                                break
                            sc = data.get("serverContent") or {}
                            tr = (sc.get("outputTranscription") or {}).get("text")
                            if tr:
                                transcripts.append(tr)
                            if sc.get("turnComplete"):
                                break
                        elif msg.type in (
                            aiohttp.WSMsgType.CLOSE,
                            aiohttp.WSMsgType.CLOSING,
                            aiohttp.WSMsgType.CLOSED,
                            aiohttp.WSMsgType.ERROR,
                        ):
                            detail = str(msg.extra or "").replace(self.api_key, "<REDACTED>")[:120]
                            notes.append(f"ws_closed:{msg.type.name}:{msg.data}:{detail}")
                            break
            return {
                "ok": setup_ok,
                "setup_complete": setup_ok,
                "model": self.model,
                "transcripts": transcripts,
                "notes": notes,
            }
        except Exception as exc:
            return {
                "ok": False,
                "setup_complete": False,
                "fallback": "gated_generate_content",
                "error": f"{type(exc).__name__}: {str(exc).replace(self.api_key, '<REDACTED>')[:200]}",
                "notes": notes,
            }


@dataclass
class LiveStreamResult:
    source: dict
    duration_s: float
    events: list[dict]
    gate_stats: dict
    captions_merged: str
    warnings: list[str] = field(default_factory=list)
    ai_notes: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "duration_s": round(self.duration_s, 2),
            "trigger_count": len(self.events),
            "events": self.events,
            "gate_stats": self.gate_stats,
            "captions_merged": self.captions_merged[:1500],
            "ai_notes": self.ai_notes,
            "warnings": self.warnings,
            "zero_disk_frames": True,
        }


def _probe_local_has_audio(path: str) -> bool:
    """Fast local audio-stream presence check so video-only files skip pipe:N."""
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return r.returncode == 0 and bool(r.stdout.strip())
    except Exception:
        return True


def run_live_session(
    target: StreamTarget,
    max_seconds: float = 30.0,
    fps: float = 5.0,
    out_w: int = 160,
    out_h: int = 90,
    audio_sr: int = 16000,
    gate_config: Optional[GateConfig] = None,
    stall_timeout_s: float = 8.0,
    on_trigger: Optional[Callable[[dict], Optional[dict]]] = None,
    max_triggers: int = 25,
    _allow_audio_retry: bool = True,
) -> LiveStreamResult:
    """Stream video + audio + captions continuously in memory with SmartChangeGate.

    Never writes downloaded media or extracted JPG/PNG frame files to disk.
    """
    warnings: list[str] = list(target.notes)
    cap_ring = CaptionRingBuffer(window_ms=15_000)
    yt_captions: list[dict] = []
    if target.caption_url:
        yt_captions = fetch_youtube_captions(target.caption_url)
        if not yt_captions:
            warnings.append("youtube_caption_fetch_empty")

    # Captions-only fallback when YouTube VOD has no public HLS stream and no yt-dlp.
    if not target.stream_url:
        events: list[dict] = []
        for cap in yt_captions[:max_triggers]:
            if cap["start_ms"] > max_seconds * 1000:
                break
            delta = cap_ring.push(cap["start_ms"], cap["text"])
            if delta:
                events.append({
                    "pts_ms": cap["start_ms"],
                    "reasons": ["caption_delta"],
                    "caption_delta": delta,
                    "mode": "captions_only_no_stream_url",
                })
        return LiveStreamResult(
            source=target.to_dict(),
            duration_s=0.0,
            events=events,
            gate_stats={"frames_seen": 0, "triggers_fired": len(events), "pan_frames_suppressed": 0, "calls_saved_ratio": 0.0},
            captions_merged=cap_ring.recent_text(int(max_seconds * 1000)),
            warnings=warnings,
        )

    if target.source_type == "local_file" and target.has_audio:
        if not _probe_local_has_audio(target.stream_url):
            target = replace(target, has_audio=False)

    gate = SmartChangeGate(config=gate_config)
    r_aud, w_aud = os.pipe()
    cmd = build_live_ffmpeg_cmd(
        target, out_w=out_w, out_h=out_h, fps=fps, audio_sr=audio_sr, audio_fd=w_aud if target.has_audio else None, has_audio=target.has_audio
    )
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")

    pass_fds = (w_aud,) if target.has_audio else ()
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            pass_fds=pass_fds,
            env=env,
            start_new_session=True,
        )
    except Exception:
        os.close(r_aud)
        os.close(w_aud)
        raise
    os.close(w_aud)

    pts_cond = threading.Condition()
    pts_q: Deque[float] = deque(maxlen=64)
    stderr_done = threading.Event()
    err_tail: Deque[str] = deque(maxlen=25)

    # Latest-frame-wins bounded slot for live streams (drops stale frames under backpressure);
    # bounded 16-frame deque for non-live inputs so fast-EOF streams aren't lost before consumption.
    frame_lock = threading.Lock()
    frame_q: Deque[tuple[int, np.ndarray]] = deque(maxlen=1 if target.is_live else 32)
    frame_dropped = [0]
    audio_lock = threading.Lock()
    latest_rms: list[Optional[float]] = [None]
    audio_ring: Deque[np.ndarray] = deque(maxlen=150)  # 150 * 100ms = 15 s bounded PCM ring
    stop_ev = threading.Event()
    eof_ev = threading.Event()
    last_pts_wall = [time.monotonic()]
    last_pts_ms = [0]

    def drain_stderr() -> None:
        try:
            assert proc.stderr is not None
            for raw in proc.stderr:
                line = raw.decode("utf-8", "ignore").rstrip()
                if "Parsed_showinfo" in line:
                    m = _PTS_RE.search(line)
                    if m:
                        with pts_cond:
                            pts_q.append(float(m.group(1)))
                            pts_cond.notify()
                elif line:
                    err_tail.append(line)
        finally:
            stderr_done.set()
            with pts_cond:
                pts_cond.notify_all()

    def read_video() -> None:
        assert proc.stdout is not None
        fbytes = out_w * out_h * 3
        idx = 0
        try:
            while not stop_ev.is_set():
                raw = _read_exact(proc.stdout, fbytes)
                if len(raw) < fbytes:
                    return
                with pts_cond:
                    if not pts_q and not stderr_done.is_set():
                        pts_cond.wait(timeout=0.3)
                    pts_s = pts_q.popleft() if pts_q else (idx / max(fps, 1.0))
                pts_ms = max(0, int(round(pts_s * 1000.0)))
                last_pts_wall[0] = time.monotonic()
                last_pts_ms[0] = pts_ms
                arr = np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
                with frame_lock:
                    if len(frame_q) == frame_q.maxlen:
                        frame_dropped[0] += 1
                    frame_q.append((pts_ms, arr))
                idx += 1
        finally:
            eof_ev.set()

    def read_audio() -> None:
        chunk_samples = int(round(audio_sr * 0.1))  # 100 ms chunks = 1600 samples
        chunk_bytes = chunk_samples * 4
        carry = b""
        with os.fdopen(r_aud, "rb") as f:
            while not stop_ev.is_set():
                chunk = f.read(chunk_bytes)
                if not chunk:
                    return
                data = carry + chunk
                aligned = (len(data) // 4) * 4
                carry = data[aligned:]
                if aligned == 0:
                    continue
                pcm = np.frombuffer(data[:aligned], dtype=np.float32).copy()
                rms = float(20.0 * np.log10(float(np.sqrt(np.mean(pcm * pcm))) + 1e-12))
                with audio_lock:
                    latest_rms[0] = rms
                    audio_ring.append(pcm)

    tv = threading.Thread(target=read_video, daemon=True, name="usie-live-v")
    ta = threading.Thread(target=read_audio, daemon=True, name="usie-live-a")
    te = threading.Thread(target=drain_stderr, daemon=True, name="usie-live-err")
    for t in (te, tv, ta):
        t.start()

    events: list[dict] = []
    ai_notes: list[dict] = []
    cap_idx = 0
    t0 = time.monotonic()

    try:
        while time.monotonic() - t0 < max_seconds:
            with frame_lock:
                item = frame_q.popleft() if frame_q else None
            if item is None:
                if eof_ev.is_set():
                    break
                if time.monotonic() - last_pts_wall[0] > stall_timeout_s:
                    warnings.append("pts_stalled_watchdog_stopped_stream")
                    break
                time.sleep(0.02)
                continue
            pts_ms, frame = item

            # Drain newly active YouTube timedtext captions up to current media PTS.
            cap_delta = ""
            while cap_idx < len(yt_captions) and yt_captions[cap_idx]["start_ms"] <= pts_ms:
                d = cap_ring.push(yt_captions[cap_idx]["start_ms"], yt_captions[cap_idx]["text"])
                if d:
                    cap_delta = (cap_delta + " " + d).strip()
                cap_idx += 1

            with audio_lock:
                rms_now = latest_rms[0]

            dec = gate.evaluate(pts_ms, frame, audio_rms_db=rms_now, caption_delta=cap_delta)
            if dec.fire and len(events) < max_triggers:
                ev = dec.to_dict()
                ev["recent_captions"] = cap_ring.recent_text(pts_ms)
                events.append(ev)
                if on_trigger is not None:
                    try:
                        note = on_trigger(ev)
                        if note:
                            ai_notes.append(note)
                    except Exception as exc:
                        warnings.append(f"on_trigger_error:{type(exc).__name__}")
    finally:
        stop_ev.set()
        _terminate_pg(proc)
        for t in (tv, ta, te):
            t.join(timeout=1.5)
        for s in (proc.stdout, proc.stderr):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass

    elapsed = time.monotonic() - t0
    err_all = " | ".join(list(err_tail))
    err_joined = " | ".join(list(err_tail)[-5:])
    if (
        _allow_audio_retry
        and target.has_audio
        and gate.frames_seen == 0
        and "does not contain any stream" in err_all
    ):
        return run_live_session(
            replace(target, has_audio=False),
            max_seconds=max_seconds,
            fps=fps,
            out_w=out_w,
            out_h=out_h,
            audio_sr=audio_sr,
            gate_config=gate_config,
            stall_timeout_s=stall_timeout_s,
            on_trigger=on_trigger,
            max_triggers=max_triggers,
            _allow_audio_retry=False,
        )
    if frame_dropped[0] > 0:
        warnings.append(f"backpressure_dropped_stale_frames:{frame_dropped[0]}")
    if gate.frames_seen == 0 and err_joined:
        if "403 Forbidden" in err_all:
            if target.source_type == "youtube_live":
                warnings.append("youtube_cdn_403_forbidden_requires_yt_dlp")
            else:
                warnings.append("http_403_forbidden")
        warnings.append("ffmpeg_err:" + err_joined[:250])
    elif proc.returncode not in (0, None, -15, -9, 255) and not events:
        warnings.append("ffmpeg_err:" + err_joined[:250])

    return LiveStreamResult(
        source=target.to_dict(),
        duration_s=elapsed,
        events=events,
        gate_stats=gate.stats(duration_ms=max(last_pts_ms[0], int(elapsed * 1000))),
        captions_merged=cap_ring.recent_text(last_pts_ms[0] + 1000),
        warnings=warnings,
        ai_notes=ai_notes,
    )
