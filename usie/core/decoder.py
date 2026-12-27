"""Single-decode dual-pipe FFmpeg streaming engine (ZERO disk frame extraction).

One FFmpeg child process decodes the input media once and pushes:
  - Raw RGB24 frames (bounded memory, discarded immediately after analysis) on pipe:1
  - Raw mono float32 PCM audio (16 kHz) on an inherited extra pipe FD via pass_fds
  - Frame presentation timestamps (PTS) via `-vf showinfo` on stderr

A dedicated stderr drainer thread always consumes stderr into a bounded ring so
FFmpeg can never deadlock on the 64 KB pipe buffer. Process groups are cleaned
up cleanly on errors, cancellation, EOF, or shutdown.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional

import numpy as np

from .config import Profile, compute_analysis_dims
from .probe import MediaInfo

_PTS_RE = re.compile(r"pts_time:(-?[0-9]+(?:\.[0-9]+)?)")


@dataclass
class DecodeStats:
    video_frames: int = 0
    audio_samples: int = 0
    out_width: int = 0
    out_height: int = 0
    effective_fps: float = 0.0
    elapsed_ms: int = 0
    first_video_ms: Optional[int] = None
    first_audio_ms: Optional[int] = None
    pts_parsed: int = 0
    pts_fallback: int = 0
    used_single_decode_dual_pipe: bool = False
    warnings: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.warnings is None:
            self.warnings = []

    def to_dict(self) -> dict:
        return {
            "video_frames": self.video_frames,
            "audio_samples": self.audio_samples,
            "out_width": self.out_width,
            "out_height": self.out_height,
            "effective_fps": round(self.effective_fps, 2),
            "elapsed_ms": self.elapsed_ms,
            "first_video_ms": self.first_video_ms,
            "first_audio_ms": self.first_audio_ms,
            "pts_parsed": self.pts_parsed,
            "pts_fallback": self.pts_fallback,
            "used_single_decode_dual_pipe": self.used_single_decode_dual_pipe,
            "warnings": self.warnings,
        }


def _read_exact(stream, n: int) -> bytes:
    """Read exactly n bytes from a binary pipe unless EOF is reached."""
    if n <= 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _terminate_proc_group(proc: subprocess.Popen, grace_s: float = 1.0) -> None:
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


def stream_decode(
    info: MediaInfo,
    profile: Profile,
    start_ms: int = 0,
    end_ms: Optional[int] = None,
    include_video: bool = True,
    include_audio: bool = True,
    on_video_frame: Optional[Callable[[int, np.ndarray], None]] = None,
    on_audio_chunk: Optional[Callable[[int, np.ndarray], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> DecodeStats:
    """Run one FFmpeg decode process streaming video frames and/or PCM chunks in memory.

    Never creates image or audio files on disk.
    """
    want_v = bool(include_video and info.has_video and on_video_frame is not None)
    want_a = bool(include_audio and info.has_audio and on_audio_chunk is not None)
    if not want_v and not want_a:
        return DecodeStats()

    start_ms = max(0, int(start_ms))
    if end_ms is not None:
        end_ms = max(start_ms, int(end_ms))
        if info.duration_ms > 0:
            end_ms = min(end_ms, info.duration_ms)
    elif info.duration_ms > 0:
        end_ms = info.duration_ms

    duration_s: Optional[float] = None
    if end_ms is not None and end_ms > start_ms:
        duration_s = (end_ms - start_ms) / 1000.0
    elif start_ms > 0 and info.duration_ms > 0 and start_ms >= info.duration_ms:
        return DecodeStats(warnings=["start_ms_at_or_beyond_duration"])

    out_w, out_h = (0, 0)
    eff_fps = 0.0
    if want_v:
        out_w, out_h = compute_analysis_dims(info.display_width, info.display_height, profile.max_dim)
        if out_w <= 0 or out_h <= 0:
            want_v = False
        else:
            if profile.target_fps is not None:
                eff_fps = profile.target_fps
            else:
                src_fps = info.fps if 0 < info.fps <= 240 else profile.max_fps
                eff_fps = min(src_fps, profile.max_fps)

    stats = DecodeStats(
        out_width=out_w,
        out_height=out_h,
        effective_fps=eff_fps,
        used_single_decode_dual_pipe=(want_v and want_a),
    )

    cmd: list[str] = [
        "ffmpeg", "-nostdin", "-hide_banner",
        "-loglevel", "info" if want_v else "error",
        "-threads", str(max(1, profile.ffmpeg_threads)),
    ]

    # Hybrid seek: fast input seek up to 2s before target, then accurate post-input trim.
    seek_origin_s = start_ms / 1000.0
    if start_ms > 2000:
        coarse_s = max(0.0, seek_origin_s - 2.0)
        fine_s = seek_origin_s - coarse_s
        cmd += ["-ss", f"{coarse_s:.3f}", "-i", info.path, "-ss", f"{fine_s:.3f}"]
    elif start_ms > 0:
        cmd += ["-i", info.path, "-ss", f"{seek_origin_s:.3f}"]
    else:
        cmd += ["-i", info.path]

    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.3f}"]

    r_aud = w_aud = -1
    pass_fds: tuple[int, ...] = ()

    if want_v:
        vf_parts: list[str] = []
        if profile.target_fps is not None:
            vf_parts.append(f"fps={eff_fps:.4f}")
        elif info.fps > profile.max_fps:
            vf_parts.append(f"fps={profile.max_fps:.4f}")
        vf_parts.append(f"scale={out_w}:{out_h}")
        vf_parts.append("showinfo")
        cmd += ["-map", "0:v:0", "-vf", ",".join(vf_parts)]
        if profile.target_fps is None and info.fps <= profile.max_fps:
            cmd += ["-fps_mode", "passthrough"]
        cmd += ["-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]

    if want_a:
        if want_v:
            r_aud, w_aud = os.pipe()
            pass_fds = (w_aud,)
            audio_dest = f"pipe:{w_aud}"
        else:
            audio_dest = "pipe:1"
        cmd += [
            "-map", "0:a:0", "-vn",
            "-ac", "1", "-ar", str(profile.audio_sr),
            "-f", "f32le", audio_dest,
        ]

    # Restrict numerical thread oversubscription on mobile ARM cores.
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")

    t0 = time.monotonic()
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
        if r_aud >= 0:
            os.close(r_aud)
        if w_aud >= 0:
            os.close(w_aud)
        raise

    # Parent must close write end immediately so EOF propagates when ffmpeg exits.
    if w_aud >= 0:
        os.close(w_aud)
        w_aud = -1

    pts_cond = threading.Condition()
    pts_queue: Deque[float] = deque()
    stderr_done = threading.Event()
    err_tail: Deque[str] = deque(maxlen=40)
    errors: list[BaseException] = []
    err_lock = threading.Lock()

    def record_err(exc: BaseException) -> None:
        with err_lock:
            errors.append(exc)
        _terminate_proc_group(proc)

    def drain_stderr() -> None:
        try:
            assert proc.stderr is not None
            for raw_line in proc.stderr:
                line = raw_line.decode("utf-8", "ignore").rstrip()
                if want_v and "Parsed_showinfo" in line:
                    m = _PTS_RE.search(line)
                    if m:
                        try:
                            pts_val = float(m.group(1))
                            with pts_cond:
                                pts_queue.append(pts_val)
                                pts_cond.notify()
                        except ValueError:
                            pass
                elif line:
                    # Keep non-showinfo lines for diagnostics.
                    err_tail.append(line)
        except Exception as exc:  # pragma: no cover - defensive
            record_err(exc)
        finally:
            stderr_done.set()
            with pts_cond:
                pts_cond.notify_all()

    def pop_pts(frame_idx: int) -> int:
        deadline = time.monotonic() + 0.5
        with pts_cond:
            while not pts_queue and not stderr_done.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                pts_cond.wait(timeout=rem)
            if pts_queue:
                stats.pts_parsed += 1
                pts_s = pts_queue.popleft()
                return start_ms + max(0, int(round(pts_s * 1000.0)))
        stats.pts_fallback += 1
        step_ms = 1000.0 / max(eff_fps, 1.0)
        return start_ms + int(round(frame_idx * step_ms))

    def read_video() -> None:
        try:
            assert proc.stdout is not None and on_video_frame is not None
            frame_bytes = out_w * out_h * 3
            idx = 0
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _terminate_proc_group(proc)
                    return
                raw = _read_exact(proc.stdout, frame_bytes)
                if len(raw) < frame_bytes:
                    break
                if stats.first_video_ms is None:
                    stats.first_video_ms = int(round((time.monotonic() - t0) * 1000.0))
                pts_ms = pop_pts(idx)
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3))
                on_video_frame(pts_ms, frame)
                idx += 1
                stats.video_frames = idx
        except Exception as exc:
            record_err(exc)

    def read_audio(fd_or_stream, is_fd: bool) -> None:
        sample_idx = 0
        chunk_bytes = profile.audio_chunk_samples * 4  # float32 = 4 bytes/sample
        carry = b""
        f = os.fdopen(fd_or_stream, "rb") if is_fd else fd_or_stream
        try:
            assert on_audio_chunk is not None
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _terminate_proc_group(proc)
                    return
                chunk = f.read(chunk_bytes)
                if not chunk:
                    break
                data = carry + chunk
                aligned_len = (len(data) // 4) * 4
                carry = data[aligned_len:]
                if aligned_len == 0:
                    continue
                if stats.first_audio_ms is None:
                    stats.first_audio_ms = int(round((time.monotonic() - t0) * 1000.0))
                pcm = np.frombuffer(data[:aligned_len], dtype=np.float32)
                chunk_start_ms = start_ms + int(round(sample_idx * 1000.0 / profile.audio_sr))
                on_audio_chunk(chunk_start_ms, pcm)
                sample_idx += int(pcm.shape[0])
                stats.audio_samples = sample_idx
        except Exception as exc:
            record_err(exc)
        finally:
            if is_fd:
                try:
                    f.close()
                except OSError:
                    pass

    threads: list[threading.Thread] = [threading.Thread(target=drain_stderr, daemon=True, name="usie-stderr")]
    if want_v:
        threads.append(threading.Thread(target=read_video, daemon=True, name="usie-video"))
    if want_a:
        if want_v:
            threads.append(threading.Thread(target=read_audio, args=(r_aud, True), daemon=True, name="usie-audio"))
            r_aud = -1  # Ownership transferred to thread
        else:
            threads.append(threading.Thread(target=read_audio, args=(proc.stdout, False), daemon=True, name="usie-audio"))

    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        rc = proc.wait(timeout=10.0)
    except BaseException:
        _terminate_proc_group(proc)
        raise
    finally:
        if r_aud >= 0:
            try:
                os.close(r_aud)
            except OSError:
                pass
        _terminate_proc_group(proc)
        for s in (proc.stdout, proc.stderr):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass

    stats.elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))
    if errors:
        raise errors[0]
    if cancel_event is not None and cancel_event.is_set():
        stats.warnings.append("cancelled")
    elif rc != 0:
        msg = " | ".join(list(err_tail)[-5:])[:400]
        raise RuntimeError(f"ffmpeg decode failed (rc={rc}): {msg}")
    return stats
