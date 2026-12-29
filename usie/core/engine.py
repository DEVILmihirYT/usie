"""High-level USIE orchestrator tying single-decode, perception, sync, memory, and clipping."""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Optional

from ..audio import AudioResult, StreamingAudioAnalyzer, empty_audio_result
from ..memory import MemoryStore
from ..sync import METHODOLOGY, fuse_multimodal
from ..visual import StreamingVisualAnalyzer, VisualResult
from ..visual.embeddings import cosine_similarity, pack_vector, unpack_vector
from .config import get_profile
from .decoder import stream_decode
from .probe import MediaInfo, probe_media
from .streamer import ClipPayload, slice_clip


ANALYSIS_VERSION = "0.2.0"


class USIEEngine:
    """Thread-safe facade exposing all 10 USIE perception, memory & similarity operations."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.memory = MemoryStore(db_path=db_path)
        self._lock = threading.RLock()
        # Keep only lightweight MediaInfo in RAM (zero raw frames/audio cached!).
        self._media_cache: dict[str, MediaInfo] = {}

    def close(self) -> None:
        self.memory.close()

    def _require_session(self, session_id: str) -> dict:
        sess = self.memory.get_session(session_id)
        if not sess:
            raise KeyError(f"Unknown session_id: {session_id}")
        return sess

    def _media_for(self, sess: dict) -> MediaInfo:
        sid = sess["session_id"]
        with self._lock:
            if sid in self._media_cache:
                return self._media_cache[sid]
        info = probe_media(sess["media_path"])
        with self._lock:
            self._media_cache[sid] = info
        return info

    def open_media(
        self,
        path: str,
        profile: str = "balanced",
        persist: bool = True,
        force_reanalyze: bool = False,
    ) -> dict:
        """Open media, decode once in memory via dual pipes, analyze, sync, and cache."""
        prof = get_profile(profile)
        info = probe_media(path)
        cache_profile = f"{prof.name}@v{ANALYSIS_VERSION}"
        session_id = f"usie_{info.fingerprint[:12]}_{prof.name}"

        if persist and not force_reanalyze:
            cached = self.memory.find_cached_session(info.fingerprint, cache_profile)
            if cached:
                with self._lock:
                    self._media_cache[cached["session_id"]] = info
                return {
                    "session_id": cached["session_id"],
                    "cache_hit": True,
                    "profile": prof.name,
                    "media": cached["media"],
                    "pacing": cached["pacing"],
                    "decode_stats": cached["decode_stats"],
                }

        visual_an = StreamingVisualAnalyzer(prof)
        audio_an = StreamingAudioAnalyzer(prof, start_ms=0) if info.has_audio else None

        decode_stats = stream_decode(
            info,
            prof,
            start_ms=0,
            end_ms=info.duration_ms or None,
            include_video=info.has_video,
            include_audio=info.has_audio,
            on_video_frame=visual_an.push if info.has_video else None,
            on_audio_chunk=audio_an.push if audio_an is not None else None,
        )

        vis_res = visual_an.finalize() if info.has_video else VisualResult(samples=[], events=[], summary={"frame_count": 0})
        aud_res = audio_an.finalize() if audio_an is not None else empty_audio_result()
        sync_res = fuse_multimodal(info, vis_res, aud_res, prof)

        compact_media = info.compact_overview()
        self.memory.save_session(
            session_id=session_id,
            fingerprint=info.fingerprint,
            profile=cache_profile,
            media_path=info.path,
            media=compact_media,
            visual_summary=vis_res.summary,
            audio_summary=aud_res.summary,
            audio_affect=aud_res.affect,
            pacing=sync_res.pacing,
            decode_stats=decode_stats.to_dict(),
            methodology=sync_res.methodology,
            timeline_bins=sync_res.timeline_bins,
            events=sync_res.events,
        )
        if vis_res.keyframes:
            self.memory.save_keyframes(
                session_id,
                [
                    (
                        kf.pts_ms,
                        kf.reason,
                        kf.descriptor,
                        pack_vector(kf.vector),
                        {
                            "luma": round(kf.luma, 3),
                            "warmth": round(kf.warmth, 3),
                            "saturation": round(kf.saturation, 3),
                            "motion": round(kf.motion, 3),
                            "dir": kf.dir_label,
                        },
                    )
                    for kf in vis_res.keyframes
                ],
            )
        with self._lock:
            self._media_cache[session_id] = info

        return {
            "session_id": session_id,
            "cache_hit": False,
            "profile": prof.name,
            "media": compact_media,
            "pacing": sync_res.pacing,
            "decode_stats": decode_stats.to_dict(),
        }

    def get_overview(self, session_id: str) -> dict:
        sess = self._require_session(session_id)
        return {
            "session_id": sess["session_id"],
            "profile": sess["profile"],
            "media": sess["media"],
            "visual_summary": sess["visual_summary"],
            "audio_summary": sess["audio_summary"],
            "audio_affect": sess["audio_affect"],
            "pacing": sess["pacing"],
            "decode_stats": sess["decode_stats"],
            "methodology": sess["methodology"],
        }

    def scan_timeline(
        self,
        session_id: str,
        start_ms: int = 0,
        end_ms: Optional[int] = None,
        limit: int = 40,
    ) -> dict:
        sess = self._require_session(session_id)
        bins, total = self.memory.get_bins(session_id, start_ms=start_ms, end_ms=end_ms, limit=limit)
        return {
            "session_id": session_id,
            "start_ms": int(start_ms),
            "end_ms": int(end_ms) if end_ms is not None else sess["media"]["duration_ms"],
            "returned": len(bins),
            "total_bins": total,
            "truncated": len(bins) < total,
            "bins": bins,
        }

    def inspect_window(
        self,
        session_id: str,
        start_ms: int,
        end_ms: int,
        detail: str = "detailed",
        include_visual: bool = True,
        include_audio: bool = True,
        max_samples: int = 40,
    ) -> dict:
        """Zoom into a specific window via in-memory single-decode and cache result."""
        sess = self._require_session(session_id)
        prof = get_profile(detail)
        info = self._media_for(sess)
        s_ms = max(0, int(start_ms))
        e_ms = int(end_ms)
        if info.duration_ms > 0:
            e_ms = min(e_ms, info.duration_ms)
        if e_ms <= s_ms:
            raise ValueError(f"Invalid inspect window: {s_ms}..{e_ms} ms")
        if e_ms - s_ms > prof.max_window_ms:
            raise ValueError(f"Window ({e_ms - s_ms} ms) exceeds max_window_ms={prof.max_window_ms}")

        ck = hashlib.sha256(
            f"v{ANALYSIS_VERSION}:{session_id}:{s_ms}:{e_ms}:{prof.name}:{include_visual}:{include_audio}:{max_samples}".encode()
        ).hexdigest()[:24]
        cached = self.memory.get_window_cache(ck)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

        vis_an = StreamingVisualAnalyzer(prof) if (include_visual and info.has_video) else None
        aud_an = StreamingAudioAnalyzer(prof, start_ms=s_ms) if (include_audio and info.has_audio) else None
        d_stats = stream_decode(
            info,
            prof,
            start_ms=s_ms,
            end_ms=e_ms,
            include_video=vis_an is not None,
            include_audio=aud_an is not None,
            on_video_frame=vis_an.push if vis_an is not None else None,
            on_audio_chunk=aud_an.push if aud_an is not None else None,
        )
        vis_res = vis_an.finalize() if vis_an is not None else VisualResult(samples=[], events=[], summary={"frame_count": 0})
        aud_res = aud_an.finalize() if aud_an is not None else empty_audio_result()
        sync_res = fuse_multimodal(info, vis_res, aud_res, prof, bin_ms=max(250, min(500, (e_ms - s_ms) // 6 or 250)))

        # Uniformly stride visual samples if needed to obey token budget.
        v_samples = vis_res.samples
        if len(v_samples) > max_samples:
            step = len(v_samples) / float(max_samples)
            v_samples = [v_samples[int(i * step)] for i in range(max_samples)]

        payload = {
            "session_id": session_id,
            "cache_hit": False,
            "start_ms": s_ms,
            "end_ms": e_ms,
            "detail": prof.name,
            "visual_summary": vis_res.summary,
            "visual_samples": [s.to_compact() for s in v_samples],
            "audio_summary": aud_res.summary,
            "audio_affect": aud_res.affect,
            "events": sync_res.events[:60],
            "decode_stats": d_stats.to_dict(),
            "methodology": METHODOLOGY,
        }
        self.memory.put_window_cache(ck, session_id, s_ms, e_ms, prof.name, payload)
        return payload

    def get_audio_affect(self, session_id: str, start_ms: int = 0, end_ms: Optional[int] = None) -> dict:
        """Compute window-specific prosody + evidence-based affect cues in memory."""
        sess = self._require_session(session_id)
        info = self._media_for(sess)
        if not info.has_audio:
            return {
                "session_id": session_id,
                "start_ms": int(start_ms),
                "end_ms": int(end_ms or 0),
                "has_audio": False,
                "affect": empty_audio_result().affect,
                "summary": empty_audio_result().summary,
            }
        prof = get_profile(sess["profile"].split("@v", 1)[0])
        s_ms = max(0, int(start_ms))
        e_ms = int(end_ms) if end_ms is not None else info.duration_ms
        if info.duration_ms > 0:
            e_ms = min(e_ms, info.duration_ms)
        if e_ms <= s_ms:
            raise ValueError(f"Invalid audio window: {s_ms}..{e_ms} ms")
        if e_ms - s_ms > prof.max_window_ms:
            # Return session-level summary if user asked for full long video.
            return {
                "session_id": session_id,
                "start_ms": s_ms,
                "end_ms": e_ms,
                "has_audio": True,
                "affect": sess["audio_affect"],
                "summary": sess["audio_summary"],
                "note": "window_exceeded_max_returning_session_level_affect",
            }
        aud_an = StreamingAudioAnalyzer(prof, start_ms=s_ms)
        stream_decode(
            info,
            prof,
            start_ms=s_ms,
            end_ms=e_ms,
            include_video=False,
            include_audio=True,
            on_audio_chunk=aud_an.push,
        )
        res = aud_an.finalize()
        return {
            "session_id": session_id,
            "start_ms": s_ms,
            "end_ms": e_ms,
            "has_audio": True,
            "affect": res.affect,
            "summary": res.summary,
            "events": [e for e in res.events if e["type"] in ("speech_segment", "music_segment", "sfx_impact", "vocal_burst", "silence_gap")][:40],
        }

    def get_media_clip(
        self,
        session_id: str,
        start_ms: int,
        end_ms: int,
        mode: str = "av",
        fmt: Optional[str] = None,
        max_dim: int = 480,
        max_bytes: int = 2_000_000,
        fps: Optional[float] = None,
        max_duration_ms: int = 65000,
    ) -> ClipPayload:
        sess = self._require_session(session_id)
        info = self._media_for(sess)
        return slice_clip(
            info,
            start_ms=start_ms,
            end_ms=end_ms,
            mode=mode,
            fmt=fmt,
            max_dim=max_dim,
            max_bytes=max_bytes,
            fps=fps,
            max_duration_ms=max_duration_ms,
        )

    def find_moments(
        self,
        session_id: str,
        event_types: Optional[list[str]] = None,
        min_confidence: float = 0.0,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        limit: int = 30,
    ) -> dict:
        self._require_session(session_id)
        events, total = self.memory.find_events(
            session_id,
            event_types=event_types,
            min_confidence=min_confidence,
            start_ms=start_ms,
            end_ms=end_ms,
            limit=limit,
        )
        return {
            "session_id": session_id,
            "returned": len(events),
            "total_matches": total,
            "truncated": len(events) < total,
            "events": events,
        }

    def record_observation(
        self,
        session_id: str,
        start_ms: int,
        observation: str,
        end_ms: Optional[int] = None,
        source: str = "ai",
        confidence: float = 0.75,
        tags: Optional[list[str]] = None,
    ) -> dict:
        self._require_session(session_id)
        return self.memory.add_observation(
            session_id=session_id,
            start_ms=start_ms,
            observation=observation,
            end_ms=end_ms,
            source=source,
            confidence=confidence,
            tags=tags,
        )

    def query_memory(
        self,
        session_id: str,
        query: Optional[str] = None,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        source: Optional[str] = None,
        limit: int = 30,
    ) -> dict:
        self._require_session(session_id)
        return self.memory.query_memory(
            session_id=session_id,
            query=query,
            start_ms=start_ms,
            end_ms=end_ms,
            source=source,
            limit=limit,
        )

    def list_keyframes(
        self,
        session_id: str,
        start_ms: int = 0,
        end_ms: Optional[int] = None,
        limit: int = 40,
    ) -> dict:
        self._require_session(session_id)
        rows, total = self.memory.list_keyframes(session_id, start_ms=start_ms, end_ms=end_ms, limit=limit)
        return {
            "session_id": session_id,
            "returned": len(rows),
            "total_keyframes": total,
            "truncated": len(rows) < total,
            "keyframes": rows,
        }

    def find_similar_moments(
        self,
        session_id: str,
        timestamp_ms: int,
        top_k: int = 6,
        exclude_within_ms: int = 1000,
    ) -> dict:
        """Cosine-similarity retrieval over zero-disk keyframe signatures in SQLite."""
        self._require_session(session_id)
        all_kf = self.memory.get_keyframe_vectors(session_id)
        if not all_kf:
            return {
                "session_id": session_id,
                "query_ms": int(timestamp_ms),
                "descriptor": None,
                "matches": [],
                "note": "no_keyframes_indexed_for_session",
            }
        anchor = min(all_kf, key=lambda r: abs(r["pts_ms"] - int(timestamp_ms)))
        q_vec = unpack_vector(anchor["vector_blob"])
        scored: list[dict] = []
        for r in all_kf:
            if abs(r["pts_ms"] - anchor["pts_ms"]) <= int(exclude_within_ms):
                continue
            if r["descriptor"] != anchor["descriptor"]:
                continue
            sim = cosine_similarity(q_vec, unpack_vector(r["vector_blob"]))
            scored.append({
                "pts_ms": r["pts_ms"],
                "similarity": round(sim, 4),
                "reason": r["reason"],
                "descriptor": r["descriptor"],
                "meta": r["meta"],
            })
        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return {
            "session_id": session_id,
            "query_ms": int(timestamp_ms),
            "anchor_ms": anchor["pts_ms"],
            "anchor_reason": anchor["reason"],
            "descriptor": anchor["descriptor"],
            "total_candidates": len(scored),
            "matches": scored[: max(1, min(int(top_k), 25))],
        }
