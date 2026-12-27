"""SQLite persistent continuous multimodal memory (WAL mode, content-hash cache).

Stores ONLY compact metadata, timeline bins, events, provenance-tagged observations,
bookmarks, and window analysis cache — NEVER raw RGB frames or raw PCM samples.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

DEFAULT_DB_PATH = Path.home() / ".usie" / "memory.sqlite"


class MemoryStore:
    """Thread-safe SQLite store for USIE sessions and continuous observations."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        if db_path is None:
            p = DEFAULT_DB_PATH
            p.parent.mkdir(parents=True, exist_ok=True)
            self._path = str(p)
        elif str(db_path) == ":memory:":
            self._path = ":memory:"
        else:
            p = Path(db_path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            self._path = str(p)
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                fingerprint TEXT NOT NULL,
                profile TEXT NOT NULL,
                media_path TEXT NOT NULL,
                media_json TEXT NOT NULL,
                visual_summary_json TEXT NOT NULL,
                audio_summary_json TEXT NOT NULL,
                audio_affect_json TEXT NOT NULL,
                pacing_json TEXT NOT NULL,
                decode_stats_json TEXT NOT NULL,
                methodology_json TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_sessions_fp ON sessions(fingerprint, profile);

            CREATE TABLE IF NOT EXISTS timeline_bins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                visual_json TEXT,
                audio_json TEXT,
                events_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_bins_session ON timeline_bins(session_id, start_ms);

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                type TEXT NOT NULL,
                subtype TEXT NOT NULL,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                confidence REAL NOT NULL,
                source TEXT NOT NULL,
                modality TEXT NOT NULL,
                data_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id, start_ms);
            CREATE INDEX IF NOT EXISTS idx_events_type ON events(session_id, type);

            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER,
                observation TEXT NOT NULL,
                source TEXT NOT NULL,
                confidence REAL NOT NULL,
                tags_json TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_obs_session ON observations(session_id, start_ms);

            CREATE TABLE IF NOT EXISTS analysis_cache (
                cache_key TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                detail TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS keyframes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                pts_ms INTEGER NOT NULL,
                reason TEXT NOT NULL,
                descriptor TEXT NOT NULL,
                vector_blob BLOB NOT NULL,
                meta_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_kf_session ON keyframes(session_id, pts_ms);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def find_cached_session(self, fingerprint: str, profile: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE fingerprint=? AND profile=? ORDER BY created_at DESC LIMIT 1",
                (fingerprint, profile),
            ).fetchone()
            return self._row_to_session(row) if row else None

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            return self._row_to_session(row) if row else None

    def _row_to_session(self, row: sqlite3.Row) -> dict:
        return {
            "session_id": row["session_id"],
            "fingerprint": row["fingerprint"],
            "profile": row["profile"],
            "media_path": row["media_path"],
            "media": json.loads(row["media_json"]),
            "visual_summary": json.loads(row["visual_summary_json"]),
            "audio_summary": json.loads(row["audio_summary_json"]),
            "audio_affect": json.loads(row["audio_affect_json"]),
            "pacing": json.loads(row["pacing_json"]),
            "decode_stats": json.loads(row["decode_stats_json"]),
            "methodology": json.loads(row["methodology_json"]),
            "created_at": row["created_at"],
        }

    def save_session(
        self,
        session_id: str,
        fingerprint: str,
        profile: str,
        media_path: str,
        media: dict,
        visual_summary: dict,
        audio_summary: dict,
        audio_affect: dict,
        pacing: dict,
        decode_stats: dict,
        methodology: dict,
        timeline_bins: list[dict],
        events: list[dict],
    ) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
            self._conn.execute(
                """
                INSERT INTO sessions (
                    session_id, fingerprint, profile, media_path, media_json,
                    visual_summary_json, audio_summary_json, audio_affect_json,
                    pacing_json, decode_stats_json, methodology_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    fingerprint,
                    profile,
                    media_path,
                    json.dumps(media),
                    json.dumps(visual_summary),
                    json.dumps(audio_summary),
                    json.dumps(audio_affect),
                    json.dumps(pacing),
                    json.dumps(decode_stats),
                    json.dumps(methodology),
                    time.time(),
                ),
            )
            self._conn.executemany(
                "INSERT INTO timeline_bins (session_id, start_ms, end_ms, visual_json, audio_json, events_json) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        session_id,
                        int(b["start_ms"]),
                        int(b["end_ms"]),
                        json.dumps(b["visual"]) if b["visual"] is not None else None,
                        json.dumps(b["audio"]) if b["audio"] is not None else None,
                        json.dumps(b["events"]),
                    )
                    for b in timeline_bins
                ],
            )
            self._conn.executemany(
                "INSERT INTO events (session_id, type, subtype, start_ms, end_ms, confidence, source, modality, data_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        session_id,
                        e["type"],
                        e.get("subtype", ""),
                        int(e["start_ms"]),
                        int(e["end_ms"]),
                        float(e.get("confidence", 0.5)),
                        e.get("source", "measured"),
                        e.get("modality", "cross_modal"),
                        json.dumps(e.get("data", {})),
                    )
                    for e in events
                ],
            )
            self._conn.commit()

    def get_bins(
        self,
        session_id: str,
        start_ms: int = 0,
        end_ms: Optional[int] = None,
        limit: int = 40,
    ) -> tuple[list[dict], int]:
        with self._lock:
            params: list = [session_id, int(start_ms)]
            where = "session_id=? AND end_ms>?"
            if end_ms is not None:
                where += " AND start_ms<?"
                params.append(int(end_ms))
            total = int(self._conn.execute(f"SELECT COUNT(*) FROM timeline_bins WHERE {where}", params).fetchone()[0])
            rows = self._conn.execute(
                f"SELECT start_ms, end_ms, visual_json, audio_json, events_json FROM timeline_bins WHERE {where} ORDER BY start_ms ASC LIMIT ?",
                params + [max(1, min(limit, 200))],
            ).fetchall()
            out = [
                {
                    "start_ms": r["start_ms"],
                    "end_ms": r["end_ms"],
                    "visual": json.loads(r["visual_json"]) if r["visual_json"] else None,
                    "audio": json.loads(r["audio_json"]) if r["audio_json"] else None,
                    "events": json.loads(r["events_json"]),
                }
                for r in rows
            ]
            return out, total

    def find_events(
        self,
        session_id: str,
        event_types: Optional[list[str]] = None,
        min_confidence: float = 0.0,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        limit: int = 40,
    ) -> tuple[list[dict], int]:
        with self._lock:
            where = ["session_id=?", "confidence>=?"]
            params: list = [session_id, float(min_confidence)]
            if event_types:
                placeholders = ",".join("?" for _ in event_types)
                where.append(f"type IN ({placeholders})")
                params.extend(event_types)
            if start_ms is not None:
                where.append("end_ms>=?")
                params.append(int(start_ms))
            if end_ms is not None:
                where.append("start_ms<=?")
                params.append(int(end_ms))
            sql_where = " AND ".join(where)
            total = int(self._conn.execute(f"SELECT COUNT(*) FROM events WHERE {sql_where}", params).fetchone()[0])
            rows = self._conn.execute(
                f"SELECT type, subtype, start_ms, end_ms, confidence, source, modality, data_json FROM events WHERE {sql_where} ORDER BY start_ms ASC, confidence DESC LIMIT ?",
                params + [max(1, min(limit, 200))],
            ).fetchall()
            out = [
                {
                    "type": r["type"],
                    "subtype": r["subtype"],
                    "start_ms": r["start_ms"],
                    "end_ms": r["end_ms"],
                    "confidence": round(r["confidence"], 2),
                    "source": r["source"],
                    "modality": r["modality"],
                    "data": json.loads(r["data_json"]),
                }
                for r in rows
            ]
            return out, total

    def add_observation(
        self,
        session_id: str,
        start_ms: int,
        observation: str,
        end_ms: Optional[int] = None,
        source: str = "ai",
        confidence: float = 0.75,
        tags: Optional[list[str]] = None,
    ) -> dict:
        if source not in ("ai", "user", "measured"):
            raise ValueError(f"Invalid source {source!r}; expected ai, user, or measured")
        now = time.time()
        tags_clean = [str(t).strip() for t in (tags or []) if str(t).strip()][:12]
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO observations (session_id, start_ms, end_ms, observation, source, confidence, tags_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    int(start_ms),
                    int(end_ms) if end_ms is not None else None,
                    observation.strip()[:2000],
                    source,
                    max(0.0, min(1.0, float(confidence))),
                    json.dumps(tags_clean),
                    now,
                ),
            )
            self._conn.commit()
            return {
                "id": cur.lastrowid,
                "session_id": session_id,
                "start_ms": int(start_ms),
                "end_ms": int(end_ms) if end_ms is not None else None,
                "observation": observation.strip()[:2000],
                "source": source,
                "confidence": round(float(confidence), 2),
                "tags": tags_clean,
            }

    def query_memory(
        self,
        session_id: str,
        query: Optional[str] = None,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        source: Optional[str] = None,
        limit: int = 30,
    ) -> dict:
        q = (query or "").strip().lower()
        tokens = [tok for tok in q.split() if len(tok) >= 2]
        with self._lock:
            where = ["session_id=?"]
            params: list = [session_id]
            if start_ms is not None:
                where.append("COALESCE(end_ms, start_ms)>=?")
                params.append(int(start_ms))
            if end_ms is not None:
                where.append("start_ms<=?")
                params.append(int(end_ms))
            if source:
                where.append("source=?")
                params.append(source)
            rows = self._conn.execute(
                f"SELECT id, start_ms, end_ms, observation, source, confidence, tags_json FROM observations WHERE {' AND '.join(where)} ORDER BY start_ms ASC",
                params,
            ).fetchall()

        obs_hits: list[dict] = []
        for r in rows:
            txt = f"{r['observation']} {r['tags_json']}".lower()
            if not tokens or any(tok in txt for tok in tokens):
                obs_hits.append({
                    "id": r["id"],
                    "start_ms": r["start_ms"],
                    "end_ms": r["end_ms"],
                    "observation": r["observation"],
                    "source": r["source"],
                    "confidence": round(r["confidence"], 2),
                    "tags": json.loads(r["tags_json"]),
                })
        obs_hits = obs_hits[: max(1, min(limit, 100))]

        # Also match measured events by keyword when query provided.
        ev_all, _ = self.find_events(session_id, start_ms=start_ms, end_ms=end_ms, limit=200)
        ev_hits: list[dict] = []
        for ev in ev_all:
            if source and ev["source"] != source:
                continue
            blob = f"{ev['type']} {ev['subtype']} {ev['modality']} {json.dumps(ev['data'])}".lower()
            if not tokens or any(tok in blob for tok in tokens):
                ev_hits.append(ev)
        ev_hits = ev_hits[: max(1, min(limit, 100))]

        return {
            "session_id": session_id,
            "query": query,
            "observations": obs_hits,
            "events": ev_hits,
        }

    def get_window_cache(self, cache_key: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM analysis_cache WHERE cache_key=?", (cache_key,)
            ).fetchone()
            return json.loads(row["payload_json"]) if row else None

    def put_window_cache(self, cache_key: str, session_id: str, start_ms: int, end_ms: int, detail: str, payload: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO analysis_cache (cache_key, session_id, start_ms, end_ms, detail, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (cache_key, session_id, int(start_ms), int(end_ms), detail, json.dumps(payload), time.time()),
            )
            self._conn.commit()

    def save_keyframes(self, session_id: str, rows: list[tuple[int, str, str, bytes, dict]]) -> None:
        """Persist compact keyframe descriptor vectors (512B/frame float32 BLOB, zero image files)."""
        with self._lock:
            self._conn.execute("DELETE FROM keyframes WHERE session_id=?", (session_id,))
            if rows:
                self._conn.executemany(
                    "INSERT INTO keyframes (session_id, pts_ms, reason, descriptor, vector_blob, meta_json) VALUES (?, ?, ?, ?, ?, ?)",
                    [(session_id, int(pts), rsn, desc, blob, json.dumps(meta)) for pts, rsn, desc, blob, meta in rows],
                )
            self._conn.commit()

    def list_keyframes(
        self,
        session_id: str,
        start_ms: int = 0,
        end_ms: Optional[int] = None,
        limit: int = 40,
    ) -> tuple[list[dict], int]:
        with self._lock:
            where = ["session_id=?", "pts_ms>=?"]
            params: list = [session_id, int(start_ms)]
            if end_ms is not None:
                where.append("pts_ms<=?")
                params.append(int(end_ms))
            sql_w = " AND ".join(where)
            total = int(self._conn.execute(f"SELECT COUNT(*) FROM keyframes WHERE {sql_w}", params).fetchone()[0])
            rows = self._conn.execute(
                f"SELECT pts_ms, reason, descriptor, meta_json FROM keyframes WHERE {sql_w} ORDER BY pts_ms ASC LIMIT ?",
                params + [max(1, min(limit, 200))],
            ).fetchall()
            out = [
                {
                    "pts_ms": r["pts_ms"],
                    "reason": r["reason"],
                    "descriptor": r["descriptor"],
                    "meta": json.loads(r["meta_json"]),
                }
                for r in rows
            ]
            return out, total

    def get_keyframe_vectors(self, session_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT pts_ms, reason, descriptor, vector_blob, meta_json FROM keyframes WHERE session_id=? ORDER BY pts_ms ASC",
                (session_id,),
            ).fetchall()
            return [
                {
                    "pts_ms": r["pts_ms"],
                    "reason": r["reason"],
                    "descriptor": r["descriptor"],
                    "vector_blob": r["vector_blob"],
                    "meta": json.loads(r["meta_json"]),
                }
                for r in rows
            ]
