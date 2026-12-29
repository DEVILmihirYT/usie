"""Live stream & YouTube URL resolver + bounded suffix-prefix caption ring buffer.

Pure Python + stdlib (uses `yt-dlp` automatically when installed; falls back cleanly
to zero-dep `ytInitialPlayerResponse` parsing for public YouTube Live HLS manifests
and timedtext captions). Rejects unsafe schemes (`concat:`, `pipe:`, `file://`, `data:`).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Optional

_ALLOWED_NET_SCHEMES = ("http://", "https://", "rtsp://", "rtmp://", "rtmps://")
_BLOCKED_SCHEMES = ("concat:", "pipe:", "subfile:", "data:", "file://", "javascript:")
_YT_RE = re.compile(r"(?:youtube\.com/(?:watch\?v=|live/|shorts/)|youtu\.be/)([A-Za-z0-9_-]{11})")


def is_youtube_url(source: str) -> bool:
    return bool(_YT_RE.search(source.strip()))


def extract_youtube_id(source: str) -> Optional[str]:
    m = _YT_RE.search(source.strip())
    return m.group(1) if m else None


@dataclass
class StreamTarget:
    original_url: str
    stream_url: Optional[str]
    source_type: str                 # "youtube_live" | "youtube_vod" | "direct_live" | "local_file"
    title: str = ""
    is_live: bool = False
    has_video: bool = True
    has_audio: bool = True
    caption_url: Optional[str] = None
    caption_lang: Optional[str] = None
    duration_s: Optional[int] = None
    resolver: str = "direct"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "original_url": self.original_url,
            "stream_resolved": bool(self.stream_url),
            "source_type": self.source_type,
            "title": self.title,
            "is_live": self.is_live,
            "caption_available": bool(self.caption_url),
            "caption_lang": self.caption_lang,
            "duration_s": self.duration_s,
            "resolver": self.resolver,
            "notes": self.notes,
        }


def _fetch_text(url: str, timeout_s: int = 15) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 Chrome/130.0 Safari/537.36",
            "Accept-Language": "hi-IN,hi;q=0.9,en-US;q=0.8,en;q=0.7",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", "ignore")


def _extract_player_response(html: str) -> Optional[dict]:
    for pat in (
        r"var ytInitialPlayerResponse\s*=\s*(\{.*?\});\s*(?:var\s|</script>)",
        r"ytInitialPlayerResponse\s*=\s*(\{.+?\})\s*;",
    ):
        m = re.search(pat, html, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
    return None


def _pick_caption_track(tracks: list[dict], prefer_langs: tuple[str, ...] = ("hi", "en")) -> Optional[dict]:
    if not tracks:
        return None
    for lang in prefer_langs:
        for tr in tracks:
            if str(tr.get("languageCode", "")).lower().startswith(lang):
                return tr
    return tracks[0]


def fetch_youtube_captions(caption_url: str, timeout_s: int = 12) -> list[dict]:
    """Fetch timedtext JSON3 captions -> [{start_ms, end_ms, text}]."""
    url = urllib.parse.urljoin("https://www.youtube.com", caption_url.strip())
    if "fmt=" not in url:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}fmt=json3"
    try:
        raw = _fetch_text(url, timeout_s=timeout_s)
        data = json.loads(raw)
    except Exception:
        return []
    out: list[dict] = []
    for ev in data.get("events") or []:
        segs = ev.get("segs") or []
        txt = "".join(str(s.get("utf8") or "") for s in segs).replace("\n", " ").strip()
        if not txt:
            continue
        t0 = int(ev.get("tStartMs") or 0)
        dur = int(ev.get("dDurationMs") or 2000)
        out.append({"start_ms": t0, "end_ms": t0 + dur, "text": txt})
    return out


def resolve_stream_source(source: str, prefer_langs: tuple[str, ...] = ("hi", "en")) -> StreamTarget:
    """Resolve a live stream URL, YouTube Live/VOD URL, or local media file safely."""
    raw = str(source).strip()
    low = raw.lower()
    if low.startswith(_BLOCKED_SCHEMES):
        raise ValueError(f"Rejected unsafe URI scheme: {raw[:64]}")

    if is_youtube_url(raw):
        vid_id = extract_youtube_id(raw) or ""
        notes: list[str] = []
        stream_url: Optional[str] = None
        resolver = "python_player_response"
        title = ""
        is_live = False
        dur_s: Optional[int] = None
        cap_url: Optional[str] = None
        cap_lang: Optional[str] = None

        # 1. Always fetch watch-page playerResponse for metadata + captions + public live HLS.
        try:
            watch_url = f"https://www.youtube.com/watch?v={vid_id}"
            html = _fetch_text(watch_url)
            pr = _extract_player_response(html) or {}
            vd = pr.get("videoDetails") or {}
            sd = pr.get("streamingData") or {}
            title = str(vd.get("title") or "")
            is_live = bool(vd.get("isLive") or vd.get("isLiveContent"))
            if vd.get("lengthSeconds"):
                try:
                    dur_s = int(vd["lengthSeconds"])
                except ValueError:
                    pass
            if sd.get("hlsManifestUrl"):
                stream_url = str(sd["hlsManifestUrl"])
            tracks = ((pr.get("captions") or {}).get("playerCaptionsTracklistRenderer") or {}).get("captionTracks") or []
            picked = _pick_caption_track(tracks, prefer_langs=prefer_langs)
            if picked and picked.get("baseUrl"):
                cap_url = urllib.parse.urljoin("https://www.youtube.com", str(picked["baseUrl"]).strip())
                cap_lang = str(picked.get("languageCode") or "")
        except Exception as exc:
            notes.append(f"watch_page_fetch_failed:{type(exc).__name__}")

        # 2. If yt-dlp is installed on PATH, prefer it for signed VOD / latest live HLS URLs.
        ytdlp = shutil.which("yt-dlp")
        if ytdlp:
            try:
                r = subprocess.run(
                    [ytdlp, "-g", "--no-playlist", "-f", "best[height<=480]/best", raw],
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
                urls = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("http")]
                if r.returncode == 0 and urls:
                    stream_url = urls[0]
                    resolver = "yt-dlp"
                else:
                    notes.append("yt_dlp_no_stream_url")
            except Exception as exc:
                notes.append(f"yt_dlp_failed:{type(exc).__name__}")
        elif not stream_url:
            notes.append("yt_dlp_not_installed_install_for_signed_vod_or_non_hls_youtube_streams")

        if not stream_url and not cap_url:
            notes.append("no_playable_hls_or_captions_found_may_be_private_or_drm")

        return StreamTarget(
            original_url=raw,
            stream_url=stream_url,
            source_type="youtube_live" if is_live else "youtube_vod",
            title=title,
            is_live=is_live,
            caption_url=cap_url,
            caption_lang=cap_lang,
            duration_s=dur_s,
            resolver=resolver,
            notes=notes,
        )

    if low.startswith(_ALLOWED_NET_SCHEMES):
        is_live = any(tok in low for tok in (".m3u8", "rtsp://", "rtmp://", "rtmps://", "/live"))
        return StreamTarget(
            original_url=raw,
            stream_url=raw,
            source_type="direct_live",
            is_live=is_live,
            resolver="direct",
        )

    p = Path(raw).expanduser().resolve()
    if p.is_file():
        return StreamTarget(
            original_url=str(p),
            stream_url=str(p),
            source_type="local_file",
            title=p.name,
            is_live=False,
            resolver="local",
        )
    raise FileNotFoundError(f"Stream URL invalid or local file not found: {raw}")


def merge_overlap_text(existing: str, incoming: str) -> str:
    """Deduplicate rolling live captions via normalized word suffix-prefix overlap.

    Example:
      existing="hello world how" + incoming="world how are you"
      -> "hello world how are you"
    """
    a = existing.strip()
    b = incoming.strip()
    if not b:
        return a
    if not a:
        return b
    wa = a.split()
    wb = b.split()
    norm_a = [re.sub(r"[^\w]", "", w.lower()) for w in wa]
    norm_b = [re.sub(r"[^\w]", "", w.lower()) for w in wb]
    if " ".join(norm_b) in " ".join(norm_a):
        return a
    max_ov = min(len(wa), len(wb), 12)
    best = 0
    for k in range(max_ov, 0, -1):
        if norm_a[-k:] == norm_b[:k]:
            best = k
            break
    merged = wa + wb[best:]
    return " ".join(merged)


class CaptionRingBuffer:
    """Bounded time-window live caption ring with suffix-prefix overlap deduplication."""

    def __init__(self, window_ms: int = 15_000, maxlen: int = 200) -> None:
        self.window_ms = int(window_ms)
        self._items: Deque[tuple[int, str]] = deque(maxlen=maxlen)
        self._merged_tail = ""

    def push(self, pts_ms: int, text: str) -> str:
        """Insert a caption update and return only the NEW non-overlapping suffix."""
        clean = " ".join(text.strip().split())
        if not clean:
            return ""
        # Compute new delta vs current tail.
        merged = merge_overlap_text(self._merged_tail, clean)
        delta = ""
        if merged.startswith(self._merged_tail) and len(merged) > len(self._merged_tail):
            delta = merged[len(self._merged_tail) :].strip()
        elif not self._merged_tail:
            delta = clean
        if not delta:
            return ""
        self._merged_tail = " ".join(merged.split()[-60:])  # bounded memory
        self._items.append((int(pts_ms), delta))
        self._evict(int(pts_ms))
        return delta

    def _evict(self, now_ms: int) -> None:
        cutoff = now_ms - self.window_ms
        while self._items and self._items[0][0] < cutoff:
            self._items.popleft()

    def recent_text(self, now_ms: int) -> str:
        self._evict(now_ms)
        return " ".join(t for _, t in self._items).strip()
