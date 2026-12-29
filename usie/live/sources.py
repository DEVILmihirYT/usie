"""Universal stream & video URL resolver + bounded suffix-prefix caption ring buffer.

Supports:
  - YouTube Live, YouTube old/new VOD, Shorts, youtu.be
  - Instagram public Reels / Posts / IGTV (private/login-gated items fail honestly)
  - 1000+ web video sites via `yt-dlp` (Twitch, X/Twitter, Reddit, Facebook, Vimeo, ...)
  - Direct live/network media URLs (HLS `.m3u8`, `rtsp://`, `rtmp://`, `rtmps://`, `.mp4`, ...)
  - Local / downloaded / WhatsApp files (`.mp4`, `.mov`, `.webm`, `.mkv`, `.3gp`, `.opus`, `.ogg`, `.wav`)

Pure Python + stdlib + bundled `yt-dlp` (with pure-Python YouTube `ytInitialPlayerResponse`
fallback when `yt-dlp` is unavailable or fails). Rejects unsafe URI schemes (`concat:`, `pipe:`,
`subfile:`, `data:`, `file://`, `javascript:`, `content://`).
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
_DIRECT_MEDIA_EXTS = (
    ".m3u8", ".mpd", ".mp4", ".mov", ".webm", ".mkv", ".3gp",
    ".m4v", ".avi", ".ogg", ".opus", ".wav", ".mp3", ".m4a", ".aac", ".flac",
)
_YT_RE = re.compile(r"(?:youtube\.com/(?:watch\?v=|live/|shorts/)|youtu\.be/)([A-Za-z0-9_-]{11})")
_IG_RE = re.compile(r"(?:https?://)?(?:www\.|m\.)?instagram\.com/(?:reel|reels|p|tv|stories)/", re.I)

# Prefer HLS (m3u8_native) first because YouTube HLS manifests stream straight into FFmpeg
# without googlevideo.com DASH 403 errors; fall back cleanly to progressive/DASH/any format.
_YTDLP_FORMAT = (
    "b[protocol*=m3u8][acodec!=none][vcodec!=none][height<=480]/"
    "bv*[protocol*=m3u8][height<=480]+ba[protocol*=m3u8]/"
    "b[acodec!=none][vcodec!=none][height<=480]/"
    "bv*[height<=480]+ba/"
    "b[height<=480]/"
    "bv*+ba/"
    "b"
)


def is_youtube_url(source: str) -> bool:
    return bool(_YT_RE.search(source.strip()))


def extract_youtube_id(source: str) -> Optional[str]:
    m = _YT_RE.search(source.strip())
    return m.group(1) if m else None


def is_instagram_url(source: str) -> bool:
    return bool(_IG_RE.search(source.strip()))


def _is_direct_media_url(raw: str) -> bool:
    low = raw.lower()
    if low.startswith(("rtsp://", "rtmp://", "rtmps://")):
        return True
    parsed = urllib.parse.urlparse(raw)
    path_low = parsed.path.lower()
    return any(path_low.endswith(ext) for ext in _DIRECT_MEDIA_EXTS)


@dataclass
class StreamTarget:
    original_url: str
    stream_url: Optional[str]
    source_type: str                 # "youtube_live" | "youtube_vod" | "instagram" | "web_video" | "direct_live" | "local_file"
    title: str = ""
    is_live: bool = False
    has_video: bool = True
    has_audio: bool = True
    audio_url: Optional[str] = None
    http_headers: dict[str, str] = field(default_factory=dict)
    caption_url: Optional[str] = None
    caption_lang: Optional[str] = None
    duration_s: Optional[int] = None
    resolver: str = "direct"
    extractor: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "original_url": self.original_url,
            "stream_resolved": bool(self.stream_url),
            "split_av_streams": bool(self.audio_url),
            "has_headers": bool(self.http_headers),
            "source_type": self.source_type,
            "title": self.title,
            "is_live": self.is_live,
            "caption_available": bool(self.caption_url),
            "caption_lang": self.caption_lang,
            "duration_s": self.duration_s,
            "resolver": self.resolver,
            "extractor": self.extractor,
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


def _pick_ytdlp_caption(info: dict, prefer_langs: tuple[str, ...] = ("hi", "en", "en-orig")) -> tuple[Optional[str], Optional[str]]:
    for key in ("subtitles", "automatic_captions"):
        bucket = info.get(key) or {}
        if not isinstance(bucket, dict):
            continue
        langs = list(prefer_langs) + [k for k in bucket.keys() if k not in prefer_langs]
        for lang in langs:
            if str(lang).lower() == "live_chat":
                continue
            tracks = bucket.get(lang)
            if not isinstance(tracks, list) or not tracks:
                continue
            for fmt in ("json3", "srv3", "vtt", None):
                for tr in tracks:
                    if not isinstance(tr, dict) or not tr.get("url"):
                        continue
                    if fmt is None or tr.get("ext") == fmt:
                        return str(tr["url"]), str(lang)
    return None, None


def _clean_headers(raw_headers: object) -> dict[str, str]:
    if not isinstance(raw_headers, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in raw_headers.items():
        ks = str(k).replace("\r", "").replace("\n", "").strip()
        vs = str(v).replace("\r", "").replace("\n", "").strip()
        if ks and vs and ks.lower() not in ("cookie", "authorization"):
            out[ks] = vs
    return out


def _resolve_with_ytdlp(raw: str, prefer_langs: tuple[str, ...]) -> tuple[Optional[StreamTarget], Optional[str]]:
    ytdlp = shutil.which("yt-dlp")
    if not ytdlp:
        return None, "yt_dlp_not_installed"
    cmd = [ytdlp, "-J", "--no-playlist", "--no-warnings", "-f", _YTDLP_FORMAT, raw]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
    except subprocess.TimeoutExpired:
        return None, "yt_dlp_timeout"
    except Exception as exc:
        return None, f"yt_dlp_exec_error:{type(exc).__name__}"

    if r.returncode != 0 or not r.stdout.strip():
        err_line = (r.stderr or "").strip().splitlines()
        msg = err_line[-1][:180] if err_line else f"rc={r.returncode}"
        low_msg = msg.lower()
        if any(tok in low_msg for tok in ("login", "private", "cookies", "sign in", "rate-limit")):
            return None, f"login_or_private_gate:{msg}"
        return None, f"yt_dlp_failed:{msg}"

    try:
        info = json.loads(r.stdout)
    except json.JSONDecodeError:
        return None, "yt_dlp_invalid_json"

    extractor = str(info.get("extractor_key") or info.get("extractor") or "generic")
    is_live = bool(info.get("is_live"))
    title = str(info.get("title") or "")
    dur_val = info.get("duration")
    dur_s = int(dur_val) if isinstance(dur_val, (int, float)) else None
    headers = _clean_headers(info.get("http_headers"))

    stream_url: Optional[str] = None
    audio_url: Optional[str] = None
    has_video = True
    has_audio = True
    req_fmts = info.get("requested_formats") or []
    if isinstance(req_fmts, list) and len(req_fmts) >= 2:
        v_fmt = next((f for f in req_fmts if f.get("vcodec") not in (None, "none") and f.get("url")), None)
        a_fmt = next((f for f in req_fmts if f.get("acodec") not in (None, "none") and f.get("url")), None)
        if v_fmt:
            stream_url = str(v_fmt["url"])
            headers = _clean_headers(v_fmt.get("http_headers")) or headers
        if a_fmt and a_fmt is not v_fmt:
            audio_url = str(a_fmt["url"])
        has_video = bool(v_fmt)
        has_audio = bool(a_fmt)
    elif info.get("url"):
        stream_url = str(info["url"])
        has_video = info.get("vcodec") != "none"
        has_audio = info.get("acodec") != "none"
    elif info.get("manifest_url"):
        stream_url = str(info["manifest_url"])

    cap_url, cap_lang = _pick_ytdlp_caption(info, prefer_langs=prefer_langs)
    if is_youtube_url(raw):
        stype = "youtube_live" if is_live else "youtube_vod"
    elif is_instagram_url(raw) or "instagram" in extractor.lower():
        stype = "instagram"
    else:
        stype = "web_video"

    if not stream_url:
        return None, "yt_dlp_returned_no_playable_url"

    return (
        StreamTarget(
            original_url=raw,
            stream_url=stream_url,
            audio_url=audio_url,
            http_headers=headers,
            source_type=stype,
            title=title,
            is_live=is_live,
            has_video=has_video,
            has_audio=has_audio,
            caption_url=cap_url,
            caption_lang=cap_lang,
            duration_s=dur_s,
            resolver="yt-dlp",
            extractor=extractor,
            notes=[],
        ),
        None,
    )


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
    """Resolve ANY video source safely: YouTube Live/VOD/Shorts, Instagram public Reel/Post,
    direct HLS/RTSP/RTMP/HTTP media, 1000+ yt-dlp sites, or local/downloaded/WhatsApp files.
    """
    raw = str(source).strip()
    low = raw.lower()
    if low.startswith("content://"):
        raise ValueError(
            "Android content:// URI cannot be read directly from Termux; save/share the file path "
            "(for example /sdcard/Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Video/...) first."
        )
    if low.startswith(_BLOCKED_SCHEMES):
        raise ValueError(f"Rejected unsafe URI scheme: {raw[:64]}")

    if low.startswith(_ALLOWED_NET_SCHEMES):
        # Fast path for direct media URLs (.m3u8, .mp4, rtsp://, rtmp://, ...).
        if _is_direct_media_url(raw):
            is_live = any(tok in low for tok in (".m3u8", ".mpd", "rtsp://", "rtmp://", "rtmps://", "/live"))
            return StreamTarget(
                original_url=raw,
                stream_url=raw,
                source_type="direct_live",
                is_live=is_live,
                resolver="direct",
                extractor="direct",
            )

        # Universal web video extractor (YouTube Live, YouTube old/new VOD, Instagram public, 1000+ sites).
        target, yterr = _resolve_with_ytdlp(raw, prefer_langs=prefer_langs)
        if target is not None:
            return target

        # Pure-Python YouTube watch-page fallback if yt-dlp is unavailable or failed.
        if is_youtube_url(raw):
            vid_id = extract_youtube_id(raw) or ""
            notes: list[str] = [yterr] if yterr else []
            stream_url: Optional[str] = None
            title = ""
            is_live = False
            dur_s: Optional[int] = None
            cap_url: Optional[str] = None
            cap_lang: Optional[str] = None
            try:
                html = _fetch_text(f"https://www.youtube.com/watch?v={vid_id}")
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
            if not stream_url and not cap_url:
                notes.append("no_playable_stream_or_captions_found_may_be_private_or_drm")
            return StreamTarget(
                original_url=raw,
                stream_url=stream_url,
                source_type="youtube_live" if is_live else "youtube_vod",
                title=title,
                is_live=is_live,
                caption_url=cap_url,
                caption_lang=cap_lang,
                duration_s=dur_s,
                resolver="python_player_response",
                extractor="youtube_fallback",
                notes=notes,
            )

        # Honest failure target for non-YouTube URLs (e.g., private/login-gated Instagram).
        stype = "instagram" if is_instagram_url(raw) else "web_video"
        notes = [yterr or "extractor_failed"]
        if stype == "instagram":
            notes.append("instagram_private_or_login_gated_items_require_downloaded_file")
        return StreamTarget(
            original_url=raw,
            stream_url=None,
            source_type=stype,
            is_live=False,
            resolver="none",
            extractor=stype,
            notes=notes,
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
            extractor="local_file",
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
        merged = merge_overlap_text(self._merged_tail, clean)
        delta = ""
        if merged.startswith(self._merged_tail) and len(merged) > len(self._merged_tail):
            delta = merged[len(self._merged_tail) :].strip()
        elif not self._merged_tail:
            delta = clean
        if not delta:
            return ""
        self._merged_tail = " ".join(merged.split()[-60:])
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
