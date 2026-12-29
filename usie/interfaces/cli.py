"""Command-line interface for Universal Sensory Intelligence Engine (USIE)."""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import getpass
from ..adapters import (
    CustomEndpointAdapter,
    FREE_MODEL_CATALOG,
    GeminiAdapter,
    OpenAICompatibleAdapter,
    OpenCodeCLIAdapter,
    OpenRouterAdapter,
    ask_video,
    understand_media,
)
from ..core.config import (
    GROQ_KEY_VARS,
    USER_ENV_PATH,
    get_custom_api_config,
    get_groq_api_keys,
    load_user_env,
    save_user_env_vars,
    validate_custom_base_url,
)
from ..core.engine import USIEEngine
from ..live import LiveGeminiClient, generate_captions, resolve_stream_source, run_live_session, show_media_to_agent, watch_any_video, watch_visual_atlas
from .mcp_server import serve_stdio


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _rss_mb() -> float:
    """Peak RSS in MiB (reads /proc/self/status VmHWM when available on Linux/Android)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    import numpy as np

    has_gemini = bool(os.environ.get("GEMINI_API_KEY"))
    has_or = bool(os.environ.get("OPENROUTER_API_KEY"))
    groq_keys = get_groq_api_keys()
    has_groq = bool(groq_keys)
    custom_cfg = get_custom_api_config()
    has_custom = bool(custom_cfg["base_url"] and custom_cfg["api_key"])
    brain_providers = [
        name for name, flag in (
            ("gemini", has_gemini),
            ("openrouter", has_or),
            ("groq", has_groq),
            ("custom", has_custom),
        ) if flag
    ]
    if has_gemini or has_or or has_custom:
        brain_mode = "full_av"
    elif has_groq:
        brain_mode = "atlas_plus_groq_words"
    else:
        brain_mode = "none"

    ytdlp_bin = shutil.which("yt-dlp")
    ytdlp_ver = None
    if ytdlp_bin:
        try:
            rv = subprocess.run([ytdlp_bin, "--version"], capture_output=True, text=True, timeout=5)
            ytdlp_ver = rv.stdout.strip() if rv.returncode == 0 else None
        except Exception:
            ytdlp_ver = None
    checks: dict[str, object] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "opencode_cli": shutil.which("opencode"),
        "encoders": {},
        "env_file": str(USER_ENV_PATH),
        "env_file_exists": USER_ENV_PATH.is_file(),
        "optional_env_keys_present": {
            "OPENROUTER_API_KEY": has_or,
            "GEMINI_API_KEY": has_gemini,
            "GROQ_API_KEY": has_groq,
            "CUSTOM_API_KEY": has_custom,
        },
        "groq_key_slots_configured": len(groq_keys),
        "groq_key_slots_max": 4,
        "custom_endpoint_configured": has_custom,
        "custom_base_url": custom_cfg["base_url"] or None,
        "custom_model": custom_cfg["model"] or None,
        "atlas_ready": bool(__import__("importlib.util").util.find_spec("PIL")),
        "brain_ready": bool(brain_providers),
        "brain_mode": brain_mode,
        "brain_providers": brain_providers,
        "live_streaming_ready": bool(shutil.which("ffmpeg")),
        "yt_dlp_installed": bool(ytdlp_bin),
        "yt_dlp_version": ytdlp_ver,
        "universal_sources": (
            "YouTube Live/VOD/Shorts, Instagram public, 1000+ yt-dlp sites, direct HLS/RTSP/RTMP, downloaded & WhatsApp local files"
            if ytdlp_bin else "direct HLS/RTSP/RTMP, downloaded & WhatsApp local files (install yt-dlp for YouTube/Instagram)"
        ),
        "aiohttp_websocket_ready": bool(__import__("importlib.util").util.find_spec("aiohttp")),
        "setup_hint": None if brain_providers else (
            "Ask the user IMMEDIATELY for a FREE Gemini API key (all-in-one: https://aistudio.google.com) "
            "or FREE Groq API key (exact words: https://console.groq.com). Have them run "
            "`usie auth set gemini` (or `usie auth set groq`) in their terminal — NEVER ask them to paste keys in chat!"
        ),
        "free_model_catalog_count": len(FREE_MODEL_CATALOG),
    }
    if checks["ffmpeg"]:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10)
        enc_txt = r.stdout
        checks["encoders"] = {
            "libx264": "libx264" in enc_txt,
            "libvpx": "libvpx" in enc_txt,
            "aac": " aac " in enc_txt,
            "libopus": "libopus" in enc_txt,
        }
        rv = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10)
        checks["ffmpeg_version"] = (rv.stdout.splitlines() or [""])[0]
    ok = bool(checks["ffmpeg"] and checks["ffprobe"])
    checks["ok"] = ok
    _print_json(checks)
    return 0 if ok else 1


def _cmd_open(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        res = eng.open_media(args.path, profile=args.profile, persist=not args.no_persist, force_reanalyze=args.force)
        _print_json(res)
        return 0
    finally:
        eng.close()


def _cmd_overview(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        _print_json(eng.get_overview(args.session_id))
        return 0
    finally:
        eng.close()


def _cmd_scan(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        _print_json(eng.scan_timeline(args.session_id, start_ms=args.start_ms, end_ms=args.end_ms, limit=args.limit))
        return 0
    finally:
        eng.close()


def _cmd_inspect(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        _print_json(
            eng.inspect_window(
                args.session_id,
                start_ms=args.start_ms,
                end_ms=args.end_ms,
                detail=args.detail,
                include_visual=not args.audio_only,
                include_audio=not args.video_only,
                max_samples=args.max_samples,
            )
        )
        return 0
    finally:
        eng.close()


def _cmd_affect(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        _print_json(eng.get_audio_affect(args.session_id, start_ms=args.start_ms, end_ms=args.end_ms))
        return 0
    finally:
        eng.close()


def _cmd_find(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        etypes = [t.strip() for t in args.types.split(",") if t.strip()] if args.types else None
        _print_json(
            eng.find_moments(
                args.session_id,
                event_types=etypes,
                min_confidence=args.min_confidence,
                start_ms=args.start_ms,
                end_ms=args.end_ms,
                limit=args.limit,
            )
        )
        return 0
    finally:
        eng.close()


def _cmd_clip(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        clip = eng.get_media_clip(
            args.session_id,
            start_ms=args.start_ms,
            end_ms=args.end_ms,
            mode=args.mode,
            fmt=args.format,
            max_dim=args.max_dim,
            max_bytes=args.max_bytes,
        )
        meta = clip.metadata()
        if args.out:
            Path(args.out).write_bytes(clip.data)
            meta["written_to"] = str(Path(args.out).resolve())
        elif args.base64:
            meta["data_url"] = clip.to_data_url()
        _print_json(meta)
        return 0
    finally:
        eng.close()


def _cmd_record(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        tags = [t.strip() for t in args.tags.split(",") if t.strip()] if args.tags else None
        _print_json(
            eng.record_observation(
                args.session_id,
                start_ms=args.start_ms,
                end_ms=args.end_ms,
                observation=args.text,
                source=args.source,
                confidence=args.confidence,
                tags=tags,
            )
        )
        return 0
    finally:
        eng.close()


def _cmd_memory(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        _print_json(
            eng.query_memory(
                args.session_id,
                query=args.query,
                start_ms=args.start_ms,
                end_ms=args.end_ms,
                source=args.source,
                limit=args.limit,
            )
        )
        return 0
    finally:
        eng.close()


def _cmd_keyframes(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        _print_json(eng.list_keyframes(args.session_id, start_ms=args.start_ms, end_ms=args.end_ms, limit=args.limit))
        return 0
    finally:
        eng.close()


def _cmd_similar(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        _print_json(
            eng.find_similar_moments(
                args.session_id,
                timestamp_ms=args.timestamp_ms,
                top_k=args.top_k,
                exclude_within_ms=args.exclude_within_ms,
            )
        )
        return 0
    finally:
        eng.close()


def _cmd_understand(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        opened = eng.open_media(args.path, profile=args.profile) if args.path else None
        sid = opened["session_id"] if opened else args.session_id
        if not sid:
            raise ValueError("Provide either --path or --session-id")
        res = understand_media(
            eng,
            session_id=sid,
            provider=args.provider,
            model=args.model,
            start_ms=args.start_ms,
            end_ms=args.end_ms,
            chunk_ms=args.chunk_ms,
            max_chunks=args.max_chunks,
            language=args.language,
            record=not args.no_record,
        )
        _print_json(res)
        return 0
    finally:
        eng.close()


def _cmd_auth(args: argparse.Namespace) -> int:
    """Securely store provider API keys (4-slot Groq fallback or custom URL + key) in ~/.config/usie/.env (mode 0600)."""
    import urllib.error
    import urllib.request

    if args.auth_cmd == "setup-groq":
        updates: dict[str, str] = {}
        sys.stderr.write("Enter up to 4 free Groq API keys (hidden input; press Enter to skip any slot):\n")
        for i, var in enumerate(GROQ_KEY_VARS, start=1):
            raw = getpass.getpass(f"  Groq key slot {i}/4 ({var}): ").strip()
            if not raw:
                if i == 1:
                    continue
                break
            if "\n" in raw or " " in raw or len(raw) < 20:
                raise ValueError(f"Input does not look like a valid {var} token.")
            updates[var] = raw
        if not updates:
            raise ValueError("No Groq keys entered.")
        saved = save_user_env_vars(updates)
        _print_json({
            "ok": True,
            "provider": "groq",
            "slots_saved": list(updates.keys()),
            "total_slots_saved": len(updates),
            "saved_to": str(saved),
            "mode": "0600",
        })
        return 0

    if args.provider == "custom":
        base_raw = (args.base_url or "").strip()
        if not base_raw:
            base_raw = input("Enter custom platform API URL (e.g. https://api.openai.com/v1 or https://api.example.com/v1): ").strip()
        norm_url = validate_custom_base_url(base_raw)
        if args.from_clipboard:
            clip_bin = shutil.which("termux-clipboard-get")
            if not clip_bin:
                raise RuntimeError("termux-clipboard-get not found; omit --from-clipboard to enter securely.")
            api_key = subprocess.run([clip_bin], capture_output=True, text=True, timeout=10).stdout.strip()
        else:
            api_key = getpass.getpass("Enter CUSTOM_API_KEY (input hidden): ").strip()
        if not api_key or "\n" in api_key or " " in api_key or len(api_key) < 8:
            raise ValueError("Input does not look like a valid API key.")
        model_name = (args.model or "").strip()
        if not model_name and not args.from_clipboard:
            model_name = input("Enter optional model name (press Enter for default): ").strip()
        updates = {"CUSTOM_API_BASE_URL": norm_url, "CUSTOM_API_KEY": api_key}
        if model_name:
            updates["CUSTOM_API_MODEL"] = model_name
        saved = save_user_env_vars(updates)
        _print_json({
            "ok": True,
            "provider": "custom",
            "base_url": norm_url,
            "model": model_name or None,
            "saved_to": str(saved),
            "mode": "0600",
        })
        return 0

    env_map = {
        "gemini": "GEMINI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "groq": GROQ_KEY_VARS[max(0, min(int(args.slot) - 1, 3))],
    }
    var = env_map[args.provider]
    if args.from_clipboard:
        clip_bin = shutil.which("termux-clipboard-get")
        if not clip_bin:
            raise RuntimeError("termux-clipboard-get not found; omit --from-clipboard to enter securely.")
        raw = subprocess.run([clip_bin], capture_output=True, text=True, timeout=10).stdout.strip()
    else:
        raw = getpass.getpass(f"Enter {var} (input hidden): ").strip()
    if not raw or "\n" in raw or " " in raw or len(raw) < 20:
        raise ValueError(f"Input does not look like a valid {var} token.")

    # Verify key before saving (never prints secret or raw URL containing secret).
    if args.provider == "gemini" and not args.skip_verify:
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=20",
            headers={"x-goog-api-key": raw},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Gemini verification failed (HTTP {resp.status})")
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "ignore").replace(raw, "<REDACTED>")[:260]
            raise RuntimeError(f"Gemini key rejected (HTTP {e.code}): {msg}") from e

    saved = save_user_env_vars({var: raw})
    _print_json({"ok": True, "provider": args.provider, "var": var, "saved_to": str(saved), "mode": "0600"})
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    eng = USIEEngine(db_path=args.db)
    try:
        opened = eng.open_media(args.path, profile=args.profile) if args.path else None
        sid = opened["session_id"] if opened else args.session_id
        if not sid:
            raise ValueError("Provide either --session-id or --path")

        provider = args.provider
        if provider == "openrouter":
            adapter = OpenRouterAdapter(model=args.model or "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")
        elif provider == "gemini":
            adapter = GeminiAdapter(model=args.model or "gemini-3.5-flash-lite")
        elif provider == "opencode":
            adapter = OpenCodeCLIAdapter(model=args.model or "opencode/deepseek-v4.1-flash-free")
        elif provider == "custom":
            adapter = CustomEndpointAdapter(model=args.model, base_url=args.base_url)
        elif provider == "openai-compat":
            if not args.base_url or not args.model:
                raise ValueError("--base-url and --model are required for openai-compat")
            adapter = OpenAICompatibleAdapter(model=args.model, base_url=args.base_url, api_key=os.environ.get("OPENAI_COMPAT_API_KEY"))
        else:
            raise ValueError(f"Unknown provider: {provider}")

        res = ask_video(eng, sid, args.question, adapter, start_ms=args.start_ms, end_ms=args.end_ms, record=not args.no_record)
        res["session_id"] = sid
        _print_json(res)
        return 0
    finally:
        eng.close()


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """Measure speed, time-to-first-frame/audio, peak RSS, and verify ZERO image files written."""
    with tempfile.TemporaryDirectory(prefix="usie-bench-") as tmp:
        db = Path(tmp) / "bench.sqlite"
        eng = USIEEngine(db_path=db)
        try:
            t0 = time.monotonic()
            opened = eng.open_media(args.path, profile=args.profile, force_reanalyze=True)
            dt_s = time.monotonic() - t0
            dur_s = max(0.001, opened["media"]["duration_ms"] / 1000.0)
            # Re-open to verify content-hash cache hit.
            t1 = time.monotonic()
            cached = eng.open_media(args.path, profile=args.profile)
            cache_ms = int(round((time.monotonic() - t1) * 1000.0))
            # Check zero image/wav files written inside temp dir.
            forbidden = [
                p.name for p in Path(tmp).rglob("*")
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".wav")
            ]
            report = {
                "media": opened["media"],
                "profile": args.profile,
                "elapsed_s": round(dt_s, 3),
                "realtime_speedup": round(dur_s / max(dt_s, 0.001), 2),
                "peak_rss_mb": round(_rss_mb(), 2),
                "decode_stats": opened["decode_stats"],
                "pacing": opened["pacing"],
                "cache_hit_on_reopen": cached["cache_hit"],
                "cache_reopen_ms": cache_ms,
                "forbidden_media_files_written": forbidden,
                "zero_disk_frames_ok": len(forbidden) == 0,
            }
            _print_json(report)
            return 0 if not forbidden else 2
        finally:
            eng.close()


def _cmd_youtube_info(args: argparse.Namespace) -> int:
    target = resolve_stream_source(args.url)
    out = target.to_dict()
    if args.captions and target.caption_url:
        from ..live.sources import fetch_youtube_captions
        caps = fetch_youtube_captions(target.caption_url)
        out["caption_count"] = len(caps)
        out["caption_preview"] = caps[:8]
    _print_json(out)
    return 0


def _cmd_live(args: argparse.Namespace) -> int:
    target = resolve_stream_source(args.source)
    bidi_probe = None
    if args.mode == "bidi":
        import asyncio
        import numpy as np
        client = LiveGeminiClient(model=args.model or "models/gemini-live-1")
        # Probe WebSocket handshake + short silence chunk (falls back cleanly if unavailable).
        bidi_probe = asyncio.run(client.probe_and_stream([np.zeros(1600, dtype=np.float32)]))
    res = run_live_session(target, max_seconds=args.seconds, fps=args.fps, max_triggers=args.max_triggers)
    data = res.to_dict()
    if bidi_probe is not None:
        data["bidi_probe"] = bidi_probe
    _print_json(data)
    return 0


def _cmd_captions(args: argparse.Namespace) -> int:
    out = generate_captions(
        source=args.source,
        provider=args.provider,
        model=args.model,
        language=args.language,
        fmt=args.format,
        chunk_seconds=args.chunk_seconds,
        max_chunks=args.max_chunks,
        include_tone_tags=not args.no_tone,
        out_path=args.out,
    )
    if args.raw and out.get("captions") is not None:
        sys.stdout.write(out["captions"])
    else:
        _print_json(out)
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    out = show_media_to_agent(
        source=args.source,
        max_dim=args.max_dim,
        tiles=args.tiles,
        max_seconds=args.seconds,
        include_mp4=args.include_mp4,
        clip_seconds=args.clip_seconds,
        include_media_base64=False,
    )
    _print_json(out)
    return 0


def _cmd_atlas(args: argparse.Namespace) -> int:
    out = watch_visual_atlas(
        source=args.source,
        tiles=args.tiles,
        max_seconds=args.seconds,
        language=args.language,
        include_image_base64=False,
    )
    _print_json(out)
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    eng = USIEEngine(args.db)
    try:
        out = watch_any_video(
            source=args.source,
            engine=eng,
            seconds=args.seconds,
            clip_seconds=args.chunk_seconds,
            chunk_seconds=args.chunk_seconds,
            fps=args.fps,
            clip_fps=args.clip_fps,
            full=not args.no_full,
            max_chunks=args.max_chunks,
            include_gate=args.include_gate,
            ai=args.ai,
            provider=args.provider,
            model=args.model,
            question=args.question,
            max_triggers=args.max_triggers,
        )
        _print_json(out)
        return 0
    finally:
        eng.close()


def _cmd_models(_args: argparse.Namespace) -> int:
    _print_json(FREE_MODEL_CATALOG)
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    return serve_stdio(db_path=args.db)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="usie",
        description="Universal Sensory Intelligence Engine — zero-disk-frame synchronized video+audio perception for any AI.",
    )
    p.add_argument("--db", default=None, help="Path to SQLite memory DB (default: ~/.usie/memory.sqlite)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Verify ffmpeg, ffprobe, numpy, codecs, and optional env keys")
    sub.add_parser("models", help="List built-in free-first AI model catalog")

    po = sub.add_parser("open", help="Open and analyze a video/audio file via single-decode dual pipes")
    po.add_argument("path")
    po.add_argument("--profile", default="balanced", choices=["fast", "balanced", "detailed"])
    po.add_argument("--no-persist", action="store_true")
    po.add_argument("--force", action="store_true")

    pov = sub.add_parser("overview", help="Get session overview")
    pov.add_argument("session_id")

    psc = sub.add_parser("scan", help="Scan paginated timeline bins")
    psc.add_argument("session_id")
    psc.add_argument("--start-ms", type=int, default=0)
    psc.add_argument("--end-ms", type=int, default=None)
    psc.add_argument("--limit", type=int, default=40)

    pin = sub.add_parser("inspect", help="Zoom into a window in memory")
    pin.add_argument("session_id")
    pin.add_argument("start_ms", type=int)
    pin.add_argument("end_ms", type=int)
    pin.add_argument("--detail", default="detailed", choices=["fast", "balanced", "detailed"])
    pin.add_argument("--audio-only", action="store_true")
    pin.add_argument("--video-only", action="store_true")
    pin.add_argument("--max-samples", type=int, default=40)

    paf = sub.add_parser("affect", help="Window-specific prosody & probabilistic affect cues")
    paf.add_argument("session_id")
    paf.add_argument("--start-ms", type=int, default=0)
    paf.add_argument("--end-ms", type=int, default=None)

    pfn = sub.add_parser("find", help="Find measured events by type and confidence")
    pfn.add_argument("session_id")
    pfn.add_argument("--types", default=None, help="Comma-separated event types")
    pfn.add_argument("--min-confidence", type=float, default=0.0)
    pfn.add_argument("--start-ms", type=int, default=None)
    pfn.add_argument("--end-ms", type=int, default=None)
    pfn.add_argument("--limit", type=int, default=30)

    pcl = sub.add_parser("clip", help="Slice an in-memory encoded clip (fMP4/WebM/WAV/OGG)")
    pcl.add_argument("session_id")
    pcl.add_argument("start_ms", type=int)
    pcl.add_argument("end_ms", type=int)
    pcl.add_argument("--mode", default="av", choices=["av", "video", "audio"])
    pcl.add_argument("--format", default=None, choices=["mp4", "webm", "wav", "ogg"])
    pcl.add_argument("--max-dim", type=int, default=480)
    pcl.add_argument("--max-bytes", type=int, default=2_000_000)
    pcl.add_argument("--out", default=None, help="Optional file path to save the sliced clip")
    pcl.add_argument("--base64", action="store_true")

    prc = sub.add_parser("record", help="Record a provenance-tagged observation")
    prc.add_argument("session_id")
    prc.add_argument("start_ms", type=int)
    prc.add_argument("text")
    prc.add_argument("--end-ms", type=int, default=None)
    prc.add_argument("--source", default="user", choices=["ai", "user", "measured"])
    prc.add_argument("--confidence", type=float, default=0.8)
    prc.add_argument("--tags", default=None)

    pmm = sub.add_parser("memory", help="Query observations and events in memory")
    pmm.add_argument("session_id")
    pmm.add_argument("--query", default=None)
    pmm.add_argument("--start-ms", type=int, default=None)
    pmm.add_argument("--end-ms", type=int, default=None)
    pmm.add_argument("--source", default=None, choices=["ai", "user", "measured"])
    pmm.add_argument("--limit", type=int, default=30)

    pkf = sub.add_parser("keyframes", help="List indexed zero-disk keyframe descriptors")
    pkf.add_argument("session_id")
    pkf.add_argument("--start-ms", type=int, default=0)
    pkf.add_argument("--end-ms", type=int, default=None)
    pkf.add_argument("--limit", type=int, default=40)

    psim = sub.add_parser("similar", help="Find visually similar moments via cosine similarity")
    psim.add_argument("session_id")
    psim.add_argument("timestamp_ms", type=int)
    psim.add_argument("--top-k", type=int, default=6)
    psim.add_argument("--exclude-within-ms", type=int, default=1000)

    pund = sub.add_parser("understand", help="Full visual + exact transcript + emotion/sarcasm understanding (free Gemini / OpenRouter Omni + Groq Whisper)")
    pund.add_argument("--path", default=None)
    pund.add_argument("--session-id", default=None)
    pund.add_argument("--profile", default="balanced", choices=["fast", "balanced", "detailed"])
    pund.add_argument("--provider", default="auto", choices=["auto", "gemini", "openrouter", "groq", "custom"])
    pund.add_argument("--model", default=None)
    pund.add_argument("--start-ms", type=int, default=0)
    pund.add_argument("--end-ms", type=int, default=None)
    pund.add_argument("--chunk-ms", type=int, default=20000)
    pund.add_argument("--max-chunks", type=int, default=3)
    pund.add_argument("--language", default=None)
    pund.add_argument("--no-record", action="store_true")

    pauth = sub.add_parser("auth", help="Securely store provider keys in ~/.config/usie/.env (mode 0600)")
    pauth_sub = pauth.add_subparsers(dest="auth_cmd", required=True)
    pset = pauth_sub.add_parser("set", help="Save a provider API key (or custom platform URL + key) silently")
    pset.add_argument("provider", choices=["gemini", "openrouter", "groq", "custom"])
    pset.add_argument("--slot", type=int, default=1, choices=[1, 2, 3, 4], help="Groq key slot (1-4 fallback)")
    pset.add_argument("--base-url", default=None, help="Custom platform API URL (for provider=custom)")
    pset.add_argument("--model", default=None, help="Optional custom model name (for provider=custom)")
    pset.add_argument("--from-clipboard", action="store_true")
    pset.add_argument("--skip-verify", action="store_true")
    pauth_sub.add_parser("setup-groq", help="Interactively save up to 4 free Groq API keys with automatic fallback")

    pask = sub.add_parser("ask", help="Ask a free/compatible AI model about a session/video")
    pask.add_argument("question")
    pask.add_argument("--session-id", default=None)
    pask.add_argument("--path", default=None)
    pask.add_argument("--profile", default="balanced", choices=["fast", "balanced", "detailed"])
    pask.add_argument("--provider", default="opencode", choices=["opencode", "openrouter", "gemini", "custom", "openai-compat"])
    pask.add_argument("--model", default=None)
    pask.add_argument("--base-url", default=None)
    pask.add_argument("--start-ms", type=int, default=0)
    pask.add_argument("--end-ms", type=int, default=None)
    pask.add_argument("--no-record", action="store_true")

    pyti = sub.add_parser("youtube-info", help="Inspect public YouTube Live/VOD metadata, HLS, and captions without downloading")
    pyti.add_argument("url")
    pyti.add_argument("--captions", action="store_true")

    plv = sub.add_parser("live", help="Watch a live video stream or YouTube Live with zero downloads and smart change-gating")
    plv.add_argument("source", help="https://...m3u8, rtsp://, rtmp://, YouTube URL, or local file")
    plv.add_argument("--seconds", type=float, default=20.0)
    plv.add_argument("--fps", type=float, default=5.0)
    plv.add_argument("--max-triggers", type=int, default=25)
    plv.add_argument("--mode", default="gated", choices=["gated", "bidi"])
    plv.add_argument("--model", default=None)

    pwt = sub.add_parser("watch", help="Universal FULL continuous video watcher: YouTube Live/VOD/Shorts, Instagram public, WhatsApp/local files, HLS/RTSP/RTMP")
    pwt.add_argument("source", help="YouTube/Instagram/web URL, HLS/RTSP/RTMP stream, or downloaded/WhatsApp file path")
    pwt.add_argument("--seconds", type=float, default=60.0, help="Total duration for live streams or --ai off gate mode")
    pwt.add_argument("--chunk-seconds", "--clip-seconds", dest="chunk_seconds", type=float, default=60.0, help="Contiguous MP4 chunk length (5-60 s)")
    pwt.add_argument("--fps", type=float, default=4.0, help="SmartChangeGate scan fps (used with --ai off or --include-gate)")
    pwt.add_argument("--clip-fps", type=float, default=2.0, help="Encoded video fps sent continuously to AI (1-10)")
    pwt.add_argument("--max-chunks", type=int, default=0, help="0 = full video up to safety cap (30 chunks)")
    pwt.add_argument("--no-full", action="store_true", help="Watch only first chunk/window instead of full video")
    pwt.add_argument("--include-gate", action="store_true", help="Also run SmartChangeGate motion/cut pass")
    pwt.add_argument("--max-triggers", type=int, default=20)
    pwt.add_argument("--ai", default="auto", choices=["auto", "on", "off"])
    pwt.add_argument("--provider", default="auto", choices=["auto", "gemini", "openrouter", "custom"])
    pwt.add_argument("--model", default=None)
    pwt.add_argument("--question", default=None)

    pcap = sub.add_parser("captions", help="Generate creator-ready SRT/VTT/TXT/JSON captions with optional emotion & acoustic cue tags")
    pcap.add_argument("source", help="YouTube/Instagram/web URL, HLS/RTSP/RTMP stream, or downloaded/WhatsApp file path")
    pcap.add_argument("--format", default="srt", choices=["srt", "vtt", "txt", "json"])
    pcap.add_argument("--provider", default="auto", choices=["auto", "groq", "gemini", "custom", "youtube_captions"])
    pcap.add_argument("--model", default=None)
    pcap.add_argument("--language", default=None, help="Optional language hint (e.g. hi, en)")
    pcap.add_argument("--chunk-seconds", type=float, default=60.0)
    pcap.add_argument("--max-chunks", type=int, default=0, help="0 = full video up to safety cap (30 chunks)")
    pcap.add_argument("--no-tone", action="store_true", help="Omit [excited]/[loud]/[pause-before] tone/cue tags")
    pcap.add_argument("--out", default=None, help="Optional path to save .srt/.vtt/.txt/.json file")
    pcap.add_argument("--raw", action="store_true", help="Print raw SRT/VTT/TXT text instead of JSON envelope")

    psh = sub.add_parser("show", help="Zero-key, zero-AI bridge to show ANY image or video to host AI agents (0 disk frames)")
    psh.add_argument("source", help="Image (.png/.jpg/.webp URL/path) or any video/stream URL/path")
    psh.add_argument("--max-dim", type=int, default=1280)
    psh.add_argument("--tiles", type=int, default=16)
    psh.add_argument("--seconds", type=float, default=120.0)
    psh.add_argument("--include-mp4", action="store_true")
    psh.add_argument("--clip-seconds", type=float, default=30.0)

    prr = sub.add_parser("atlas", help="Visual Atlas Mode: in-memory full-timeline Atlas + 4-key Groq Whisper transcript (zero disk frames)")
    prr.add_argument("source", help="YouTube/Instagram/web URL, HLS/RTSP/RTMP stream, or downloaded/WhatsApp file path")
    prr.add_argument("--tiles", type=int, default=16, help="Full-timeline tiles in Atlas (4-24)")
    prr.add_argument("--seconds", type=float, default=120.0, help="Max duration for live streams")
    prr.add_argument("--language", default=None)

    pbm = sub.add_parser("benchmark", help="Benchmark single-decode speed, RSS, caching, and zero-disk invariant")
    pbm.add_argument("path")
    pbm.add_argument("--profile", default="balanced", choices=["fast", "balanced", "detailed"])

    sub.add_parser("mcp", help="Run zero-dependency stdio JSON-RPC 2.0 MCP server")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    load_user_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "doctor": _cmd_doctor,
        "models": _cmd_models,
        "open": _cmd_open,
        "overview": _cmd_overview,
        "scan": _cmd_scan,
        "inspect": _cmd_inspect,
        "affect": _cmd_affect,
        "find": _cmd_find,
        "clip": _cmd_clip,
        "record": _cmd_record,
        "memory": _cmd_memory,
        "keyframes": _cmd_keyframes,
        "similar": _cmd_similar,
        "understand": _cmd_understand,
        "auth": _cmd_auth,
        "youtube-info": _cmd_youtube_info,
        "live": _cmd_live,
        "watch": _cmd_watch,
        "atlas": _cmd_atlas,
        "show": _cmd_show,
        "captions": _cmd_captions,
        "ask": _cmd_ask,
        "benchmark": _cmd_benchmark,
        "mcp": _cmd_mcp,
    }
    try:
        return dispatch[args.cmd](args)
    except Exception as exc:
        sys.stderr.write(f"usie error: {exc}\n")
        return 1
