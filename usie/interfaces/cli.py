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

from ..adapters import (
    FREE_MODEL_CATALOG,
    GeminiAdapter,
    OpenAICompatibleAdapter,
    OpenCodeCLIAdapter,
    OpenRouterAdapter,
    ask_video,
)
from ..core.engine import USIEEngine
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

    checks: dict[str, object] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "opencode_cli": shutil.which("opencode"),
        "encoders": {},
        "optional_env_keys_present": {
            "OPENROUTER_API_KEY": bool(os.environ.get("OPENROUTER_API_KEY")),
            "GEMINI_API_KEY": bool(os.environ.get("GEMINI_API_KEY")),
            "GROQ_API_KEY": bool(os.environ.get("GROQ_API_KEY")),
        },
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
            adapter = GeminiAdapter(model=args.model or "gemini-2.5-flash")
        elif provider == "opencode":
            adapter = OpenCodeCLIAdapter(model=args.model or "opencode/deepseek-v4.1-flash-free")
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

    pask = sub.add_parser("ask", help="Ask a free/compatible AI model about a session/video")
    pask.add_argument("question")
    pask.add_argument("--session-id", default=None)
    pask.add_argument("--path", default=None)
    pask.add_argument("--profile", default="balanced", choices=["fast", "balanced", "detailed"])
    pask.add_argument("--provider", default="opencode", choices=["opencode", "openrouter", "gemini", "openai-compat"])
    pask.add_argument("--model", default=None)
    pask.add_argument("--base-url", default=None)
    pask.add_argument("--start-ms", type=int, default=0)
    pask.add_argument("--end-ms", type=int, default=None)
    pask.add_argument("--no-record", action="store_true")

    pbm = sub.add_parser("benchmark", help="Benchmark single-decode speed, RSS, caching, and zero-disk invariant")
    pbm.add_argument("path")
    pbm.add_argument("--profile", default="balanced", choices=["fast", "balanced", "detailed"])

    sub.add_parser("mcp", help="Run zero-dependency stdio JSON-RPC 2.0 MCP server")
    return p


def main(argv: Optional[list[str]] = None) -> int:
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
        "ask": _cmd_ask,
        "benchmark": _cmd_benchmark,
        "mcp": _cmd_mcp,
    }
    try:
        return dispatch[args.cmd](args)
    except Exception as exc:
        sys.stderr.write(f"usie error: {exc}\n")
        return 1
