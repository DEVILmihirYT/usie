"""End-to-end stdio JSON-RPC 2.0 MCP protocol test (strict stdout isolation)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_mcp_stdio_all_9_tools(tmp_path: Path) -> None:
    mp4 = tmp_path / "mcp_test.mp4"
    r = subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=3:size=160x120:rate=15",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(mp4),
        ],
        capture_output=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()

    db = tmp_path / "mcp.sqlite"
    proc = subprocess.Popen(
        [sys.executable, "-m", "usie", "--db", str(db), "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin and proc.stdout

    def rpc(msg_id, method, params=None):
        req = {"jsonrpc": "2.0", "method": method}
        if msg_id is not None:
            req["id"] = msg_id
        if params is not None:
            req["params"] = params
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        if msg_id is None:
            return None
        line = proc.stdout.readline()
        assert line, f"EOF waiting for {method}"
        # Strict JSON parse guarantees zero stray print() output on stdout!
        resp = json.loads(line)
        assert resp.get("id") == msg_id
        return resp

    try:
        init = rpc(1, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}})
        assert init["result"]["serverInfo"]["name"] == "usie"
        rpc(None, "notifications/initialized")
        assert rpc(2, "ping")["result"] == {}

        tools = rpc(3, "tools/list")["result"]["tools"]
        names = [t["name"] for t in tools]
        assert names == [
            "open_media",
            "get_overview",
            "scan_timeline",
            "inspect_window",
            "get_audio_affect",
            "get_media_clip_info",
            "find_moments",
            "find_similar_moments",
            "record_observation",
            "understand_media",
            "watch_live_stream",
            "watch_any_video",
            "watch_visual_atlas",
            "query_memory",
        ]

        def call(cid, tname, args):
            resp = rpc(cid, "tools/call", {"name": tname, "arguments": args})
            assert resp["result"]["isError"] is False, resp
            return json.loads(resp["result"]["content"][0]["text"])

        op = call(4, "open_media", {"path": str(mp4), "profile": "fast"})
        sid = op["session_id"]
        assert sid.startswith("usie_")
        assert call(5, "get_overview", {"session_id": sid})["media"]["has_audio"] is True
        assert call(6, "scan_timeline", {"session_id": sid, "limit": 5})["returned"] >= 1
        assert call(7, "inspect_window", {"session_id": sid, "start_ms": 0, "end_ms": 1500, "detail": "fast"})["detail"] == "fast"
        assert call(8, "get_audio_affect", {"session_id": sid, "start_ms": 0, "end_ms": 1500})["affect"]["valence"]["value"] is None

        clip_meta = call(9, "get_media_clip_info", {"session_id": sid, "start_ms": 0, "end_ms": 1000, "include_base64": False})
        assert "data_url" not in clip_meta and clip_meta["byte_size"] > 500
        clip_b64 = call(10, "get_media_clip_info", {"session_id": sid, "start_ms": 0, "end_ms": 1000, "include_base64": True})
        assert clip_b64["data_url"].startswith("data:video/mp4;base64,")

        call(11, "find_moments", {"session_id": sid, "limit": 10})
        sim = call(12, "find_similar_moments", {"session_id": sid, "timestamp_ms": 0, "top_k": 3})
        assert sim["descriptor"] == "visual_signature_v1"
        rec = call(13, "record_observation", {"session_id": sid, "start_ms": 500, "observation": "Color bars visible", "tags": ["bars"]})
        assert rec["source"] == "ai"
        qm = call(14, "query_memory", {"session_id": sid, "query": "bars"})
        assert len(qm["observations"]) == 1

        rr_resp = rpc(16, "tools/call", {"name": "watch_visual_atlas", "arguments": {"source": str(mp4), "tiles": 6}})
        assert rr_resp["result"]["isError"] is False, rr_resp
        rr_blocks = rr_resp["result"]["content"]
        assert len(rr_blocks) == 2
        assert rr_blocks[0]["type"] == "text" and rr_blocks[1]["type"] == "image"
        assert rr_blocks[1]["mimeType"] == "image/jpeg" and len(rr_blocks[1]["data"]) > 500
        rr_meta = json.loads(rr_blocks[0]["text"])
        assert rr_meta["zero_disk_frames"] is True and rr_meta["atlas"]["tile_count"] >= 4
        assert list(tmp_path.rglob("*.jpg")) == [] and list(tmp_path.rglob("*.png")) == []

        bad = rpc(15, "tools/call", {"name": "nonexistent_tool", "arguments": {}})
        assert bad["result"]["isError"] is True
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
        assert proc.returncode == 0
