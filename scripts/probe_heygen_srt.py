"""Probe whether HeyGen v3 returns a sidecar SRT when caption.file_format=srt.

Calls POST /v3/videos with caption.file_format=srt and output_format=mp4,
polls the status endpoint until completion, then dumps the full final response
JSON so we can see exactly which subtitle fields exist.

Verified 2026-05-04: the field name is `subtitle_url` (not `caption_url` as
spec 02 originally claimed). The probe also accepts `caption_url` as a
forward-compat fallback in case HeyGen renames it back.

Outcome of this probe drives sub-spec 02 design:
  - sidecar SRT present  -> implement client.py per spec
  - no caption fields    -> add ASR fallback (whisper-large) to spec 02

Usage:
    python scripts/probe_heygen_srt.py [--avatar-id ID] [--voice-id ID] [--text "..."]

Defaults to Sophie / "Elegant Home Office Maven" avatar.
Requires HEYGEN_API_KEY in env or .env file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API_BASE = "https://api.heygen.com"
CREATE_URL = f"{API_BASE}/v3/videos"
STATUS_URL = f"{API_BASE}/v3/videos"

POLL_INTERVAL_S = 5
POLL_TIMEOUT_S = 600

DEFAULT_AVATAR_ID = "3d48fbe39a09420ca7cb645c1fde8978"  # Sophie / Elegant Home Office Maven
DEFAULT_VOICE_ID = "cVt9hRERGtNvX8ClaADs"
DEFAULT_TEXT = "Testing sidecar SRT. One two three. Done."


def _load_api_key() -> str:
    key = os.environ.get("HEYGEN_API_KEY", "").strip()
    if key:
        return key
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("HEYGEN_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("ERROR: HEYGEN_API_KEY not set (env or .env)")


def _request(method: str, url: str, api_key: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")


def _unwrap(body: dict) -> dict:
    if isinstance(body, dict) and "data" in body and isinstance(body["data"], (dict, list)):
        return body["data"]
    return body


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avatar-id", default=DEFAULT_AVATAR_ID)
    parser.add_argument("--voice-id", default=DEFAULT_VOICE_ID)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--dump", type=Path, default=Path("tmp/heygen_srt_probe_response.json"))
    args = parser.parse_args()

    api_key = _load_api_key()

    payload = {
        "type": "avatar",
        "avatar_id": args.avatar_id,
        "voice_id": args.voice_id,
        "script": args.text,
        "output_format": "mp4",
        "resolution": "720p",
        "aspect_ratio": "9:16",
        "caption": {"file_format": "srt"},
    }

    print(f"POST {CREATE_URL}")
    print(f"  avatar_id={args.avatar_id}")
    print(f"  voice_id={args.voice_id}")
    print(f"  caption.file_format=srt  output_format=mp4")
    print(f"  script={args.text!r}")
    status, body = _request("POST", CREATE_URL, api_key, payload)

    if status >= 400:
        print(f"\n[FAIL] HTTP {status}: {json.dumps(body, indent=2)}")
        return 1

    data = _unwrap(body)
    video_id = data.get("video_id") if isinstance(data, dict) else None
    if not video_id:
        print(f"[FAIL] No video_id in response: {json.dumps(body, indent=2)}")
        return 1
    print(f"  -> video_id={video_id}")
    print(f"\nPolling GET {STATUS_URL}/{video_id} every {POLL_INTERVAL_S}s ...")

    final_info: dict | None = None
    deadline = time.time() + POLL_TIMEOUT_S
    while time.time() < deadline:
        time.sleep(POLL_INTERVAL_S)
        st_code, info = _request("GET", f"{STATUS_URL}/{video_id}", api_key)
        if st_code >= 400:
            print(f"  [poll error] HTTP {st_code}: {info}")
            continue
        d = _unwrap(info)
        st = d.get("status", "unknown") if isinstance(d, dict) else "unknown"
        print(f"  status={st}")
        if st == "completed":
            final_info = d
            break
        if st == "failed":
            print(f"\n[FAIL] Render failed:\n{json.dumps(d, indent=2)}")
            return 1
    else:
        print(f"\n[FAIL] Timed out after {POLL_TIMEOUT_S}s")
        return 1

    args.dump.parent.mkdir(parents=True, exist_ok=True)
    args.dump.write_text(json.dumps(final_info, indent=2))
    print(f"\nFull completed response written to {args.dump}")

    print("\n=== VERDICT ===")
    if not isinstance(final_info, dict):
        print("[FAIL] Response not a dict; cannot inspect.")
        return 1

    keys = sorted(final_info.keys())
    print(f"Top-level keys: {keys}")
    subtitle_fields = {k: v for k, v in final_info.items() if "subtitle" in k.lower() or "caption" in k.lower() or "srt" in k.lower()}
    if subtitle_fields:
        print("Subtitle-related fields:")
        for k, v in subtitle_fields.items():
            preview = str(v)[:120] + ("..." if len(str(v)) > 120 else "")
            print(f"  {k}: {preview}")
        srt_url = final_info.get("subtitle_url") or final_info.get("caption_url")
        if srt_url:
            print(f"\n[PASS] sidecar SRT URL present (field={'subtitle_url' if final_info.get('subtitle_url') else 'caption_url'}) — sidecar path viable.")
            return 0
        print("\n[PARTIAL] Subtitle-related fields exist but no usable URL. Inspect dump.")
        return 2
    print("[FAIL] No subtitle-related fields in completed response. ASR fallback required.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
