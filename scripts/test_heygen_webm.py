"""Probe whether a HeyGen avatar supports transparent (alpha-channel) WebM render.

Calls the v3 Create Video endpoint with output_format=webm, polls v3 status
until the render finishes, downloads the result, and inspects the pixel format
with ffprobe to confirm a real alpha channel (yuva*p) — not a yuv420p white
render.

Uses HeyGen API v3 exclusively.

Usage:
    # 1) Discover your private avatars + voices (no test render):
    python scripts/test_heygen_webm.py --list

    # 2) Test transparent render for a specific avatar look:
    python scripts/test_heygen_webm.py \\
        --avatar-id <LOOK_ID> \\
        --voice-id <VOICE_ID> \\
        [--text "..."] [--out assets/heygen_alpha_test.webm]

Requires HEYGEN_API_KEY in the environment or .env file.

v3 endpoints used:
    POST   /v3/videos                  — create render
    GET    /v3/videos/{video_id}       — poll status
    GET    /v3/avatars?ownership=private  — list custom avatar groups
    GET    /v3/avatars/looks?group_id=… — list looks (the `id` is avatar_id)
    GET    /v3/voices?type=private     — list custom voices
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API_BASE = "https://api.heygen.com"
CREATE_URL = f"{API_BASE}/v3/videos"
STATUS_URL = f"{API_BASE}/v3/videos"  # GET /v3/videos/{video_id}
LIST_GROUPS_URL = f"{API_BASE}/v3/avatars"
LIST_LOOKS_URL = f"{API_BASE}/v3/avatars/looks"
LIST_VOICES_URL = f"{API_BASE}/v3/voices"

POLL_INTERVAL_S = 5
POLL_TIMEOUT_S = 600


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
    """v3 endpoints sometimes wrap the payload in `data`, sometimes return flat."""
    if isinstance(body, dict) and "data" in body and isinstance(body["data"], (dict, list)):
        return body["data"]
    return body


def _download(url: str, out_path: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as resp, out_path.open("wb") as f:
        while chunk := resp.read(64 * 1024):
            f.write(chunk)


def _probe_pix_fmt(path: Path) -> str:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=pix_fmt",
            "-of", "default=nw=1:nk=1",
            str(path),
        ],
        text=True,
    )
    return out.strip()


def cmd_list(api_key: str) -> int:
    print("=== Private avatar groups (GET /v3/avatars?ownership=private) ===")
    status, body = _request(
        "GET", f"{LIST_GROUPS_URL}?ownership=private&limit=50", api_key
    )
    if status >= 400:
        print(f"[FAIL] HTTP {status}: {json.dumps(body, indent=2)}")
        return 1
    groups = _unwrap(body)
    if isinstance(groups, dict):
        groups = groups.get("data") or groups.get("groups") or []
    if not groups:
        print("(no private avatar groups found)")
    for g in groups:
        gid = g.get("id")
        name = g.get("name")
        gender = g.get("gender")
        looks_count = g.get("looks_count")
        print(f"  group_id={gid}  name={name!r}  gender={gender}  looks={looks_count}")

        lstatus, lbody = _request(
            "GET",
            f"{LIST_LOOKS_URL}?group_id={urllib.parse.quote(gid)}&limit=50",
            api_key,
        )
        if lstatus >= 400:
            print(f"    [looks fetch FAIL] HTTP {lstatus}: {lbody}")
            continue
        looks = _unwrap(lbody)
        if isinstance(looks, dict):
            looks = looks.get("data") or looks.get("looks") or []
        for lk in looks:
            engines = lk.get("supported_api_engines") or []
            print(
                f"    look avatar_id={lk.get('id')}  "
                f"name={lk.get('name')!r}  "
                f"type={lk.get('avatar_type')}  "
                f"engines={engines}  "
                f"default_voice_id={lk.get('default_voice_id')}"
            )

    print("\n=== Private voices (GET /v3/voices?type=private) ===")
    status, body = _request("GET", f"{LIST_VOICES_URL}?type=private&limit=50", api_key)
    if status >= 400:
        print(f"[FAIL] HTTP {status}: {json.dumps(body, indent=2)}")
        return 1
    voices = _unwrap(body)
    if isinstance(voices, dict):
        voices = voices.get("data") or voices.get("voices") or []
    if not voices:
        print("(no private voices — fall back to a public voice; rerun with --list-public-voices)")
    for v in voices:
        print(
            f"  voice_id={v.get('voice_id')}  "
            f"name={v.get('name')!r}  "
            f"language={v.get('language')}  "
            f"gender={v.get('gender')}"
        )
    return 0


def cmd_test(api_key: str, args: argparse.Namespace) -> int:
    payload = {
        "type": "avatar",
        "avatar_id": args.avatar_id,
        "script": args.text,
        "voice_id": args.voice_id,
        "output_format": "webm",
        "resolution": "720p",
        "aspect_ratio": "9:16",
    }

    print(f"POST {CREATE_URL}")
    print(f"  avatar_id={args.avatar_id} voice_id={args.voice_id} format=webm")
    status, body = _request("POST", CREATE_URL, api_key, payload)

    if status >= 400:
        print(f"\n[FAIL] HTTP {status}: {json.dumps(body, indent=2)}")
        msg = json.dumps(body).lower()
        if any(t in msg for t in ("matting", "webm", "alpha", "transparent")):
            print(
                "\n>>> This avatar likely was NOT trained with matting enabled.\n"
                ">>> Either retrain it in HeyGen with matting on, or fall back\n"
                ">>> to green-screen + chroma-key for this avatar."
            )
        return 1

    data = _unwrap(body)
    video_id = data.get("video_id") if isinstance(data, dict) else None
    if not video_id:
        print(f"[FAIL] No video_id in response: {body}")
        return 1
    print(f"  -> video_id={video_id}, polling GET {STATUS_URL}/{video_id}")

    deadline = time.time() + POLL_TIMEOUT_S
    video_url = None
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
            video_url = d.get("video_url") if isinstance(d, dict) else None
            break
        if st == "failed":
            print(f"[FAIL] Render failed: {json.dumps(d, indent=2)}")
            return 1
    else:
        print(f"[FAIL] Timed out after {POLL_TIMEOUT_S}s waiting for render")
        return 1

    if not video_url:
        print("[FAIL] No video_url in completed response")
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nDownloading -> {args.out}")
    _download(video_url, args.out)

    pix_fmt = _probe_pix_fmt(args.out)
    has_alpha = pix_fmt.startswith("yuva") or pix_fmt.startswith("rgba") or "argb" in pix_fmt
    print(f"\npix_fmt = {pix_fmt}")
    if has_alpha:
        print("[PASS] Real alpha channel present. WebM API works for this avatar.")
        return 0
    print(
        f"[FAIL] No alpha plane in output (pix_fmt={pix_fmt}).\n"
        "       HeyGen accepted the request but rendered without transparency.\n"
        "       Avatar likely needs matting retraining."
    )
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list", action="store_true",
        help="List private avatars (looks) + private voices via v3 and exit",
    )
    parser.add_argument("--avatar-id", help="HeyGen look id (use --list to find)")
    parser.add_argument("--voice-id", help="HeyGen voice_id (use --list to find)")
    parser.add_argument(
        "--text",
        default="Testing transparent background render. One two three.",
        help="Short script for the avatar to speak (keep brief — billed by length)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("assets/heygen_alpha_test.webm"),
        help="Where to save the downloaded WebM",
    )
    args = parser.parse_args()

    api_key = _load_api_key()

    if args.list:
        return cmd_list(api_key)

    if not args.avatar_id or not args.voice_id:
        parser.error("--avatar-id and --voice-id are required (or use --list)")
    return cmd_test(api_key, args)


if __name__ == "__main__":
    sys.exit(main())
