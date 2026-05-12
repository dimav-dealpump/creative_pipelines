"""Probe HeyGen avatar handling: list looks, render a short test, try field aliases.

Answers the question "is what we send as `avatar_id` actually a look-id, and
does HeyGen also accept the field name `avatar_look_id`?" by making real API
calls against your HeyGen account.

Usage:
    # 1. List the looks visible on your account (find your look-id)
    python scripts/probe_heygen_avatar.py --list

    # 2. Render a 1-sentence test with the canonical `avatar_id` field
    python scripts/probe_heygen_avatar.py --avatar-id <ID> [--voice-id <ID>]

    # 3. Try the alias field name to see if HeyGen v3 accepts it
    python scripts/probe_heygen_avatar.py --avatar-id <ID> --field-name avatar_look_id

Each render prints (a) the POST payload, (b) the HTTP status of create, (c) the
final status payload (showing video_url + subtitle_url). On error the response
body is dumped verbatim so you see HeyGen's complaint.

Requires HEYGEN_API_KEY in env or .env file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API_BASE = "https://api.heygen.com"
LIST_URL = f"{API_BASE}/v2/avatars"
CREATE_URL = f"{API_BASE}/v3/videos"
STATUS_URL_BASE = f"{API_BASE}/v3/videos"

POLL_INTERVAL_S = 5
POLL_TIMEOUT_S = 600
DEFAULT_VOICE_ID = "cVt9hRERGtNvX8ClaADs"
DEFAULT_TEXT = "Testing avatar field. One two three. Done."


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


def _request(
    method: str, url: str, api_key: str, payload: dict | None = None,
) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8") or "{}"
            return resp.status, json.loads(body)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8") or "{}"
        try:
            return e.code, json.loads(body)
        except json.JSONDecodeError:
            return e.code, {"_raw": body}


def _unwrap(body: dict) -> dict | list:
    if isinstance(body, dict) and "data" in body and isinstance(body["data"], (dict, list)):
        return body["data"]
    return body


def cmd_list(api_key: str, limit: int) -> int:
    print(f"GET {LIST_URL}")
    status, body = _request("GET", LIST_URL, api_key)
    print(f"  HTTP {status}")
    if status >= 400:
        print(json.dumps(body, indent=2))
        return 1
    data = _unwrap(body)
    avatars = data.get("avatars") if isinstance(data, dict) else data
    if not isinstance(avatars, list):
        print("unexpected response shape:")
        print(json.dumps(body, indent=2))
        return 1
    print(f"  {len(avatars)} avatar look(s) returned (showing up to {limit}):")
    for a in avatars[:limit]:
        if not isinstance(a, dict):
            continue
        print(
            f"  - avatar_id={a.get('avatar_id')}  "
            f"name={a.get('avatar_name')!r}  "
            f"gender={a.get('gender')}  "
            f"premium={a.get('premium')}"
        )
    print()
    print("Note: 'avatar_id' in this list IS the look-id. That value is what")
    print("you pass to POST /v3/videos in either `avatar_id` or `avatar_look_id`.")
    return 0


def _build_payload(
    *, avatar_id: str, voice_id: str, text: str, field_name: str,
) -> dict:
    return {
        "type": "avatar",
        field_name: avatar_id,
        "voice_id": voice_id,
        "script": text,
        "output_format": "mp4",
        "resolution": "1080p",
        "aspect_ratio": "9:16",
        "caption": {"file_format": "srt"},
    }


def cmd_render(
    api_key: str, *, avatar_id: str, voice_id: str, text: str, field_name: str,
    poll: bool,
) -> int:
    payload = _build_payload(
        avatar_id=avatar_id, voice_id=voice_id, text=text, field_name=field_name,
    )
    print(f"POST {CREATE_URL}")
    print(f"  field_name={field_name!r}")
    print(f"  payload={json.dumps(payload, indent=2)}")

    status, body = _request("POST", CREATE_URL, api_key, payload)
    print(f"  HTTP {status}")
    print(f"  response={json.dumps(body, indent=2)}")

    if status >= 400:
        print()
        if field_name == "avatar_look_id" and status == 400:
            print("HeyGen rejected `avatar_look_id` — stick with `avatar_id`.")
        elif field_name == "avatar_id" and status == 400:
            print("HeyGen rejected `avatar_id` for this look — try `avatar_look_id`")
            print("or verify the ID is a look-id (not a group-id).")
        return 1

    data = _unwrap(body)
    video_id = data.get("video_id") if isinstance(data, dict) else None
    if not video_id:
        print("no video_id in create response — cannot poll.")
        return 1
    print(f"  video_id={video_id}")

    if not poll:
        print("(--no-poll set; skipping status polling)")
        return 0

    print()
    print(f"Polling GET {STATUS_URL_BASE}/{video_id} every {POLL_INTERVAL_S}s "
          f"(timeout {POLL_TIMEOUT_S}s)...")
    start = time.monotonic()
    while True:
        elapsed = time.monotonic() - start
        if elapsed > POLL_TIMEOUT_S:
            print(f"  TIMEOUT after {elapsed:.0f}s")
            return 1
        status_url = f"{STATUS_URL_BASE}/{urllib.parse.quote(video_id, safe='')}"
        st, sb = _request("GET", status_url, api_key)
        sdata = _unwrap(sb) if isinstance(sb, dict) else sb
        if not isinstance(sdata, dict):
            print(f"  unexpected status payload: {sb!r}")
            return 1
        cur = sdata.get("status", "unknown")
        print(f"  [{elapsed:5.0f}s] status={cur}")
        if cur == "completed":
            print()
            print("FINAL PAYLOAD:")
            print(json.dumps(sdata, indent=2))
            print()
            print(f"video_url    = {sdata.get('video_url')}")
            print(f"subtitle_url = {sdata.get('subtitle_url')}")
            return 0
        if cur == "failed":
            print()
            print("RENDER FAILED. Full payload:")
            print(json.dumps(sdata, indent=2))
            return 1
        time.sleep(POLL_INTERVAL_S)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--list", action="store_true",
                        help="List avatar looks visible on the account and exit")
    parser.add_argument("--list-limit", type=int, default=30,
                        help="Max looks to print when --list (default 30)")
    parser.add_argument("--avatar-id", default=None,
                        help="Look-id to render with (required unless --list)")
    parser.add_argument("--voice-id", default=DEFAULT_VOICE_ID)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument(
        "--field-name", default="avatar_id",
        choices=("avatar_id", "avatar_look_id"),
        help="Which field name to send the look-id under (default avatar_id, "
             "matches src/smm/heygen/client.py). Use avatar_look_id to probe "
             "whether HeyGen v3 accepts the alias.",
    )
    parser.add_argument("--no-poll", action="store_true",
                        help="Submit create only; don't wait for render to finish")
    args = parser.parse_args()

    api_key = _load_api_key()

    if args.list:
        return cmd_list(api_key, args.list_limit)

    if not args.avatar_id:
        parser.error("--avatar-id is required (or pass --list)")

    return cmd_render(
        api_key,
        avatar_id=args.avatar_id,
        voice_id=args.voice_id,
        text=args.text,
        field_name=args.field_name,
        poll=not args.no_poll,
    )


if __name__ == "__main__":
    sys.exit(main())
