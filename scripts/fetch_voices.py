# scripts/fetch_voices.py
"""Fetch ElevenLabs premade voices and save to voices.json.

Usage: python scripts/fetch_voices.py
Requires ELEVENLABS_API_KEY in .env or environment.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests


def _description_from_labels(labels: dict) -> str:
    """Build a human-readable description from label dict."""
    parts = []
    if labels.get("age"):
        parts.append(labels["age"].capitalize())
    if labels.get("accent"):
        parts.append(labels["accent"].capitalize())
    if labels.get("gender"):
        parts.append(labels["gender"])
    if labels.get("use_case"):
        parts.append(f"— {labels['use_case']}")
    return " ".join(parts) if parts else "ElevenLabs voice"


def main() -> None:
    api_key = os.environ.get("ELEVENLABS_API_KEY", "")
    if not api_key:
        # Try loading from .env
        env_path = Path(__file__).resolve().parent.parent / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.startswith("ELEVENLABS_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip("'\"")
    if not api_key:
        print("ERROR: ELEVENLABS_API_KEY not set. Set it in .env or environment.")
        sys.exit(1)

    print("Fetching voices from ElevenLabs API...")
    voices: list[dict] = []
    next_token: str | None = None

    while True:
        params: dict = {
            "page_size": 100,
            "voice_type": "default",
        }
        if next_token:
            params["next_page_token"] = next_token

        resp = requests.get(
            "https://api.elevenlabs.io/v2/voices",
            headers={"xi-api-key": api_key},
            params=params,
        )
        resp.raise_for_status()
        data = resp.json()

        for v in data.get("voices", []):
            labels = v.get("labels", {})
            description = v.get("description") or _description_from_labels(labels)
            voices.append({
                "voice_id": v["voice_id"],
                "name": v["name"],
                "description": description,
                "labels": labels,
                "preview_url": v.get("preview_url", ""),
            })

        if not data.get("has_more"):
            break
        next_token = data.get("next_page_token")

    # Sort alphabetically by name
    voices.sort(key=lambda v: v["name"].lower())

    out_path = Path(__file__).resolve().parent.parent / "src" / "ui" / "static" / "voices.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(voices, indent=2) + "\n")
    print(f"Saved {len(voices)} voices to {out_path}")


if __name__ == "__main__":
    main()
