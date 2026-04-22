"""Gemini video-understanding prototype — proof of encoding upgrade.

For 8 representative test_amazon_ugc clips, upload each to Gemini File API,
call gemini-2.5-pro with a structured JSON prompt, and save the results.

This is a throwaway experiment in the script-aware-assembly branch. The
decision memo (docs/superpowers/specs/2026-04-13-gemini-encoding-prototype-results.md)
interprets the output and decides whether to adopt Gemini encoding in the
main architecture.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path("/Users/Dmytro/PycharmProjects/creative_pipeline")
load_dotenv(ROOT / ".env")

CLIPS: list[tuple[str, str]] = [
    ("10a9d0b9", "assets/scenes/97290f78-c305-48ca-921b-fe345eafa600_scene_000.mp4"),
    ("66a09646", "assets/scenes/a3225532-c748-49a8-9326-d8c032445a18_scene_012.mp4"),
    ("97cfa913", "assets/scenes/7ac0a4d7-7ba2-44f1-b9fa-08fa251b27db_scene_004.mp4"),
    ("34c6dd41", "assets/scenes/4a02793d-c711-4af4-9bd4-7d59ecaf4bc2_scene_001.mp4"),
    ("b8c66010", "assets/scenes/8e2f3a4e-96f0-478a-9d70-be453dac54e2_scene_001.mp4"),
    ("6da26b3b", "assets/scenes/b26445fb-6c1e-4714-b0ac-3288945f8b03_scene_008.mp4"),
    ("b1022970", "assets/scenes/b65faa3a-c882-44fa-99c6-0c6d257f95dd_scene_003.mp4"),
    ("c29423cc", "assets/scenes/c4899ef7-2221-4eae-922f-8b5a62ba4901_scene_001.mp4"),
]

PROMPT = """You are an asset metadata generator for an automated UGC ad pipeline.
Watch the video clip and return a single JSON object with EXACTLY these fields:

{
  "shot_type": one of ["talking_head", "outfit_try_on", "phone_app_screen",
                        "flat_lay_board", "detail_shot", "b_roll", "other"],
  "scene_description": "1-2 sentence neutral description of what is on screen",
  "subjects": ["list", "of", "subjects visible"],
  "actions": "what is happening, including rough timing cues inside the clip",
  "objects": ["notable", "objects"],
  "mood": "one short adjective phrase",
  "camera_angle": "e.g. medium shot / close-up / wide / overhead",
  "dominant_colors": ["top 3 colors"],
  "text_on_screen": "any burned-in text visible, or empty string",
  "usable_sub_windows": [
    {"start_ms": 0, "end_ms": 0, "why": "what makes this window strong for assembly"}
  ],
  "narrative_beats_it_could_serve": [
    "2-4 example voiceover phrases this clip could visually support"
  ]
}

Be concrete and honest. If the clip is uninformative, say so in scene_description.
Return ONLY the JSON, no prose, no markdown fences.
"""

GENERATION_CONFIG = types.GenerateContentConfig(
    temperature=0.2,
    response_mime_type="application/json",
)


@dataclass
class ClipResult:
    short_id: str
    path: str
    duration_s: float
    gemini_json: dict | None
    error: str | None
    upload_s: float
    generate_s: float


def probe_duration(path: Path) -> float:
    import subprocess
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def run_one(client: genai.Client, short_id: str, rel_path: str) -> ClipResult:
    full = ROOT / rel_path
    dur = probe_duration(full)
    print(f"[{short_id}] {rel_path} ({dur:.2f}s)", flush=True)

    t0 = time.time()
    try:
        uploaded = client.files.upload(file=str(full))
        # Gemini requires file to be ACTIVE before use
        while uploaded.state and uploaded.state.name == "PROCESSING":
            time.sleep(1.0)
            uploaded = client.files.get(name=uploaded.name)
        upload_s = time.time() - t0
    except Exception as exc:
        return ClipResult(short_id, rel_path, dur, None, f"upload: {exc}", 0, 0)

    t1 = time.time()
    try:
        resp = client.models.generate_content(
            model="gemini-2.5-pro",
            contents=[uploaded, PROMPT],
            config=GENERATION_CONFIG,
        )
        generate_s = time.time() - t1
        raw = resp.text or ""
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            raw_stripped = raw.strip().lstrip("```json").lstrip("```").rstrip("```")
            parsed = json.loads(raw_stripped)
        return ClipResult(short_id, rel_path, dur, parsed, None, upload_s, generate_s)
    except Exception as exc:
        return ClipResult(short_id, rel_path, dur, None, f"generate: {exc}", upload_s, 0)
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY not set", file=sys.stderr)
        return 1

    client = genai.Client(api_key=api_key)
    results: list[ClipResult] = []
    for short_id, rel_path in CLIPS:
        r = run_one(client, short_id, rel_path)
        results.append(r)
        if r.error:
            print(f"  ERROR: {r.error}", flush=True)
        else:
            st = r.gemini_json.get("shot_type")
            desc = r.gemini_json.get("scene_description", "")[:80]
            print(f"  shot_type={st} upload={r.upload_s:.1f}s gen={r.generate_s:.1f}s", flush=True)
            print(f"  desc: {desc}", flush=True)

    out = Path(__file__).parent.parent / "docs" / "superpowers" / "specs" / "gemini_prototype_raw.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        [
            {
                "short_id": r.short_id,
                "path": r.path,
                "duration_s": r.duration_s,
                "upload_s": r.upload_s,
                "generate_s": r.generate_s,
                "error": r.error,
                "gemini": r.gemini_json,
            }
            for r in results
        ],
        indent=2,
    ))
    print(f"\nWrote {out}")
    return 0 if all(r.error is None for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
