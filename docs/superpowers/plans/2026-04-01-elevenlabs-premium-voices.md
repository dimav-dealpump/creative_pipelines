# ElevenLabs Premium Voices — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add all ~39 ElevenLabs premade voices to the pipeline with a flat alphabetical dropdown, description caption, and audio preview from API `preview_url`.

**Architecture:** A one-time script fetches all premade voices from the ElevenLabs API and writes `src/ui/static/voices.json`. The pipeline_runner loads this JSON to build `VOICE_OPTIONS`. The Streamlit sidebar shows an alphabetical dropdown, a description caption, and an `st.audio` player using each voice's `preview_url`. No runtime API calls for voice listing.

**Tech Stack:** Python, ElevenLabs API (v2/voices), Streamlit (`st.selectbox`, `st.caption`, `st.audio`), pytest

---

### Task 1: Create the voice fetch script

**Files:**
- Create: `scripts/fetch_voices.py`

- [ ] **Step 1: Create the fetch script**

```python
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
```

- [ ] **Step 2: Run the script to fetch voices**

```bash
python scripts/fetch_voices.py
```

Expected: `Saved N voices to src/ui/static/voices.json` where N is ~20-40

- [ ] **Step 3: Verify the JSON file**

```bash
python -c "import json; d=json.load(open('src/ui/static/voices.json')); print(f'{len(d)} voices'); print(d[0])"
```

Expected: Shows count and first voice object with voice_id, name, description, labels, preview_url

- [ ] **Step 4: Commit**

```bash
git add scripts/fetch_voices.py src/ui/static/voices.json
git commit -m "feat: add voice fetch script and voices.json cache"
```

---

### Task 2: Update voice registry in pipeline_runner.py

**Files:**
- Modify: `src/ui/pipeline_runner.py:7-8, 55-57, 44, 479-481`
- Test: `tests/test_pipeline_runner.py:72-83`

- [ ] **Step 1: Write failing tests for the new voice loading**

Add to `tests/test_pipeline_runner.py` — replace the existing `test_get_voice_options` and `test_voice_options_returns_copy` tests, and add new tests:

```python
# In class TestOptionAccessors:

    def test_get_voice_options_loads_from_json(self):
        runner, _ = _make_runner()
        voices = runner.get_voice_options()
        # Should have many voices, not just 1
        assert len(voices) > 1
        # Each value is a voice_id string
        for name, vid in voices.items():
            assert isinstance(name, str) and name
            assert isinstance(vid, str) and vid

    def test_voice_options_returns_copy(self):
        runner, _ = _make_runner()
        v1 = runner.get_voice_options()
        v1["Fake"] = "xxx"
        v2 = runner.get_voice_options()
        assert "Fake" not in v2

    def test_get_voice_meta_returns_metadata(self):
        runner, _ = _make_runner()
        from src.ui.pipeline_runner import get_voice_meta
        voices = runner.get_voice_options()
        first_name = next(iter(voices))
        meta = get_voice_meta(first_name)
        assert meta is not None
        assert "voice_id" in meta
        assert "description" in meta
        assert "preview_url" in meta

    def test_get_voice_meta_unknown_returns_none(self):
        from src.ui.pipeline_runner import get_voice_meta
        assert get_voice_meta("Nonexistent Voice 999") is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_pipeline_runner.py::TestOptionAccessors -v`
Expected: FAIL — `get_voice_meta` does not exist, voice count is 1

- [ ] **Step 3: Update pipeline_runner.py — replace VOICE_OPTIONS with JSON loader**

In `src/ui/pipeline_runner.py`, add `json` to imports (line 7-8 area):

```python
import json
```

Replace lines 55-57 (the hardcoded `VOICE_OPTIONS`):

```python
def _load_voices() -> list[dict]:
    """Load voice metadata from the static JSON cache."""
    path = Path(__file__).parent / "static" / "voices.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Voice cache not found at {path}. "
            "Run: python scripts/fetch_voices.py"
        )
    with open(path) as f:
        return json.load(f)


_VOICES: list[dict] = _load_voices()
VOICE_OPTIONS: dict[str, str] = {v["name"]: v["voice_id"] for v in _VOICES}


def get_voice_meta(name: str) -> dict | None:
    """Look up full metadata for a voice by display name."""
    return next((v for v in _VOICES if v["name"] == name), None)
```

Update `__all__` (line 44) to add `get_voice_meta`:

```python
__all__ = [
    "PipelineRunner",
    "VOICE_OPTIONS",
    "TTS_MODEL_OPTIONS",
    "get_voice_meta",
    "CreativeBrief",
    ...
]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_pipeline_runner.py::TestOptionAccessors -v`
Expected: All PASS

- [ ] **Step 5: Run full test suite**

Run: `pytest --tb=short -q`
Expected: All pass

- [ ] **Step 6: Commit**

```bash
git add src/ui/pipeline_runner.py tests/test_pipeline_runner.py
git commit -m "feat: load voice options from voices.json cache"
```

---

### Task 3: Update UI — voice description and audio preview

**Files:**
- Modify: `src/ui/app.py:84-85`
- Modify: `src/ui/views/generate.py:12, 124-125`

- [ ] **Step 1: Update the sidebar in app.py**

Replace lines 84-85 in `src/ui/app.py`:

```python
    voice_names = list(runner.get_voice_options().keys())
    st.sidebar.selectbox("Voice", voice_names, key="voice_name")
```

With:

```python
    from src.ui.pipeline_runner import get_voice_meta

    voice_names = list(runner.get_voice_options().keys())
    st.sidebar.selectbox("Voice", voice_names, key="voice_name")

    _voice_meta = get_voice_meta(st.session_state.get("voice_name", voice_names[0]))
    if _voice_meta:
        st.sidebar.caption(_voice_meta["description"])
        if _voice_meta.get("preview_url"):
            st.sidebar.audio(_voice_meta["preview_url"])
```

- [ ] **Step 2: Update generate.py — fix the default voice fallback**

In `src/ui/views/generate.py`, update the import at line 12 to include `get_voice_meta`:

```python
from src.ui.pipeline_runner import (
    CreativeBrief, PipelineRunner, ScriptSegment, StyleConfig, VOICE_OPTIONS, TTS_MODEL_OPTIONS,
    get_voice_meta,
)
```

Update lines 124-125 in `_build_brief()` — the voice fallback. Replace:

```python
    voice_name = st.session_state.get("voice_name", "Test Voice")
    voice_id = VOICE_OPTIONS.get(voice_name, "8PPRuSWFeWFHOif8A4dJ")
```

With:

```python
    voice_name = st.session_state.get("voice_name", next(iter(VOICE_OPTIONS), "Rachel"))
    voice_id = VOICE_OPTIONS.get(voice_name, "21m00Tcm4TlvDq8ikWAM")
```

This changes the fallback from the old "Test Voice" to the first voice in the JSON (or Rachel's ID as ultimate fallback).

- [ ] **Step 3: Manually verify the UI**

```bash
streamlit run src/ui/app.py
```

Expected:
- Voice dropdown shows all voices alphabetically
- Selecting a voice shows its description as a caption
- An audio player appears with the voice preview
- Changing the voice updates the description and audio

- [ ] **Step 4: Commit**

```bash
git add src/ui/app.py src/ui/views/generate.py
git commit -m "feat(ui): voice selector with descriptions and audio previews"
```

---

### Task 4: Update documentation

**Files:**
- Modify: `docs/ARCHITECTURE.md`
- Modify: `.env.example`

- [ ] **Step 1: Update ARCHITECTURE.md**

In the voiceover/config section, add a note about `voices.json`:

> Voice metadata (names, IDs, descriptions, preview URLs) is cached in `src/ui/static/voices.json`, generated by `scripts/fetch_voices.py` from the ElevenLabs API. The UI loads this file at startup to populate the voice selector.

- [ ] **Step 2: Update .env.example**

Add a comment about the voice fetch script:

```
# Voice ID — run `python scripts/fetch_voices.py` to see all available voices
ELEVENLABS_VOICE_ID=21m00Tcm4TlvDq8ikWAM
```

- [ ] **Step 3: Commit**

```bash
git add docs/ARCHITECTURE.md .env.example
git commit -m "docs: document voice cache and fetch script"
```
