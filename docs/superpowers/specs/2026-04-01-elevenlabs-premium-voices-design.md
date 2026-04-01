# ElevenLabs Premium Voices Design

## Problem

The voice selector currently has a single hardcoded "Test Voice". Users need access
to the full set of ElevenLabs premade voices (~39) with enough context (description,
audio preview) to choose the right voice for their ad/narration.

## Decision Summary

- Include **all premade/default ElevenLabs voices**
- **Flat alphabetical dropdown** with description caption and audio preview
- Voice metadata fetched **once via script**, saved as a static JSON file
- No runtime API dependency for voice listing

## Components

### 1. Fetch Script — `scripts/fetch_voices.py`

One-time script that calls the ElevenLabs API and writes `src/ui/static/voices.json`.

**API call:** `GET https://api.elevenlabs.io/v2/voices?voice_type=default&page_size=100`

**Output schema** (`voices.json`):
```json
[
  {
    "voice_id": "21m00Tcm4TlvDq8ikWAM",
    "name": "Rachel",
    "description": "Calm, young American female",
    "labels": {"gender": "female", "age": "young", "accent": "american"},
    "preview_url": "https://..."
  }
]
```

Sorted alphabetically by name. The script requires `ELEVENLABS_API_KEY` env var.
If the voice has no description, synthesize one from labels (e.g. "Young American female").

### 2. Voice Registry — `src/ui/pipeline_runner.py`

Replace the hardcoded `VOICE_OPTIONS` dict:

```python
# Before
VOICE_OPTIONS: dict[str, str] = {
    "Test Voice": "8PPRuSWFeWFHOif8A4dJ",
}

# After
def _load_voices() -> list[dict]:
    path = Path(__file__).parent / "static" / "voices.json"
    with open(path) as f:
        return json.load(f)

_VOICES: list[dict] = _load_voices()
VOICE_OPTIONS: dict[str, str] = {v["name"]: v["voice_id"] for v in _VOICES}
```

Add a helper to look up metadata:

```python
def get_voice_meta(name: str) -> dict | None:
    return next((v for v in _VOICES if v["name"] == name), None)
```

### 3. UI Changes — `src/ui/app.py`

Current sidebar voice section (lines ~84-85):
```python
voice_names = PipelineRunner.get_voice_options()
selected_voice = st.selectbox("Voice", voice_names, key="voice_name")
```

Updated:
```python
voice_names = PipelineRunner.get_voice_options()
selected_voice = st.selectbox("Voice", voice_names, key="voice_name")

# Show description and audio preview for selected voice
meta = get_voice_meta(selected_voice)
if meta:
    st.caption(meta["description"])
    if meta.get("preview_url"):
        st.audio(meta["preview_url"])
```

### 4. Files Unchanged

- `src/voiceover/elevenlabs_tts.py` — already accepts any `voice_id` string
- `src/pipeline/brief_processor.py` — `CreativeBrief.voice_id` already threaded
- `src/pipeline/stage1.py` — passes `voice_id` through to generator
- `src/cli.py` — `--voice-id` already accepts arbitrary IDs
- `src/config.py` — `elevenlabs_voice_id` default (Rachel) stays as fallback

### 5. Tests

- Update `test_pipeline_runner.py` to mock `_load_voices()` or the JSON file
- Test that `VOICE_OPTIONS` is built correctly from sample JSON
- Test that `get_voice_meta` returns correct metadata

## Data Flow

```
scripts/fetch_voices.py
    ↓ (one-time, writes file)
src/ui/static/voices.json  (committed to repo)
    ↓ (loaded at import)
pipeline_runner.py: VOICE_OPTIONS dict + get_voice_meta()
    ↓
app.py sidebar:
    st.selectbox → voice name
    st.caption   → description
    st.audio     → preview_url
    ↓ (voice_id from VOICE_OPTIONS)
CreativeBrief.voice_id → pipeline → VoiceoverGenerator.generate(voice_id=...)
```

## Edge Cases

- **voices.json missing**: `_load_voices()` raises `FileNotFoundError` with a clear
  message telling the user to run `scripts/fetch_voices.py`
- **No preview_url**: Skip `st.audio()`, just show description
- **No description**: Synthesize from labels in the fetch script
- **API key not set**: Fetch script exits with clear error message
