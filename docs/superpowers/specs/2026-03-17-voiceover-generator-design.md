# Voiceover Generator Design

## Summary

Implement `VoiceoverGenerator` in `src/voiceover/elevenlabs_tts.py` — a class that generates TTS audio via the ElevenLabs API, returns word-level timestamps derived from character-level alignment data, and estimates API cost.

## Data Model

```python
@dataclass
class WordTimestamp:
    word: str
    start_ms: int
    end_ms: int

@dataclass
class VoiceoverResult:
    audio_path: Path
    duration_seconds: float
    word_timestamps: list[WordTimestamp]
```

## Class: VoiceoverGenerator

### Constructor

```python
def __init__(self, client: ElevenLabs | None = None, voice_settings: VoiceSettings | None = None):
```

- If `client` is `None`, creates `ElevenLabs(api_key=settings.elevenlabs_api_key)`.
- `voice_settings` accepts `elevenlabs.types.VoiceSettings` (fields: `stability`, `similarity_boost`, `style`, `use_speaker_boost`, `speed`). This is the extension point for future emotion control. If `None`, ElevenLabs uses its defaults.

### generate()

```python
def generate(
    self,
    text: str,
    voice_id: str = "default",
    output_path: Path = Path("output/voiceover.mp3"),
    voice_settings: VoiceSettings | None = None,
) -> VoiceoverResult:
```

**Flow:**

1. Resolve `voice_id`: if `"default"`, use `settings.elevenlabs_voice_id`.
2. Call `client.text_to_speech.convert_with_timestamps(text=text, voice_id=voice_id, model_id="eleven_multilingual_v2", output_format="mp3_44100_128", voice_settings=voice_settings or self.voice_settings)`.
3. Validate input: raise `ValueError` if `text` is empty/whitespace-only.
4. Ensure output directory exists: `output_path.parent.mkdir(parents=True, exist_ok=True)`.
5. Decode `response.audio_base_64` (note: SDK field uses underscore before `64`) and write to `output_path`.
6. Get audio duration via `ffprobe` (already a project dependency pattern — see `tests/conftest.py`).
7. Build word timestamps:
   - **Primary path:** aggregate `response.alignment.characters`, `response.alignment.character_start_times_seconds`, and `response.alignment.character_end_times_seconds` into words. Non-space characters with contiguous indices form a word; `start_ms` = first char's start time * 1000, `end_ms` = last char's end time * 1000.
   - **Fallback path:** if `response.alignment` is `None`, split `text.split()` and distribute words evenly across `duration_seconds`.
8. Return `VoiceoverResult(audio_path=output_path, duration_seconds=duration, word_timestamps=timestamps)`.

**Per-call `voice_settings` override:** The `generate()` method accepts its own `voice_settings` that override the instance-level default. This lets callers vary emotion per-segment without creating new generator instances.

### estimate_cost()

```python
def estimate_cost(self, text: str) -> float:
```

ElevenLabs charges per character. Current rate for the "Scale" tier: ~$0.30 per 1,000 characters. Returns `len(text) * 0.0003`. The rate is a class constant `COST_PER_CHAR = 0.0003` for easy updates.

## Config Changes

In `src/config.py`, add to `Settings`:

```python
elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"  # Rachel
```

## Character-to-Word Aggregation Algorithm

Given alignment data:
```
characters:    ['H', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd']
character_start_times_seconds: [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]
character_end_times_seconds:   [0.05, 0.1, 0.15, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.65]
```

Result:
```
WordTimestamp("Hello", start_ms=0, end_ms=300)
WordTimestamp("world", start_ms=350, end_ms=650)
```

Logic: iterate characters, accumulate into current word buffer. On space (or end of array), emit a `WordTimestamp` from the buffered chars. Skip space characters themselves.

## Fallback Timestamp Distribution

When alignment data is unavailable:

```python
words = text.split()
ms_per_word = (duration_seconds * 1000) / len(words)
timestamps = [
    WordTimestamp(word=w, start_ms=int(i * ms_per_word), end_ms=int((i + 1) * ms_per_word))
    for i, w in enumerate(words)
]
```

## Dependencies

- `elevenlabs` ^1.0.0 (already in pyproject.toml, needs `poetry install`)
- `ffprobe` (already required by the project for video composition)
- No new dependencies needed.

## Tests (`tests/test_voiceover.py`)

All tests mock the ElevenLabs client — no real API calls.

1. **test_generate_with_timestamps** — mock `convert_with_timestamps` returning a response with base64 audio + alignment data. Mock `ffprobe` for duration. Assert `VoiceoverResult` fields are correct, word timestamps match expected aggregation, and audio bytes were written to `output_path`.

2. **test_generate_fallback_timestamps** — mock response with `alignment=None`. Assert words are evenly distributed across the duration.

3. **test_generate_empty_text_raises** — assert `generate("")` raises `ValueError`.

4. **test_estimate_cost** — assert `estimate_cost("hello")` returns `5 * 0.0003 = 0.0015`.

5. **test_default_voice_id** — assert that when `voice_id="default"`, the call uses `settings.elevenlabs_voice_id`.

6. **test_voice_settings_passthrough** — assert that `VoiceSettings` object is forwarded to the API call.

## Future Extension Points

- **Emotions:** `VoiceSettings` already supports `stability` and `style` parameters. A future `EmotionPreset` enum or helper could map named emotions (e.g., "excited", "calm") to specific `VoiceSettings` values.
- **Streaming:** The SDK also offers `stream_with_timestamps()` for real-time use cases. Not needed now but the class structure doesn't preclude it.
- **Multiple voices:** `voice_id` is per-call, so multi-voice scripts work out of the box.
