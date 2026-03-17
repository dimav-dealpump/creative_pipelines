# Voiceover Generator Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement `VoiceoverGenerator` class that generates TTS audio via ElevenLabs API with word-level timestamps.

**Architecture:** A single module `src/voiceover/elevenlabs_tts.py` containing dataclasses (`WordTimestamp`, `VoiceoverResult`) and `VoiceoverGenerator` class. The generator wraps the ElevenLabs SDK's `convert_with_timestamps` endpoint, aggregates character-level alignment into word timestamps, and falls back to even distribution when alignment is unavailable. Duration detection uses `ffprobe`.

**Tech Stack:** Python 3.11+, elevenlabs SDK ^1.0.0, pydantic-settings, pytest, ffprobe

**Spec:** `docs/superpowers/specs/2026-03-17-voiceover-generator-design.md`

---

## File Structure

| File | Action | Responsibility |
|------|--------|---------------|
| `src/config.py` | Modify | Add `elevenlabs_voice_id` setting |
| `src/voiceover/elevenlabs_tts.py` | Create | `WordTimestamp`, `VoiceoverResult`, `VoiceoverGenerator` |
| `src/voiceover/__init__.py` | Modify | Re-export public API |
| `tests/test_voiceover.py` | Create | All voiceover tests |

---

### Task 1: Install dependencies and add config

**Files:**
- Modify: `src/config.py:7` (add `elevenlabs_voice_id` field after `elevenlabs_api_key`)

- [ ] **Step 1: Install elevenlabs package**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry install`
Expected: All dependencies resolve including elevenlabs ^1.0.0

- [ ] **Step 2: Add `elevenlabs_voice_id` to config**

In `src/config.py`, add after line 7 (`elevenlabs_api_key: str = ""`):

```python
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"  # Rachel
```

- [ ] **Step 3: Verify config loads**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run python -c "from src.config import settings; print(settings.elevenlabs_voice_id)"`
Expected: `21m00Tcm4TlvDq8ikWAM`

- [ ] **Step 4: Commit**

```bash
git add src/config.py
git commit -m "feat: add elevenlabs_voice_id to config"
```

---

### Task 2: Create dataclasses and estimate_cost (TDD)

**Files:**
- Create: `src/voiceover/elevenlabs_tts.py`
- Create: `tests/test_voiceover.py`

- [ ] **Step 1: Write failing test for WordTimestamp and VoiceoverResult**

Create `tests/test_voiceover.py`:

```python
from pathlib import Path

from src.voiceover.elevenlabs_tts import VoiceoverResult, WordTimestamp


def test_word_timestamp_fields():
    ts = WordTimestamp(word="hello", start_ms=0, end_ms=500)
    assert ts.word == "hello"
    assert ts.start_ms == 0
    assert ts.end_ms == 500


def test_voiceover_result_fields():
    result = VoiceoverResult(
        audio_path=Path("out.mp3"),
        duration_seconds=2.5,
        word_timestamps=[WordTimestamp(word="hi", start_ms=0, end_ms=500)],
    )
    assert result.audio_path == Path("out.mp3")
    assert result.duration_seconds == 2.5
    assert len(result.word_timestamps) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Write minimal dataclasses**

Create `src/voiceover/elevenlabs_tts.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py -v`
Expected: 2 PASSED

- [ ] **Step 5: Write failing test for estimate_cost**

Append to `tests/test_voiceover.py`:

```python
from src.voiceover.elevenlabs_tts import VoiceoverGenerator


def test_estimate_cost():
    gen = VoiceoverGenerator(client=object())  # dummy client, not used
    assert gen.estimate_cost("hello") == 5 * 0.0003
    assert gen.estimate_cost("") == 0.0
    assert gen.estimate_cost("a" * 1000) == 1000 * 0.0003
```

- [ ] **Step 6: Run test to verify it fails**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py::test_estimate_cost -v`
Expected: FAIL with `ImportError` (VoiceoverGenerator doesn't exist)

- [ ] **Step 7: Implement VoiceoverGenerator skeleton with estimate_cost**

Append to `src/voiceover/elevenlabs_tts.py`:

```python
import logging

logger = logging.getLogger(__name__)


class VoiceoverGenerator:
    COST_PER_CHAR = 0.0003

    def __init__(
        self,
        client=None,
        voice_settings=None,
    ):
        if client is None:
            from elevenlabs import ElevenLabs
            from src.config import settings
            client = ElevenLabs(api_key=settings.elevenlabs_api_key)
        self._client = client
        self._voice_settings = voice_settings

    def estimate_cost(self, text: str) -> float:
        return len(text) * self.COST_PER_CHAR
```

- [ ] **Step 8: Run tests to verify all pass**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py -v`
Expected: 3 PASSED

- [ ] **Step 9: Commit**

```bash
git add src/voiceover/elevenlabs_tts.py tests/test_voiceover.py
git commit -m "feat: add voiceover dataclasses and estimate_cost"
```

---

### Task 3: Implement character-to-word aggregation (TDD)

**Files:**
- Modify: `src/voiceover/elevenlabs_tts.py`
- Modify: `tests/test_voiceover.py`

- [ ] **Step 1: Write failing test for character-to-word aggregation**

Append to `tests/test_voiceover.py`:

```python
from src.voiceover.elevenlabs_tts import _chars_to_words


def test_chars_to_words():
    chars = ["H", "e", "l", "l", "o", " ", "w", "o", "r", "l", "d"]
    starts = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]
    ends = [0.05, 0.1, 0.15, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.65]

    words = _chars_to_words(chars, starts, ends)

    assert len(words) == 2
    assert words[0] == WordTimestamp(word="Hello", start_ms=0, end_ms=300)
    assert words[1] == WordTimestamp(word="world", start_ms=350, end_ms=650)


def test_chars_to_words_single_word():
    words = _chars_to_words(["H", "i"], [0.0, 0.1], [0.1, 0.2])
    assert len(words) == 1
    assert words[0] == WordTimestamp(word="Hi", start_ms=0, end_ms=200)


def test_chars_to_words_multiple_spaces():
    chars = ["a", " ", " ", "b"]
    starts = [0.0, 0.1, 0.2, 0.3]
    ends = [0.1, 0.2, 0.3, 0.4]

    words = _chars_to_words(chars, starts, ends)
    assert len(words) == 2
    assert words[0].word == "a"
    assert words[1].word == "b"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py::test_chars_to_words -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement `_chars_to_words`**

Add to `src/voiceover/elevenlabs_tts.py` (before the class):

```python
def _chars_to_words(
    characters: list[str],
    start_times: list[float],
    end_times: list[float],
) -> list[WordTimestamp]:
    words: list[WordTimestamp] = []
    current_word = ""
    word_start: float | None = None

    for i, char in enumerate(characters):
        if char == " ":
            if current_word and word_start is not None:
                words.append(WordTimestamp(
                    word=current_word,
                    start_ms=int(word_start * 1000),
                    end_ms=int(end_times[i - 1] * 1000),
                ))
                current_word = ""
                word_start = None
        else:
            if word_start is None:
                word_start = start_times[i]
            current_word += char

    if current_word and word_start is not None:
        words.append(WordTimestamp(
            word=current_word,
            start_ms=int(word_start * 1000),
            end_ms=int(end_times[len(characters) - 1] * 1000),
        ))

    return words
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py -v`
Expected: 6 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/voiceover/elevenlabs_tts.py tests/test_voiceover.py
git commit -m "feat: add character-to-word timestamp aggregation"
```

---

### Task 4: Implement fallback timestamp distribution (TDD)

**Files:**
- Modify: `src/voiceover/elevenlabs_tts.py`
- Modify: `tests/test_voiceover.py`

- [ ] **Step 1: Write failing test for fallback distribution**

Append to `tests/test_voiceover.py`:

```python
from src.voiceover.elevenlabs_tts import _distribute_words


def test_distribute_words():
    words = _distribute_words("Hello world foo", duration_seconds=3.0)
    assert len(words) == 3
    assert words[0] == WordTimestamp(word="Hello", start_ms=0, end_ms=1000)
    assert words[1] == WordTimestamp(word="world", start_ms=1000, end_ms=2000)
    assert words[2] == WordTimestamp(word="foo", start_ms=2000, end_ms=3000)


def test_distribute_words_single():
    words = _distribute_words("Hello", duration_seconds=1.5)
    assert len(words) == 1
    assert words[0] == WordTimestamp(word="Hello", start_ms=0, end_ms=1500)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py::test_distribute_words -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement `_distribute_words`**

Add to `src/voiceover/elevenlabs_tts.py` (after `_chars_to_words`):

```python
def _distribute_words(text: str, duration_seconds: float) -> list[WordTimestamp]:
    words = text.split()
    if not words:
        return []
    ms_per_word = (duration_seconds * 1000) / len(words)
    return [
        WordTimestamp(
            word=w,
            start_ms=int(i * ms_per_word),
            end_ms=int((i + 1) * ms_per_word),
        )
        for i, w in enumerate(words)
    ]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py -v`
Expected: 8 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/voiceover/elevenlabs_tts.py tests/test_voiceover.py
git commit -m "feat: add fallback word timestamp distribution"
```

---

### Task 5: Implement generate() method (TDD)

**Files:**
- Modify: `src/voiceover/elevenlabs_tts.py`
- Modify: `tests/test_voiceover.py`

- [ ] **Step 1: Write failing test for generate with timestamps**

Append to `tests/test_voiceover.py`:

```python
import base64
from unittest.mock import MagicMock, patch


def _make_mock_response(*, with_alignment=True, audio_bytes=b"fake-mp3-data"):
    """Build a mock ElevenLabs convert_with_timestamps response."""
    response = MagicMock()
    response.audio_base_64 = base64.b64encode(audio_bytes).decode()

    if with_alignment:
        response.alignment.characters = ["H", "i", " ", "y", "o"]
        response.alignment.character_start_times_seconds = [0.0, 0.1, 0.2, 0.3, 0.4]
        response.alignment.character_end_times_seconds = [0.1, 0.2, 0.3, 0.4, 0.5]
    else:
        response.alignment = None

    return response


def test_generate_with_timestamps(tmp_path):
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=True)
    )

    gen = VoiceoverGenerator(client=mock_client)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=0.5):
        result = gen.generate(text="Hi yo", voice_id="test-voice", output_path=output)

    assert result.audio_path == output
    assert result.duration_seconds == 0.5
    assert len(result.word_timestamps) == 2
    assert result.word_timestamps[0].word == "Hi"
    assert result.word_timestamps[1].word == "yo"

    # Verify audio bytes were written
    assert output.read_bytes() == b"fake-mp3-data"

    # Verify API was called correctly
    mock_client.text_to_speech.convert_with_timestamps.assert_called_once()
    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args
    assert call_kwargs.kwargs["text"] == "Hi yo"
    assert call_kwargs.kwargs["model_id"] == "eleven_multilingual_v2"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py::test_generate_with_timestamps -v`
Expected: FAIL (generate method not implemented)

- [ ] **Step 3: Implement generate() and _get_duration helper**

Update `VoiceoverGenerator` in `src/voiceover/elevenlabs_tts.py`. Add imports at the top:

```python
import base64
import json
import subprocess
```

Add `_get_duration` as a module-level function (after `_distribute_words`):

```python
def _get_duration(audio_path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")
    info = json.loads(result.stdout)
    return float(info["format"]["duration"])
```

Add `generate` method to `VoiceoverGenerator`:

```python
    def generate(
        self,
        text: str,
        voice_id: str = "default",
        output_path: Path = Path("output/voiceover.mp3"),
        voice_settings=None,
    ) -> VoiceoverResult:
        if not text.strip():
            raise ValueError("Text must not be empty")

        if voice_id == "default":
            from src.config import settings
            voice_id = settings.elevenlabs_voice_id

        effective_settings = voice_settings or self._voice_settings

        logger.info("Generating voiceover: %d chars, voice=%s", len(text), voice_id)
        response = self._client.text_to_speech.convert_with_timestamps(
            voice_id,
            text=text,
            model_id="eleven_multilingual_v2",
            output_format="mp3_44100_128",
            voice_settings=effective_settings,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        audio_bytes = base64.b64decode(response.audio_base_64)
        output_path.write_bytes(audio_bytes)

        duration = _get_duration(output_path)

        if response.alignment is not None:
            word_timestamps = _chars_to_words(
                response.alignment.characters,
                response.alignment.character_start_times_seconds,
                response.alignment.character_end_times_seconds,
            )
        else:
            logger.warning("No alignment data, falling back to even distribution")
            word_timestamps = _distribute_words(text, duration)

        return VoiceoverResult(
            audio_path=output_path,
            duration_seconds=duration,
            word_timestamps=word_timestamps,
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py::test_generate_with_timestamps -v`
Expected: PASS

- [ ] **Step 5: Write failing test for fallback path**

Append to `tests/test_voiceover.py`:

```python
def test_generate_fallback_timestamps(tmp_path):
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=2.0):
        result = gen.generate(text="one two", voice_id="v", output_path=output)

    assert len(result.word_timestamps) == 2
    assert result.word_timestamps[0] == WordTimestamp(word="one", start_ms=0, end_ms=1000)
    assert result.word_timestamps[1] == WordTimestamp(word="two", start_ms=1000, end_ms=2000)
```

- [ ] **Step 6: Run test to verify it passes** (should pass already since generate is implemented)

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py::test_generate_fallback_timestamps -v`
Expected: PASS

- [ ] **Step 7: Write test for empty text validation**

Append to `tests/test_voiceover.py`:

```python
import pytest


def test_generate_empty_text_raises():
    gen = VoiceoverGenerator(client=MagicMock())
    with pytest.raises(ValueError, match="empty"):
        gen.generate(text="", output_path=Path("out.mp3"))
    with pytest.raises(ValueError, match="empty"):
        gen.generate(text="   ", output_path=Path("out.mp3"))
```

- [ ] **Step 8: Run test to verify it passes**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py::test_generate_empty_text_raises -v`
Expected: PASS

- [ ] **Step 9: Commit**

```bash
git add src/voiceover/elevenlabs_tts.py tests/test_voiceover.py
git commit -m "feat: implement VoiceoverGenerator.generate with timestamps"
```

---

### Task 6: Test default voice_id and voice_settings passthrough

**Files:**
- Modify: `tests/test_voiceover.py`

- [ ] **Step 1: Write test for default voice_id resolution**

Append to `tests/test_voiceover.py`:

```python
def test_default_voice_id(tmp_path):
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", output_path=output)

    call_args = mock_client.text_to_speech.convert_with_timestamps.call_args
    # "default" should resolve to settings.elevenlabs_voice_id
    assert call_args.args[0] == "21m00Tcm4TlvDq8ikWAM"
```

- [ ] **Step 2: Write test for voice_settings passthrough**

Append to `tests/test_voiceover.py`:

```python
def test_voice_settings_passthrough(tmp_path):
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    mock_settings = MagicMock()  # stand-in for VoiceSettings
    gen = VoiceoverGenerator(client=mock_client, voice_settings=mock_settings)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", voice_id="v", output_path=output)

    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args.kwargs
    assert call_kwargs["voice_settings"] is mock_settings


def test_voice_settings_per_call_override(tmp_path):
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    instance_settings = MagicMock()
    call_settings = MagicMock()
    gen = VoiceoverGenerator(client=mock_client, voice_settings=instance_settings)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", voice_id="v", output_path=output, voice_settings=call_settings)

    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args.kwargs
    assert call_kwargs["voice_settings"] is call_settings
```

- [ ] **Step 3: Run all tests**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest tests/test_voiceover.py -v`
Expected: All PASSED

- [ ] **Step 4: Commit**

```bash
git add tests/test_voiceover.py
git commit -m "test: add voice_id and voice_settings tests"
```

---

### Task 7: Module exports and final cleanup

**Files:**
- Modify: `src/voiceover/__init__.py`

- [ ] **Step 1: Add re-exports to `__init__.py`**

Write `src/voiceover/__init__.py`:

```python
from src.voiceover.elevenlabs_tts import (
    VoiceoverGenerator,
    VoiceoverResult,
    WordTimestamp,
)

__all__ = ["VoiceoverGenerator", "VoiceoverResult", "WordTimestamp"]
```

- [ ] **Step 2: Verify imports work from package**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run python -c "from src.voiceover import VoiceoverGenerator, VoiceoverResult, WordTimestamp; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Run full test suite**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run pytest -v`
Expected: All tests pass (voiceover + existing ffmpeg tests)

- [ ] **Step 4: Run linter**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && poetry run ruff check src/voiceover tests/test_voiceover.py`
Expected: No errors. Fix any issues found.

- [ ] **Step 5: Commit**

```bash
git add src/voiceover/__init__.py
git commit -m "feat: add voiceover module exports"
```

---

### Task 8: Update ARCHITECTURE.md

**Files:**
- Modify: `docs/ARCHITECTURE.md:59-63`

- [ ] **Step 1: Update voiceover module section**

Replace the voiceover section in `docs/ARCHITECTURE.md` (lines 59-63) with:

```markdown
### voiceover

- **Path:** `src/voiceover/`
- **Status:** Implemented
- **Purpose:** Generate voiceover audio from text via the ElevenLabs API, with word-level timestamps.
- **Key classes:**
  - `VoiceoverGenerator` — Main class. `generate(text, voice_id, output_path, voice_settings)` calls ElevenLabs `convert_with_timestamps`, writes mp3, returns `VoiceoverResult` with word timestamps. Falls back to even distribution if alignment unavailable.
  - `VoiceoverResult` — Dataclass: `audio_path` (Path), `duration_seconds` (float), `word_timestamps` (list[WordTimestamp]).
  - `WordTimestamp` — Dataclass: `word` (str), `start_ms` (int), `end_ms` (int).
  - `estimate_cost(text)` — Estimates API cost based on character count.
- **Config:** `elevenlabs_voice_id` (default: Rachel / `21m00Tcm4TlvDq8ikWAM`), `elevenlabs_api_key`.
```

- [ ] **Step 2: Update config section to mention new field**

In the config section, update the `Settings` key classes bullet to include `elevenlabs_voice_id`:

```markdown
  - `Settings(BaseSettings)` -- Pydantic settings model with fields for `elevenlabs_api_key`, `elevenlabs_voice_id`, `openai_api_key`, and `database_url`.
```

- [ ] **Step 3: Update testing section**

Add to the "Current coverage" section:

```markdown
- `src/voiceover/elevenlabs_tts.py` -- covered by `tests/test_voiceover.py`:
  - Unit: dataclass construction, cost estimation, character-to-word aggregation, fallback distribution.
  - Integration (mocked API): generate with timestamps, generate with fallback, empty text validation, default voice_id resolution, voice_settings passthrough.
```

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs: update ARCHITECTURE.md with voiceover module"
```
