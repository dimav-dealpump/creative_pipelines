# ElevenLabs V3 Model Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add ElevenLabs `eleven_v3` model support while keeping `eleven_multilingual_v2` as a selectable fallback, with model selection in config, CLI, and UI.

**Architecture:** Add `elevenlabs_model` config field that flows through the same path as `voice_id`: config → CreativeBrief → RenderBrief → VoiceoverGenerator.generate(). The model defaults to `eleven_v3` but can be overridden at any layer. The VoiceoverGenerator accepts `model_id` as a parameter instead of hardcoding it. V3's 5,000 char limit is validated at generation time with a clear error.

**Tech Stack:** Python, ElevenLabs Python SDK, Pydantic (BaseSettings), Streamlit, pytest

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `src/config.py` | Modify | Add `elevenlabs_model` setting |
| `src/voiceover/elevenlabs_tts.py` | Modify | Accept `model_id` param, validate char limits |
| `src/pipeline/brief_processor.py` | Modify | Add `tts_model` field to `CreativeBrief` |
| `src/pipeline/stage1.py` | Modify | Add `tts_model` to `RenderBrief`, pass to voiceover |
| `src/pipeline/stage2.py` | Modify | Pass `tts_model` through `_build_render_brief` |
| `src/ui/pipeline_runner.py` | Modify | Add `TTS_MODEL_OPTIONS`, pass model to voiceover calls |
| `src/ui/app.py` | Modify | Add model selector to sidebar |
| `src/ui/views/generate.py` | Modify | Read model from session state into brief |
| `src/cli.py` | Modify | Add `--tts-model` arg to render and generate |
| `tests/test_voiceover.py` | Modify | Test model_id passthrough, char limit validation |

---

### Task 1: VoiceoverGenerator — configurable model_id with char limit validation

**Files:**
- Modify: `src/voiceover/elevenlabs_tts.py:98-161`
- Modify: `tests/test_voiceover.py`

**Changes:** `VoiceoverGenerator.__init__` gains a `model_id` param (default `None` → resolved from config). `generate()` also accepts an optional `model_id` override (same pattern as `voice_settings`). A `MODEL_CHAR_LIMITS` dict enforces per-model limits before calling the API.

- [ ] **Step 1: Write failing tests for model_id passthrough and char limit**

Add to `tests/test_voiceover.py`:

```python
# --- model_id tests ---

def test_model_id_default_is_v3(tmp_path):
    """Default model should be eleven_v3 (from config)."""
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", voice_id="v", output_path=output)

    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args.kwargs
    assert call_kwargs["model_id"] == "eleven_v3"


def test_model_id_instance_override(tmp_path):
    """model_id passed to __init__ should override config default."""
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client, model_id="eleven_multilingual_v2")
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", voice_id="v", output_path=output)

    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args.kwargs
    assert call_kwargs["model_id"] == "eleven_multilingual_v2"


def test_model_id_per_call_override(tmp_path):
    """model_id passed to generate() should override instance model."""
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client, model_id="eleven_v3")
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", voice_id="v", output_path=output, model_id="eleven_multilingual_v2")

    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args.kwargs
    assert call_kwargs["model_id"] == "eleven_multilingual_v2"


def test_v3_char_limit_exceeded():
    """eleven_v3 should reject text over 5000 chars."""
    gen = VoiceoverGenerator(client=MagicMock(), model_id="eleven_v3")
    long_text = "a " * 2501  # 5002 chars
    with pytest.raises(ValueError, match="5000"):
        gen.generate(text=long_text, voice_id="v", output_path=Path("out.mp3"))


def test_v2_allows_longer_text(tmp_path):
    """eleven_multilingual_v2 should allow up to 10000 chars."""
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client, model_id="eleven_multilingual_v2")
    text = "a " * 3000  # 6000 chars — over v3 limit but under v2 limit
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text=text, voice_id="v", output_path=output)

    mock_client.text_to_speech.convert_with_timestamps.assert_called_once()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_voiceover.py::test_model_id_default_is_v3 tests/test_voiceover.py::test_model_id_instance_override tests/test_voiceover.py::test_model_id_per_call_override tests/test_voiceover.py::test_v3_char_limit_exceeded tests/test_voiceover.py::test_v2_allows_longer_text -v`

Expected: FAIL — `generate()` doesn't accept `model_id` param yet.

- [ ] **Step 3: Add `elevenlabs_model` to config**

In `src/config.py`, add field after `elevenlabs_voice_id`:

```python
    elevenlabs_model: str = "eleven_v3"
```

- [ ] **Step 4: Implement model_id support in VoiceoverGenerator**

In `src/voiceover/elevenlabs_tts.py`, add the char limits dict above the class and update the class:

```python
MODEL_CHAR_LIMITS: dict[str, int] = {
    "eleven_v3": 5000,
    "eleven_multilingual_v2": 10000,
    "eleven_turbo_v2": 10000,
    "eleven_monolingual_v1": 10000,
}
```

Update `__init__` to accept `model_id`:

```python
    def __init__(
        self,
        client: ElevenLabs | None = None,
        voice_settings: VoiceSettings | None = None,
        model_id: str | None = None,
    ):
        if client is None:
            from elevenlabs import ElevenLabs
            from src.config import settings
            client = ElevenLabs(api_key=settings.elevenlabs_api_key)
        self._client = client
        self._voice_settings = voice_settings
        if model_id is None:
            from src.config import settings
            model_id = settings.elevenlabs_model
        self._model_id = model_id
```

Update `generate()` signature and body:

```python
    def generate(
        self,
        text: str,
        voice_id: str = "default",
        output_path: Path = Path("output/voiceover.mp3"),
        voice_settings: VoiceSettings | None = None,
        model_id: str | None = None,
    ) -> VoiceoverResult:
        if not text.strip():
            raise ValueError("Text must not be empty")

        effective_model = model_id or self._model_id
        char_limit = MODEL_CHAR_LIMITS.get(effective_model, 10000)
        if len(text) > char_limit:
            raise ValueError(
                f"Text length ({len(text)}) exceeds {effective_model} limit of {char_limit} characters"
            )

        if voice_id == "default":
            from src.config import settings
            voice_id = settings.elevenlabs_voice_id

        effective_settings = voice_settings or self._voice_settings

        logger.info("Generating voiceover: %d chars, voice=%s, model=%s", len(text), voice_id, effective_model)
        response = self._client.text_to_speech.convert_with_timestamps(
            voice_id,
            text=text,
            model_id=effective_model,
            output_format="mp3_44100_128",
            voice_settings=effective_settings,
        )
        # ... rest unchanged
```

- [ ] **Step 5: Update existing test assertion**

In `tests/test_voiceover.py`, update `test_generate_with_timestamps` (line 127) — it currently asserts `model_id == "eleven_multilingual_v2"`. Change to:

```python
    assert call_kwargs.kwargs["model_id"] == "eleven_v3"
```

- [ ] **Step 6: Run all voiceover tests**

Run: `pytest tests/test_voiceover.py -v`

Expected: All PASS.

- [ ] **Step 7: Commit**

```bash
git add src/config.py src/voiceover/elevenlabs_tts.py tests/test_voiceover.py
git commit -m "feat(voiceover): add configurable model_id with eleven_v3 default and char limit validation"
```

---

### Task 2: Thread model through CreativeBrief → RenderBrief → Stage1 → Stage2

**Files:**
- Modify: `src/pipeline/brief_processor.py:22-48` (CreativeBrief dataclass)
- Modify: `src/pipeline/stage1.py:20-41` (RenderBrief dataclass + render method)
- Modify: `src/pipeline/stage2.py:130-134,293-327` (voiceover call + _build_render_brief)

- [ ] **Step 1: Add `tts_model` to CreativeBrief**

In `src/pipeline/brief_processor.py`, add field after `voice_id` (line 37):

```python
    tts_model: str = "eleven_v3"
```

- [ ] **Step 2: Add `tts_model` to RenderBrief**

In `src/pipeline/stage1.py`, add field after `voice_id` (line 24):

```python
    tts_model: str = "eleven_v3"
```

- [ ] **Step 3: Pass model_id in Stage1Pipeline.render()**

In `src/pipeline/stage1.py`, update the voiceover generation call (line ~209) to pass model_id:

```python
            else:
                vo_result = self._run_step("voiceover", lambda: self.voiceover.generate(
                    text=brief.script_text,
                    voice_id=brief.voice_id,
                    output_path=tmp_voiceover,
                    model_id=brief.tts_model,
                ))
```

- [ ] **Step 4: Pass model_id in Stage2Pipeline.render()**

In `src/pipeline/stage2.py`, update the early voiceover call (~line 130):

```python
            vo_result = self.stage1.voiceover.generate(
                text=processed.full_script,
                voice_id=brief.voice_id,
                output_path=temp_dir / "voiceover.mp3",
                model_id=brief.tts_model,
            )
```

- [ ] **Step 5: Pass tts_model in Stage2Pipeline._build_render_brief()**

In `src/pipeline/stage2.py`, add `tts_model` to the RenderBrief constructor (~line 309):

```python
        return RenderBrief(
            script_text=processed.full_script,
            clip_paths=clip_paths,
            voice_id=brief.voice_id,
            tts_model=brief.tts_model,
            caption_style=caption_style,
            # ... rest unchanged
        )
```

- [ ] **Step 6: Run full test suite**

Run: `pytest -v`

Expected: All PASS (no tests break — new field has a default).

- [ ] **Step 7: Commit**

```bash
git add src/pipeline/brief_processor.py src/pipeline/stage1.py src/pipeline/stage2.py
git commit -m "feat(pipeline): thread tts_model through CreativeBrief → RenderBrief → voiceover calls"
```

---

### Task 3: CLI — add `--tts-model` argument

**Files:**
- Modify: `src/cli.py`

- [ ] **Step 1: Add `--tts-model` to render subparser**

After the `--voice-id` argument (~line 199), add:

```python
    render_parser.add_argument(
        "--tts-model",
        default="eleven_v3",
        metavar="MODEL",
        help="ElevenLabs TTS model (default: %(default)s). Options: eleven_v3, eleven_multilingual_v2.",
    )
```

- [ ] **Step 2: Add `--tts-model` to generate subparser**

After the `--voice-id` argument (~line 312), add:

```python
    gen_parser.add_argument(
        "--tts-model",
        default="eleven_v3",
        help="ElevenLabs TTS model (default: %(default)s). Options: eleven_v3, eleven_multilingual_v2.",
    )
```

- [ ] **Step 3: Pass tts_model in render command's RenderBrief construction**

In the render command handler (~line 495), add `tts_model`:

```python
    brief = RenderBrief(
        script_text=args.script,
        clip_paths=clip_paths,
        voice_id=args.voice_id,
        tts_model=args.tts_model,
        # ... rest unchanged
    )
```

- [ ] **Step 4: Pass tts_model in generate command's CreativeBrief construction**

In the generate command handler (~line 644), add `tts_model`:

```python
        tts_model=args.tts_model,
```

- [ ] **Step 5: Run CLI help to verify**

Run: `python -m src render --help`

Expected: `--tts-model` appears in output.

- [ ] **Step 6: Commit**

```bash
git add src/cli.py
git commit -m "feat(cli): add --tts-model argument to render and generate commands"
```

---

### Task 4: UI — model selector in sidebar + wire through generate flow

**Files:**
- Modify: `src/ui/pipeline_runner.py:54-56` (add TTS_MODEL_OPTIONS)
- Modify: `src/ui/app.py:84-85` (add model selector after voice selector)
- Modify: `src/ui/views/generate.py:122-172` (read model from session, put in brief)

- [ ] **Step 1: Add TTS_MODEL_OPTIONS to pipeline_runner.py**

In `src/ui/pipeline_runner.py`, after `VOICE_OPTIONS` dict (line 56), add:

```python
TTS_MODEL_OPTIONS: dict[str, str] = {
    "Eleven V3 (latest)": "eleven_v3",
    "Multilingual V2": "eleven_multilingual_v2",
}
```

Add `get_tts_model_options` method to `PipelineRunner` class (after `get_voice_options`):

```python
    def get_tts_model_options(self) -> dict[str, str]:
        """Available TTS model display-name → model-id mapping."""
        return dict(TTS_MODEL_OPTIONS)
```

Update `__all__` to export `TTS_MODEL_OPTIONS`.

- [ ] **Step 2: Add model selector to sidebar**

In `src/ui/app.py`, after the voice selector (~line 85), add:

```python
    tts_models = list(runner.get_tts_model_options().keys())
    st.sidebar.selectbox("TTS Model", tts_models, key="tts_model_name")
```

- [ ] **Step 3: Wire model into _build_brief()**

In `src/ui/views/generate.py`, update imports to include `TTS_MODEL_OPTIONS`:

```python
from src.ui.pipeline_runner import (
    CreativeBrief, PipelineRunner, ScriptSegment, StyleConfig, VOICE_OPTIONS, TTS_MODEL_OPTIONS,
)
```

In `_build_brief()`, after the voice_id resolution (~line 125), add:

```python
    tts_model_name = st.session_state.get("tts_model_name", "Eleven V3 (latest)")
    tts_model = TTS_MODEL_OPTIONS.get(tts_model_name, "eleven_v3")
```

Then add `tts_model=tts_model` to the kwargs dict (~line 168).

- [ ] **Step 4: Run the app to verify sidebar renders**

Run: `streamlit run src/ui/app.py` — verify "TTS Model" dropdown appears with two options.

- [ ] **Step 5: Commit**

```bash
git add src/ui/pipeline_runner.py src/ui/app.py src/ui/views/generate.py
git commit -m "feat(ui): add TTS model selector to sidebar with V3/V2 options"
```

---

### Task 5: Update .env.example and docs

**Files:**
- Modify: `.env.example`

- [ ] **Step 1: Add ELEVENLABS_MODEL to .env.example**

Add after the `ELEVENLABS_API_KEY` line:

```
ELEVENLABS_MODEL=eleven_v3
```

- [ ] **Step 2: Commit**

```bash
git add .env.example
git commit -m "docs: add ELEVENLABS_MODEL to .env.example"
```

---
