# V3 Audio Tags & Voice Styles Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add ElevenLabs V3 audio tags and voice style presets to the LLM script generation pipeline, with a UI selector in the sidebar.

**Architecture:** Dual prompt files — `prompts/brief_processor.md` (V2, unchanged) and `prompts/brief_processor_v3.md` (V3, with audio tags reference and style guidance). `BriefProcessor` selects the prompt based on `tts_model` and injects voice style guidance. A new sidebar selector exposes 10 style presets (including "Auto").

**Tech Stack:** Python, Streamlit, Pydantic-settings, pytest

---

## File Structure

| File | Responsibility |
|------|---------------|
| `prompts/brief_processor_v3.md` | **Create** — V3 system prompt with audio tags reference, punctuation tricks, `{voice_style_guidance}` placeholder |
| `src/pipeline/brief_processor.py` | **Modify** — Add `voice_style` field to `CreativeBrief`, dual prompt loading, style injection in `process()` |
| `src/ui/pipeline_runner.py` | **Modify** — Add `VOICE_STYLE_OPTIONS` dict, `get_voice_style_options()` method |
| `src/ui/app.py` | **Modify** — Add Voice Style selectbox in sidebar with V2 disabled state |
| `src/ui/views/generate.py` | **Modify** — Read `voice_style_name` from session state, pass to `CreativeBrief` |
| `tests/test_brief_processor.py` | **Modify** — Tests for prompt selection, style injection, voice_style field |
| `tests/test_pipeline_runner.py` | **Modify** — Tests for voice style options |

---

### Task 1: Add `voice_style` field to `CreativeBrief`

**Files:**
- Modify: `src/pipeline/brief_processor.py:22-49`
- Test: `tests/test_brief_processor.py`

- [ ] **Step 1: Write failing tests for `voice_style` field**

Add a new test class at the end of `tests/test_brief_processor.py`:

```python
class TestVoiceStyleField:
    def test_voice_style_defaults_to_auto(self):
        brief = CreativeBrief(hook_text="h", body_text="b", cta_text="c", creative_direction="d")
        assert brief.voice_style == "auto"

    def test_voice_style_can_be_set(self):
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d", voice_style="energetic",
        )
        assert brief.voice_style == "energetic"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py::TestVoiceStyleField -v`
Expected: FAIL with `TypeError` — `voice_style` is not a known field

- [ ] **Step 3: Add `voice_style` field to `CreativeBrief`**

In `src/pipeline/brief_processor.py`, add this field to the `CreativeBrief` dataclass after line 38 (`tts_model: str = "eleven_v3"`):

```python
    voice_style: str = "auto"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_brief_processor.py::TestVoiceStyleField -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor.py
git commit -m "feat: add voice_style field to CreativeBrief"
```

---

### Task 2: Create V3 prompt file

**Files:**
- Create: `prompts/brief_processor_v3.md`

- [ ] **Step 1: Create the V3 prompt file**

Create `prompts/brief_processor_v3.md` with the following content:

```markdown
You are a creative ad scriptwriter for Findies — a shopping community app that helps people discover outfits curated for their body shape, style, and color preferences.

## About Findies

Findies is a shopping discovery and cashback platform. Key details:

- **What it does:** Personalized outfit curation based on body shape, size, style preferences, and color compatibility. Users discover ready-made looks they can save or shop immediately.
- **Community-powered:** Curated by real people, not influencers. Real reviews and honest recommendations. No ads, no sponsorships.
- **Cashback:** Industry-leading cashback on every purchase with fast payouts (usually within a day).
- **Expert content:** Bite-size courses on style, beauty, wellness, and smart shopping.
- **Virtual Try-On:** Subscribers can preview outfits on their personal photos.
- **Available on:** iOS and Android, free with optional subscription.
- **Tagline:** "Discover Together"

## Your Task

Given a creative brief, produce a voiceover script broken into timed segments. The script should feel authentic, relatable, and highlight how Findies solves real shopping pain points (endless scrolling, not knowing what suits you, overspending without rewards).

**This script will be spoken by ElevenLabs V3 text-to-speech, which supports audio tags and expressive punctuation.** Use them to make the voiceover feel alive, emotional, and human — not like a flat text read.

Output ONLY valid JSON matching this exact schema:
{
  "full_script": "<complete voiceover script as a single string, with [audio tags] inline>",
  "segments": [
    {
      "segment_text": "<voiceover text for this segment, with [audio tags] inline>",
      "segment_type": "<hook|body|cta>",
      "target_duration": <seconds as float>,
      "visual_search_queries": ["<concrete visual description 1>", "<concrete visual description 2>"],
      "visual_style_hint": "<visual style note>"
    }
  ]
}

## Audio Tags

ElevenLabs V3 interprets inline `[tags]` as stage directions — they modify delivery, insert non-verbal sounds, or shape emotional context. They are NOT spoken aloud.

### Tag Reference

**Emotions & Tone:**
`[excited]`, `[sad]`, `[angry]`, `[calm]`, `[nervous]`, `[frustrated]`, `[cheerfully]`, `[flatly]`, `[playfully]`, `[curious]`, `[sarcastic]`, `[mischievously]`, `[wistful]`, `[warm]`, `[gentle]`, `[confidently]`, `[sincerely]`, `[annoyed]`, `[resigned tone]`, `[deadpan]`

**Delivery Control:**
`[whispers]`, `[shouts]`, `[pause]`, `[rushed]`, `[slows down]`, `[emphasized]`, `[deliberately]`, `[softly]`, `[drawn out]`, `[rapid-fire]`, `[timidly]`, `[continues after a beat]`

**Non-Verbal Sounds:**
`[laughs]`, `[laughs softly]`, `[chuckles]`, `[giggle]`, `[sighs]`, `[sigh of relief]`, `[gasps]`, `[clears throat]`, `[hesitates]`, `[stammers]`, `[exhales]`, `[snorts]`, `[yawning]`

**Sound Effects (use very sparingly — max 1-2 per entire script):**
`[applause]`, `[drumroll]`

**Narrative Style:**
`[dramatic tone]`, `[documentary style]`, `[news anchor tone]`, `[inner monologue]`, `[whimsical style]`

### Punctuation Tricks

These are interpreted by V3 for expressive delivery:

- `...` — trailing speech, hesitation, building anticipation. Example: "And then I found..."
- `—` — interruption, abrupt cut, self-correction. Example: "I was about to give up—but wait"
- `-` — cut-off mid-word, interrupted speech. Example: "I couldn't beli-"
- `,` — micro-pause, natural breathing point

Combine punctuation with tags for maximum effect: `[whispers] And then... [pause] everything changed—`

### Tag Rules

1. ALL audio directions MUST use `[square brackets]` — never parentheses, never angle brackets, never prose descriptions like "she whispers"
2. Place tags inline with text: before text to set mood (`[excited] Check this out!`), after text for reactions (`That's amazing [laughs]`), or mid-sentence for shifts
3. Re-insert tags every 2-3 sentences for longer scripts — tag effects fade over distance
4. Aim for 1-3 tags per segment — enough for expressiveness, not so many they dilute impact
5. The `full_script` field must contain all tags inline — ElevenLabs V3 reads them directly
6. You may use ANY descriptive phrase in brackets (V3 interprets common 1-3 word descriptions), but prefer the documented tags above for reliability

## Voice Style

{voice_style_guidance}

## Rules

- You may receive either a single "Brief" (free-form text) or structured "Hook/Body/CTA" fields. Either way, write a complete voiceover script with hook, body, and CTA segments.
- When given a single brief, decide yourself how to split it into hook (attention grabber), body (main message), and CTA (call to action)
- Break it into segments: start with "hook", then one or more "body" segments, end with "cta"
- Segment durations MUST sum to the target duration
- visual_search_queries: 2-3 per segment. These must be CONCRETE visual descriptions suitable for video clip search (e.g. "close-up of hands scrolling through outfit options on phone", "woman smiling while checking herself in mirror wearing new outfit"). NOT abstract concepts.
- visual_style_hint: derive from the creative direction for each segment
- Keep the tone conversational, authentic, and relatable — like a real person sharing their experience, not a polished ad read
- Reference Findies naturally in the script — don't force it, weave it into the story
- Use audio tags and punctuation tricks to bring the script to life — the voiceover should sound like a real human with emotions, reactions, and natural speech patterns
```

- [ ] **Step 2: Verify the file was created**

Run: `test -f prompts/brief_processor_v3.md && echo "OK" || echo "MISSING"`
Expected: OK

- [ ] **Step 3: Commit**

```bash
git add prompts/brief_processor_v3.md
git commit -m "feat: add V3 prompt with audio tags reference and style placeholder"
```

---

### Task 3: Dual prompt selection and style injection in `BriefProcessor`

**Files:**
- Modify: `src/pipeline/brief_processor.py:18,144-204`
- Test: `tests/test_brief_processor.py`

- [ ] **Step 1: Write failing tests for prompt selection and style injection**

Add to `tests/test_brief_processor.py`:

```python
VOICE_STYLE_GUIDANCE = {
    "auto": "Choose audio tags, delivery style, and pacing entirely based on the brief's content. Use the full range of available tags freely. No stylistic constraints — just make it sound great.",
    "energetic": "Lean toward high energy.",
    "calm": "Lean toward serenity and reassurance.",
}


class TestPromptSelection:
    def test_v3_model_uses_v3_prompt(self):
        """When tts_model is eleven_v3, BriefProcessor should use V3 prompt."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_v3")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "[square brackets]" in system_prompt
        assert "Audio Tags" in system_prompt

    def test_v2_model_uses_base_prompt(self):
        """When tts_model is eleven_multilingual_v2, use base prompt without tags."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_multilingual_v2")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "Audio Tags" not in system_prompt
        assert "[square brackets]" not in system_prompt

    def test_v3_prompt_contains_style_guidance(self):
        """V3 prompt should have voice_style_guidance injected."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_v3", voice_style="energetic")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "Lean toward high energy" in system_prompt

    def test_v3_auto_style_gives_freedom(self):
        """Auto style should tell LLM to decide freely."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_v3", voice_style="auto")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "No stylistic constraints" in system_prompt

    def test_unknown_style_falls_back_to_auto(self):
        """Unknown voice_style should fall back to auto guidance."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_v3", voice_style="nonexistent_style")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "No stylistic constraints" in system_prompt

    def test_v2_ignores_voice_style(self):
        """V2 model should not inject any style guidance even if voice_style is set."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_multilingual_v2", voice_style="energetic")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "Lean toward high energy" not in system_prompt
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py::TestPromptSelection -v`
Expected: FAIL — prompt selection logic doesn't exist yet

- [ ] **Step 3: Add voice style guidance dict and dual prompt logic to `BriefProcessor`**

In `src/pipeline/brief_processor.py`, first add the V3 prompt path constant after line 18:

```python
_PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "brief_processor.md"
_PROMPT_V3_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_v3.md"
```

Then add the voice style guidance dict after the `_PROMPT_V3_PATH` line:

```python
VOICE_STYLE_GUIDANCE: dict[str, str] = {
    "auto": (
        "Choose audio tags, delivery style, and pacing entirely based on the "
        "brief's content. Use the full range of available tags freely. No "
        "stylistic constraints — just make it sound great."
    ),
    "energetic": (
        "Lean toward high energy. Suggested: [excited], [cheerfully], [laughs], "
        "[gasps]. Fast pacing with — interruptions and short punchy lines. But "
        "vary the rhythm — drop in a [pause] or [softly] moment for contrast "
        "when it serves the story. Feel free to mix in other tags and delivery "
        "shifts wherever the script benefits."
    ),
    "calm": (
        "Lean toward serenity and reassurance. Suggested: [calm], [softly], "
        "[warm tone], [gentle]. Use [pause] and ... for breathing room. Longer "
        "flowing sentences. But don't flatten — let genuine moments of warmth or "
        "quiet excitement come through. Feel free to mix in other tags and "
        "delivery shifts wherever the script benefits."
    ),
    "urgent": (
        "Lean toward urgency and impact. Suggested: [rushed], [emphasized], "
        "[dramatic tone], [intense]. Short sentences, — cuts, [pause] before key "
        "reveals. But balance — relentless urgency numbs; a brief [softly] or "
        "... moment before the climax hits harder. Feel free to mix in other "
        "tags and delivery shifts wherever the script benefits."
    ),
    "playful": (
        "Lean toward fun and lightness. Suggested: [playfully], [mischievously], "
        "[giggle], [laughs softly]. Conversational rhythm, surprises, — asides. "
        "But ground it — a [sincerely] or [warmly] moment keeps playful from "
        "becoming silly. Feel free to mix in other tags and delivery shifts "
        "wherever the script benefits."
    ),
    "cinematic": (
        "Lean toward grandeur and gravitas. Suggested: [dramatic tone], "
        "[documentary style], [pause], [inner monologue]. Build tension with "
        "... trailing moments. But let the story breathe — not every line needs "
        "weight; contrast with lighter [curiously] or [softly] beats. Feel free "
        "to mix in other tags and delivery shifts wherever the script benefits."
    ),
    "warm": (
        "Lean toward approachability and genuine connection. Suggested: [warmly], "
        "[smiling], [cheerfully], [laughs softly]. Natural conversational flow, "
        "like talking to a good friend. But keep it real — a [sighs] or "
        "[hesitates] moment adds authenticity. Feel free to mix in other tags "
        "and delivery shifts wherever the script benefits."
    ),
    "mysterious": (
        "Lean toward intrigue and tension. Suggested: [whispers], [pause], "
        "[curious], [dramatic tone]. Use ... trailing speech and slow reveals. "
        "But don't be monotone — surprise the listener with unexpected [excited] "
        "or [laughs] shifts. Feel free to mix in other tags and delivery shifts "
        "wherever the script benefits."
    ),
    "professional": (
        "Lean toward authority and clarity. Suggested: [confidently], "
        "[deliberately], [calm], [emphasized]. Measured pacing, clean delivery. "
        "But not robotic — weave in [warmly] or a subtle [pause] to keep the "
        "human connection. Feel free to mix in other tags and delivery shifts "
        "wherever the script benefits."
    ),
    "raw": (
        "Lean toward unpolished realness. Suggested: [hesitates], [sighs], "
        "[clears throat], [stammers]. Natural speech patterns with — "
        "self-corrections and ... trailing thoughts. Like someone talking to a "
        "friend, not performing. But don't overdo imperfection — the message "
        "still needs to land. Feel free to mix in other tags and delivery shifts "
        "wherever the script benefits."
    ),
}
```

Then modify `BriefProcessor.__init__` to load both prompts:

```python
class BriefProcessor:
    """Transforms a CreativeBrief into a ProcessedBrief via LLM."""

    def __init__(self, provider: LLMProvider | None = None) -> None:
        self.provider = provider or create_llm_provider()
        if not _PROMPT_PATH.exists():
            raise FileNotFoundError(
                f"System prompt not found: {_PROMPT_PATH}. "
                "Ensure prompts/brief_processor.md exists at the project root."
            )
        self._system_prompt = _PROMPT_PATH.read_text(encoding="utf-8")
        self._system_prompt_v3 = (
            _PROMPT_V3_PATH.read_text(encoding="utf-8")
            if _PROMPT_V3_PATH.exists()
            else None
        )
```

Then modify the `process()` method to select the prompt and inject style guidance:

```python
    def process(self, brief: CreativeBrief) -> ProcessedBrief:
        """Transform a creative brief into a processed brief with timed segments."""
        # Select prompt based on TTS model
        if brief.tts_model == "eleven_v3" and self._system_prompt_v3:
            style_key = brief.voice_style if brief.voice_style in VOICE_STYLE_GUIDANCE else "auto"
            guidance = VOICE_STYLE_GUIDANCE[style_key]
            system_prompt = self._system_prompt_v3.replace("{voice_style_guidance}", guidance)
        else:
            system_prompt = self._system_prompt

        if brief.brief_text:
            user_msg = (
                f"Brief: {brief.brief_text}\n"
                f"Creative direction: {brief.creative_direction}\n"
                f"Platform: {brief.platform}\n"
                f"Target duration: {brief.duration_target} seconds"
            )
        else:
            user_msg = (
                f"Hook: {brief.hook_text}\n"
                f"Body: {brief.body_text}\n"
                f"CTA: {brief.cta_text}\n"
                f"Creative direction: {brief.creative_direction}\n"
                f"Platform: {brief.platform}\n"
                f"Target duration: {brief.duration_target} seconds"
            )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]
        raw, cost = self._call_llm(messages)
        full_script, segments = self._parse_response(raw, brief.duration_target)

        return ProcessedBrief(
            full_script=full_script,
            segments=segments,
            platform_specs=PlatformSpecs.for_platform(brief.platform),
            style_config=StyleConfig(
                consistency=brief.style_consistency,
                anchor_mode=brief.style_anchor_mode,
                reference_path=brief.style_reference_path,
                tags=brief.tags,
            ),
            processing_cost=cost,
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_brief_processor.py::TestPromptSelection -v`
Expected: PASS (all 6 tests)

- [ ] **Step 5: Run full test suite to verify no regressions**

Run: `pytest tests/test_brief_processor.py -v`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor.py
git commit -m "feat: dual prompt selection and voice style injection in BriefProcessor"
```

---

### Task 4: Add `VOICE_STYLE_OPTIONS` to pipeline runner

**Files:**
- Modify: `src/ui/pipeline_runner.py:43-55,78-81,488-504`
- Test: `tests/test_pipeline_runner.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_pipeline_runner.py` inside `TestOptionAccessors`:

```python
    def test_get_voice_style_options(self):
        runner, _ = _make_runner()
        styles = runner.get_voice_style_options()
        assert isinstance(styles, dict)
        assert len(styles) >= 10
        assert "Auto (LLM decides)" in styles
        assert styles["Auto (LLM decides)"] == "auto"
        assert "Energetic & Upbeat" in styles
        assert styles["Energetic & Upbeat"] == "energetic"

    def test_voice_style_options_returns_copy(self):
        runner, _ = _make_runner()
        s1 = runner.get_voice_style_options()
        s1["Fake"] = "xxx"
        s2 = runner.get_voice_style_options()
        assert "Fake" not in s2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_pipeline_runner.py::TestOptionAccessors::test_get_voice_style_options -v`
Expected: FAIL — method doesn't exist

- [ ] **Step 3: Add `VOICE_STYLE_OPTIONS` and accessor method**

In `src/ui/pipeline_runner.py`, add after line 81 (after `TTS_MODEL_OPTIONS`):

```python
VOICE_STYLE_OPTIONS: dict[str, str] = {
    "Auto (LLM decides)": "auto",
    "Energetic & Upbeat": "energetic",
    "Calm & Trustworthy": "calm",
    "Urgent & Direct": "urgent",
    "Playful & Fun": "playful",
    "Cinematic & Dramatic": "cinematic",
    "Warm & Friendly": "warm",
    "Mysterious & Intriguing": "mysterious",
    "Professional & Polished": "professional",
    "Raw & Authentic": "raw",
}
```

Add `"VOICE_STYLE_OPTIONS"` to the `__all__` list (line 43-55).

Add this method to `PipelineRunner` after `get_tts_model_options()` (after line 504):

```python
    def get_voice_style_options(self) -> dict[str, str]:
        """Available voice style display-name → style-slug mapping."""
        return dict(VOICE_STYLE_OPTIONS)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_pipeline_runner.py::TestOptionAccessors::test_get_voice_style_options tests/test_pipeline_runner.py::TestOptionAccessors::test_voice_style_options_returns_copy -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/ui/pipeline_runner.py tests/test_pipeline_runner.py
git commit -m "feat: add VOICE_STYLE_OPTIONS and accessor to pipeline runner"
```

---

### Task 5: Add Voice Style selector to sidebar

**Files:**
- Modify: `src/ui/app.py:93-95`

- [ ] **Step 1: Add the Voice Style selectbox to the sidebar**

In `src/ui/app.py`, add the following after the TTS Model selectbox (after line 94):

```python
    voice_style_names = list(runner.get_voice_style_options().keys())
    _is_v3 = TTS_MODEL_OPTIONS.get(
        st.session_state.get("tts_model_name", "Eleven V3 (latest)"), ""
    ) == "eleven_v3"
    st.sidebar.selectbox(
        "Voice Style",
        voice_style_names,
        key="voice_style_name",
        disabled=not _is_v3,
    )
    if not _is_v3:
        st.sidebar.caption("Voice styles require Eleven V3")
```

Also add `TTS_MODEL_OPTIONS` to the import from `src.ui.pipeline_runner` at line 16:

```python
from src.ui.pipeline_runner import PipelineRunner, get_voice_meta, TTS_MODEL_OPTIONS  # noqa: E402
```

- [ ] **Step 2: Verify app loads without errors**

Run: `python -c "import src.ui.app"` (won't fully run Streamlit but validates imports)

- [ ] **Step 3: Commit**

```bash
git add src/ui/app.py
git commit -m "feat(ui): add Voice Style selector to sidebar with V2 disabled state"
```

---

### Task 6: Wire `voice_style` through generate view

**Files:**
- Modify: `src/ui/views/generate.py:14-16,124-189`

- [ ] **Step 1: Add `VOICE_STYLE_OPTIONS` to imports**

In `src/ui/views/generate.py`, update line 14-16 to add the import:

```python
from src.ui.pipeline_runner import (
    CreativeBrief, PipelineRunner, ScriptSegment, StyleConfig,
    VOICE_OPTIONS, TTS_MODEL_OPTIONS, VOICE_STYLE_OPTIONS,
)
```

- [ ] **Step 2: Wire `voice_style` into `_build_brief()`**

In `src/ui/views/generate.py`, in the `_build_brief()` function, add after line 130 (after the `tts_model` resolution):

```python
    voice_style_name = st.session_state.get("voice_style_name", "Auto (LLM decides)")
    voice_style = VOICE_STYLE_OPTIONS.get(voice_style_name, "auto")
```

Then add `voice_style=voice_style` to the `kwargs.update(...)` call around line 173-178. The updated block:

```python
    kwargs.update(
        voice_id=voice_id,
        tts_model=tts_model,
        voice_style=voice_style,
        caption_style=st.session_state.get("caption_style", "bold_white"),
        tags=tags,
    )
```

- [ ] **Step 3: Verify import works**

Run: `python -c "from src.ui.views.generate import _build_brief"`

- [ ] **Step 4: Commit**

```bash
git add src/ui/views/generate.py
git commit -m "feat(ui): wire voice_style from sidebar into CreativeBrief"
```

---

### Task 7: Final integration test and cleanup

**Files:**
- Test: `tests/test_brief_processor.py`
- Test: `tests/test_pipeline_runner.py`

- [ ] **Step 1: Run the full test suite**

Run: `pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 2: Verify V3 prompt file has no placeholder artifacts**

Run: `grep -c '{voice_style_guidance}' prompts/brief_processor_v3.md`
Expected: exactly 1 (the placeholder that gets replaced at runtime)

- [ ] **Step 3: Verify voice style slugs in pipeline_runner match brief_processor guidance keys**

Run: `python -c "
from src.ui.pipeline_runner import VOICE_STYLE_OPTIONS
from src.pipeline.brief_processor import VOICE_STYLE_GUIDANCE
slugs = set(VOICE_STYLE_OPTIONS.values())
keys = set(VOICE_STYLE_GUIDANCE.keys())
assert slugs == keys, f'Mismatch: {slugs.symmetric_difference(keys)}'
print('All style slugs match guidance keys')
"`
Expected: "All style slugs match guidance keys"

- [ ] **Step 4: Commit any fixes if needed**

If any issues found, fix and commit:
```bash
git add -A
git commit -m "fix: address integration test findings for V3 audio tags"
```
