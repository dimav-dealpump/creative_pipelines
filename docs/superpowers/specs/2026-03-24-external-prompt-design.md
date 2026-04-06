# External Prompt + Findies Context Design

## Goal

Move the BriefProcessor system prompt from a Python string constant to an external markdown file at `prompts/brief_processor.md`, and enrich it with Findies product context so the LLM produces better ad copy and visual search queries.

## Architecture

The prompt lives as a standalone markdown file. `BriefProcessor.__init__` reads it once via `Path.read_text()` and stores it as `self._system_prompt`. The `SYSTEM_PROMPT` class constant is removed. No templating engine — the file is read as-is.

---

## Prompt File

**Location:** `prompts/brief_processor.md`

**Content structure:**
1. Role and persona
2. Findies product context (what it is, features, audience, value props)
3. JSON output schema (unchanged from current)
4. Rules for segmentation, visual queries, style hints (enhanced with Findies knowledge)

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

Output ONLY valid JSON matching this exact schema:
{
  "full_script": "<complete voiceover script as a single string>",
  "segments": [
    {
      "segment_text": "<voiceover text for this segment>",
      "segment_type": "<hook|body|cta>",
      "target_duration": <seconds as float>,
      "visual_search_queries": ["<concrete visual description 1>", "<concrete visual description 2>"],
      "visual_style_hint": "<visual style note>"
    }
  ]
}

## Rules

- Write the full voiceover script from the provided hook, body, and CTA text
- Break it into segments: start with "hook", then one or more "body" segments, end with "cta"
- Segment durations MUST sum to the target duration
- visual_search_queries: 2-3 per segment. These must be CONCRETE visual descriptions suitable for video clip search (e.g. "close-up of hands scrolling through outfit options on phone", "woman smiling while checking herself in mirror wearing new outfit"). NOT abstract concepts.
- visual_style_hint: derive from the creative direction for each segment
- Keep the tone conversational, authentic, and relatable — like a real person sharing their experience, not a polished ad read
- Reference Findies naturally in the script — don't force it, weave it into the story
```

---

## Code Changes

### `src/pipeline/brief_processor.py`

**Remove:** `SYSTEM_PROMPT` class constant (lines 115-136)

**Add:** Prompt loading in `__init__`:

```python
from pathlib import Path

_PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "brief_processor.md"

class BriefProcessor:
    def __init__(self, provider: LLMProvider | None = None) -> None:
        self.provider = provider or create_llm_provider()
        if not _PROMPT_PATH.exists():
            raise FileNotFoundError(
                f"System prompt not found: {_PROMPT_PATH}. "
                "Ensure prompts/brief_processor.md exists at the project root."
            )
        self._system_prompt = _PROMPT_PATH.read_text(encoding="utf-8")
```

**Change:** `process()` uses `self._system_prompt` instead of `self.SYSTEM_PROMPT`.

### Constants

`_PROMPT_PATH` is module-level, resolved relative to the source file (3 levels up to project root + `prompts/`). This works both locally and in Docker (where `prompts/` would need to be copied into the image).

### Docker

Add `COPY prompts/ /app/prompts/` to the Dockerfile runtime stage, after `COPY src/`.

---

## Testing

Existing tests inject a mock provider or mock `_call_llm` — they never read the actual prompt. They continue to work unchanged.

**New tests:**

```python
def test_system_prompt_loads():
    """Prompt file loads and contains expected content."""
    provider = _make_mock_provider({"full_script": "", "segments": []})
    processor = BriefProcessor(provider=provider)
    assert "Findies" in processor._system_prompt
    assert "visual_search_queries" in processor._system_prompt

def test_system_prompt_missing(tmp_path, monkeypatch):
    """Missing prompt file raises clear FileNotFoundError."""
    monkeypatch.setattr(
        "src.pipeline.brief_processor._PROMPT_PATH",
        tmp_path / "nonexistent.md",
    )
    provider = _make_mock_provider({"full_script": "", "segments": []})
    with pytest.raises(FileNotFoundError, match="System prompt not found"):
        BriefProcessor(provider=provider)
```

**Note:** Tests that instantiate `BriefProcessor()` without a provider (e.g. `TestProcessPopulatesProcessingCost`) will now also load the prompt file. Since `prompts/brief_processor.md` is tracked in git, this works in all environments (local, CI, Docker).

---

## Files Modified

- Create: `prompts/brief_processor.md` — externalized system prompt with Findies context
- Modify: `src/pipeline/brief_processor.py` — load prompt from file instead of constant
- Modify: `Dockerfile` — add `COPY prompts/` line
- Modify: `.dockerignore` — ensure `prompts/` is NOT excluded
- Test: `tests/test_brief_processor.py` — add prompt loading test
