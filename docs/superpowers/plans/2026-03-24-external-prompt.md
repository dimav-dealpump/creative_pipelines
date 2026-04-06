# External Prompt + Findies Context Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move the BriefProcessor system prompt to an external markdown file enriched with Findies product context, so the prompt can be edited without touching Python code.

**Architecture:** The prompt lives at `prompts/brief_processor.md`. `BriefProcessor.__init__` reads it once via `Path.read_text()`. The `SYSTEM_PROMPT` class constant is removed. Dockerfile updated to copy the `prompts/` directory.

**Tech Stack:** Python, pathlib, pytest

**Spec:** `docs/superpowers/specs/2026-03-24-external-prompt-design.md`

---

## File Structure

| File | Action | Responsibility |
|------|--------|---------------|
| `prompts/brief_processor.md` | Create | System prompt with Findies context |
| `src/pipeline/brief_processor.py` | Modify | Load prompt from file instead of constant |
| `tests/test_brief_processor.py` | Modify | Add prompt loading/missing tests |
| `Dockerfile` | Modify | Add `COPY prompts/` line |
| `.dockerignore` | Modify | Add `!prompts/` safeguard |

---

### Task 1: Create the prompt file

**Files:**
- Create: `prompts/brief_processor.md`

- [ ] **Step 1: Create directory and prompt file**

Create `prompts/brief_processor.md` with this exact content:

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

- [ ] **Step 2: Commit**

```bash
git add prompts/brief_processor.md
git commit -m "feat: add external system prompt with Findies product context"
```

---

### Task 2: Wire up prompt loading in BriefProcessor

**Files:**
- Modify: `src/pipeline/brief_processor.py:112-139`
- Modify: `tests/test_brief_processor.py` (add 2 new tests)

**Context:** Currently `BriefProcessor` has a `SYSTEM_PROMPT` class constant (lines 115-136) and `__init__` only sets `self.provider` (line 138-139). The `process()` method references `self.SYSTEM_PROMPT` on line 164. We need to:
1. Add a module-level `_PROMPT_PATH` constant
2. Load the file in `__init__` with error handling
3. Remove the `SYSTEM_PROMPT` constant
4. Update `process()` to use `self._system_prompt`

- [ ] **Step 1: Write the failing tests**

Add these two tests to `tests/test_brief_processor.py` at the end of the file:

```python
class TestSystemPromptLoading:
    def test_system_prompt_loads_from_file(self):
        """Prompt file loads and contains expected Findies content."""
        provider = _make_mock_provider({"full_script": "", "segments": []})
        processor = BriefProcessor(provider=provider)
        assert "Findies" in processor._system_prompt
        assert "visual_search_queries" in processor._system_prompt

    def test_system_prompt_missing_raises(self, tmp_path, monkeypatch):
        """Missing prompt file raises clear FileNotFoundError."""
        monkeypatch.setattr(
            "src.pipeline.brief_processor._PROMPT_PATH",
            tmp_path / "nonexistent.md",
        )
        provider = _make_mock_provider({"full_script": "", "segments": []})
        with pytest.raises(FileNotFoundError, match="System prompt not found"):
            BriefProcessor(provider=provider)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py::TestSystemPromptLoading -v`
Expected: FAIL — `_PROMPT_PATH` doesn't exist yet, `_system_prompt` attribute not found.

- [ ] **Step 3: Implement prompt loading**

In `src/pipeline/brief_processor.py`:

1. Add module-level constant after `logger` (line 16):

```python
_PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "brief_processor.md"
```

2. Replace the `SYSTEM_PROMPT` class constant (lines 115-136) and `__init__` (lines 138-139) with:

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
```

3. In `process()` (line 164), change `self.SYSTEM_PROMPT` to `self._system_prompt`:

```python
        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_msg},
        ]
```

- [ ] **Step 4: Run all brief_processor tests**

Run: `pytest tests/test_brief_processor.py -v`
Expected: ALL tests pass (38 existing + 2 new = 40 total). The `TestProcessPopulatesProcessingCost` tests (lines 495-508) instantiate `BriefProcessor()` without a provider — they will load the prompt file from disk, which now exists from Task 1.

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor.py
git commit -m "refactor: load system prompt from external file instead of class constant"
```

---

### Task 3: Update Dockerfile

**Files:**
- Modify: `Dockerfile:31-32`

- [ ] **Step 1: Add COPY prompts/ line**

In the Dockerfile, add `COPY prompts/ /app/prompts/` after `COPY src/` (line 31) and before `COPY tests/` (line 32):

```dockerfile
COPY --from=builder /app/.venv /app/.venv
COPY pyproject.toml ./
COPY src/ /app/src/
COPY prompts/ /app/prompts/
COPY tests/ /app/tests/
```

- [ ] **Step 2: Add `!prompts/` safeguard to `.dockerignore`**

Add this line to `.dockerignore` to prevent future exclusion patterns from accidentally hiding the prompts directory:

```
!prompts/
```

- [ ] **Step 3: Verify Docker build works**

```bash
docker compose build
```

Expected: Build succeeds.

- [ ] **Step 4: Verify prompt loads in container**

```bash
docker compose run --rm --entrypoint python app -c "from src.pipeline.brief_processor import BriefProcessor; from unittest.mock import MagicMock; p=MagicMock(); p.call.return_value=({},0.0); bp=BriefProcessor(provider=p); print('Prompt loaded:', len(bp._system_prompt), 'chars')"
```

Expected: Prints `Prompt loaded: <number> chars` without errors.

- [ ] **Step 5: Commit**

```bash
git add Dockerfile .dockerignore
git commit -m "chore: copy prompts/ directory into Docker image"
```
