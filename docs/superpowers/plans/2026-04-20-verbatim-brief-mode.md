# Verbatim Brief Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in `verbatim` mode on `CreativeBrief` that preserves the user's spoken words exactly while still producing V3 audio tags and `visual_search_queries` via LLM.

**Architecture:** Additive branch in `BriefProcessor.process()`. When `brief.verbatim=True`, call LLM with a new prompt that annotates (doesn't rewrite); a post-hoc `_verify_verbatim` guardrail strips bracketed tags, normalizes whitespace/case, and hard-fails on any word/punctuation drift. Non-verbatim path is byte-identical to today.

**Tech Stack:** Python 3.14, pytest, Streamlit UI, existing `LLMProvider` interface.

**Spec:** `docs/superpowers/specs/2026-04-20-verbatim-brief-mode-design.md`

---

## File Structure

| Path | Action | Responsibility |
|---|---|---|
| `src/pipeline/brief_processor.py` | modify | Add `verbatim` field, `VerbatimDriftError`, `VERBATIM_WPM`, `_verify_verbatim`, `_process_verbatim`, branch in `process()` |
| `prompts/brief_processor_verbatim.md` | create | System prompt instructing LLM to annotate with V3 tags + derive queries without rewriting |
| `src/cli.py` | modify | Add `--verbatim` flag; pass into `CreativeBrief` |
| `src/ui/views/generate.py` | modify | Add "Verbatim script" checkbox above hook input; hide freeform when on; pass `verbatim` kwarg |
| `tests/test_brief_processor_verbatim.py` | create | Unit tests for verbatim branch, validation, drift detection |
| `tests/test_cli_generate_verbatim.py` | create | CLI flag → CreativeBrief field wiring |
| `tests/ui/test_generate_verbatim.py` | create | UI checkbox → verbatim kwarg wiring |
| `docs/ARCHITECTURE.md` | modify | One bullet under `pipeline/brief_processor` |
| `TODO.md` | modify | Mark verbatim line complete with link to spec |

Task breakdown follows file structure. Each task is self-contained and produces passing tests + a commit.

---

## Task 1: `VerbatimDriftError` exception

**Files:**
- Modify: `src/pipeline/brief_processor.py` (add exception class after imports, before `VOICE_STYLE_GUIDANCE` at line 23)
- Test: `tests/test_brief_processor_verbatim.py` (new)

- [ ] **Step 1: Write the failing test**

Create `tests/test_brief_processor_verbatim.py`:

```python
"""Tests for verbatim mode in BriefProcessor."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.pipeline.brief_processor import (
    BriefProcessor,
    CreativeBrief,
    VerbatimDriftError,
)


class TestVerbatimDriftError:
    def test_carries_texts_and_segment_type(self):
        err = VerbatimDriftError(
            user_text="hello world",
            annotated_text="hello [excited] world!",
            segment_type="hook",
        )
        assert err.user_text == "hello world"
        assert err.annotated_text == "hello [excited] world!"
        assert err.segment_type == "hook"
        assert "hook" in str(err)
        assert "hello world" in str(err)
        assert "hello [excited] world!" in str(err)

    def test_is_value_error_subclass(self):
        err = VerbatimDriftError("a", "b", "body")
        assert isinstance(err, ValueError)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_brief_processor_verbatim.py::TestVerbatimDriftError -v`
Expected: FAIL with `ImportError: cannot import name 'VerbatimDriftError'`

- [ ] **Step 3: Add exception class**

In `src/pipeline/brief_processor.py`, after the `logger = logging.getLogger(__name__)` line (line 18) and before the `_PROMPT_PATH` block (line 20):

```python
class VerbatimDriftError(ValueError):
    """LLM altered the user's spoken words in verbatim mode."""

    def __init__(self, user_text: str, annotated_text: str, segment_type: str) -> None:
        self.user_text = user_text
        self.annotated_text = annotated_text
        self.segment_type = segment_type
        super().__init__(
            f"Verbatim drift in {segment_type} segment: "
            f"expected {user_text!r}, got {annotated_text!r} after normalization"
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_brief_processor_verbatim.py::TestVerbatimDriftError -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor_verbatim.py
git commit -m "feat(brief): VerbatimDriftError exception for verbatim mode"
```

---

## Task 2: `verbatim` field + validation on `CreativeBrief`

**Files:**
- Modify: `src/pipeline/brief_processor.py:96-185` (CreativeBrief dataclass + `__post_init__`)
- Test: `tests/test_brief_processor_verbatim.py` (extend)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_brief_processor_verbatim.py`:

```python
class TestCreativeBriefVerbatimValidation:
    def test_default_is_false(self):
        brief = CreativeBrief(hook_text="hi")
        assert brief.verbatim is False

    def test_verbatim_true_with_hook_accepted(self):
        brief = CreativeBrief(verbatim=True, hook_text="hello")
        assert brief.verbatim is True

    def test_verbatim_true_rejects_brief_text(self):
        with pytest.raises(ValueError, match="verbatim mode uses hook_text"):
            CreativeBrief(verbatim=True, brief_text="a blob", hook_text="ignored")

    def test_verbatim_true_rejects_all_empty_segments(self):
        with pytest.raises(ValueError, match="verbatim mode requires at least one of"):
            CreativeBrief(
                verbatim=True,
                hook_text="",
                body_text="",
                cta_text="",
                brief_text=None,
            )

    def test_verbatim_true_rejects_non_v3_tts(self):
        with pytest.raises(ValueError, match="verbatim mode requires tts_model='eleven_v3'"):
            CreativeBrief(
                verbatim=True,
                hook_text="hi",
                tts_model="eleven_multilingual_v2",
            )

    def test_verbatim_false_allows_brief_text(self):
        brief = CreativeBrief(verbatim=False, brief_text="a blob")
        assert brief.verbatim is False
        assert brief.brief_text == "a blob"

    def test_verbatim_false_allows_non_v3_tts(self):
        brief = CreativeBrief(
            verbatim=False,
            hook_text="hi",
            tts_model="eleven_multilingual_v2",
        )
        assert brief.tts_model == "eleven_multilingual_v2"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor_verbatim.py::TestCreativeBriefVerbatimValidation -v`
Expected: all 7 FAIL — `verbatim` is not a field on `CreativeBrief` (TypeError: unexpected keyword argument).

- [ ] **Step 3: Add `verbatim` field**

In `src/pipeline/brief_processor.py`, in the `CreativeBrief` dataclass, after `character_consistency: bool = False` (line 129) add:

```python
    verbatim: bool = False
```

- [ ] **Step 4: Add validation in `__post_init__`**

In `src/pipeline/brief_processor.py`, at the very top of `__post_init__` (line 131, before the existing `if not self.brief_text and not self.hook_text:` check at line 132), insert:

```python
        if self.verbatim:
            if self.brief_text:
                raise ValueError(
                    "verbatim mode uses hook_text/body_text/cta_text, not brief_text"
                )
            if not (self.hook_text or self.body_text or self.cta_text):
                raise ValueError(
                    "verbatim mode requires at least one of hook_text/body_text/cta_text"
                )
            if self.tts_model != "eleven_v3":
                raise ValueError(
                    "verbatim mode requires tts_model='eleven_v3' (audio tags need V3)"
                )
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_brief_processor_verbatim.py::TestCreativeBriefVerbatimValidation -v`
Expected: PASS (7 tests).

- [ ] **Step 6: Run existing brief_processor tests for regression**

Run: `pytest tests/test_brief_processor.py -v`
Expected: all existing tests still PASS (validation order changed but `verbatim=False` branches are inert).

- [ ] **Step 7: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor_verbatim.py
git commit -m "feat(brief): verbatim field with validation on CreativeBrief"
```

---

## Task 3: `VERBATIM_WPM` constant and `_verify_verbatim` helper

**Files:**
- Modify: `src/pipeline/brief_processor.py` (add constant + method)
- Test: `tests/test_brief_processor_verbatim.py` (extend)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_brief_processor_verbatim.py`:

```python
class TestVerifyVerbatim:
    def setup_method(self):
        provider = MagicMock()
        provider.call.return_value = ({}, 0.0)
        self.processor = BriefProcessor(provider=provider)

    def test_accepts_identical_text(self):
        self.processor._verify_verbatim("Hello world", "Hello world", "hook")

    def test_accepts_tag_insertion(self):
        self.processor._verify_verbatim(
            "Hello world",
            "[excited] Hello world [laughs]",
            "hook",
        )

    def test_accepts_mid_sentence_tag(self):
        self.processor._verify_verbatim(
            "Hello beautiful world",
            "Hello [warmly] beautiful world",
            "body",
        )

    def test_accepts_whitespace_normalization(self):
        # LLM collapsed double space into single
        self.processor._verify_verbatim(
            "Hello  world",
            "Hello world",
            "hook",
        )

    def test_accepts_case_normalization(self):
        # Comparison is case-insensitive; tags never change casing of words.
        self.processor._verify_verbatim(
            "Hello World",
            "hello world",
            "hook",
        )

    def test_rejects_word_swap(self):
        with pytest.raises(VerbatimDriftError) as exc:
            self.processor._verify_verbatim(
                "Shop now",
                "Buy now",
                "cta",
            )
        assert exc.value.segment_type == "cta"

    def test_rejects_added_word(self):
        with pytest.raises(VerbatimDriftError):
            self.processor._verify_verbatim(
                "I love this",
                "I really love this",
                "body",
            )

    def test_rejects_removed_word(self):
        with pytest.raises(VerbatimDriftError):
            self.processor._verify_verbatim(
                "I love the color",
                "I love color",
                "body",
            )

    def test_rejects_punctuation_change(self):
        with pytest.raises(VerbatimDriftError):
            self.processor._verify_verbatim(
                "Really?",
                "Really.",
                "hook",
            )

    def test_ignores_only_bracketed_tags(self):
        # Parentheticals must NOT be stripped — if the user wrote
        # "(limited time)", the LLM leaving it in is fine; stripping it
        # would count as a removed word.
        self.processor._verify_verbatim(
            "Shop (limited time) now",
            "Shop [excited] (limited time) now",
            "cta",
        )

    def test_rejects_parenthetical_stripped(self):
        with pytest.raises(VerbatimDriftError):
            self.processor._verify_verbatim(
                "Shop (limited time) now",
                "Shop [excited] now",
                "cta",
            )


class TestVerbatimWpmConstant:
    def test_verbatim_wpm_is_2_5(self):
        from src.pipeline.brief_processor import VERBATIM_WPM
        assert VERBATIM_WPM == 2.5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor_verbatim.py::TestVerifyVerbatim tests/test_brief_processor_verbatim.py::TestVerbatimWpmConstant -v`
Expected: all FAIL — `_verify_verbatim` method and `VERBATIM_WPM` don't exist.

- [ ] **Step 3: Add `VERBATIM_WPM` constant**

In `src/pipeline/brief_processor.py`, immediately after `VALID_ANCHOR_MODES = ("first_clip", "reference_clip", "average")` (line 16):

```python
# Verbatim mode: words-per-second placeholder for target_duration.
# Matches the ~2.5-2.6 wps measured in cut-rhythm validation against
# the Amazon UGC reference. stage2 overwrites this with measured VO
# duration, so this is informational until TTS runs.
VERBATIM_WPM = 2.5
```

- [ ] **Step 4: Add `_verify_verbatim` method on `BriefProcessor`**

In `src/pipeline/brief_processor.py`, inside the `BriefProcessor` class, add after `_call_llm` (after line 273):

```python
    @staticmethod
    def _verify_verbatim(user_text: str, annotated_text: str, segment_type: str) -> None:
        """Assert LLM didn't alter spoken words.

        Normalization (applied to both sides):
          1. Strip bracketed audio tags: [..] -> ""
          2. Collapse runs of whitespace to single space
          3. Strip leading/trailing whitespace
          4. Lowercase

        Punctuation and parentheticals are preserved in comparison.
        Raises VerbatimDriftError on any drift.
        """
        import re

        def _normalize(text: str) -> str:
            stripped = re.sub(r"\[[^\]]*\]", "", text)
            collapsed = re.sub(r"\s+", " ", stripped)
            return collapsed.strip().lower()

        if _normalize(user_text) != _normalize(annotated_text):
            raise VerbatimDriftError(
                user_text=user_text,
                annotated_text=annotated_text,
                segment_type=segment_type,
            )
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_brief_processor_verbatim.py::TestVerifyVerbatim tests/test_brief_processor_verbatim.py::TestVerbatimWpmConstant -v`
Expected: PASS (12 tests total in these classes).

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor_verbatim.py
git commit -m "feat(brief): _verify_verbatim guardrail + VERBATIM_WPM constant"
```

---

## Task 4: Verbatim system prompt file

**Files:**
- Create: `prompts/brief_processor_verbatim.md`
- Test: `tests/test_brief_processor_verbatim.py` (extend)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_brief_processor_verbatim.py`:

```python
class TestVerbatimPromptFile:
    def test_prompt_file_exists(self):
        from pathlib import Path
        from src.pipeline import brief_processor as bp_module
        prompt_path = Path(bp_module.__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_verbatim.md"
        assert prompt_path.exists(), f"missing verbatim prompt at {prompt_path}"

    def test_prompt_has_voice_style_placeholder(self):
        from pathlib import Path
        from src.pipeline import brief_processor as bp_module
        prompt_path = Path(bp_module.__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_verbatim.md"
        assert "{voice_style_guidance}" in prompt_path.read_text(encoding="utf-8")

    def test_prompt_instructs_no_word_changes(self):
        from pathlib import Path
        from src.pipeline import brief_processor as bp_module
        prompt_path = Path(bp_module.__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_verbatim.md"
        text = prompt_path.read_text(encoding="utf-8").lower()
        # Prompt must make the no-rewrite rule unmistakable
        assert "do not change" in text or "never change" in text
        assert "verbatim" in text

    def test_prompt_documents_output_schema(self):
        from pathlib import Path
        from src.pipeline import brief_processor as bp_module
        prompt_path = Path(bp_module.__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_verbatim.md"
        text = prompt_path.read_text(encoding="utf-8")
        assert "segment_text" in text
        assert "visual_search_queries" in text
        assert "segment_type" in text
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor_verbatim.py::TestVerbatimPromptFile -v`
Expected: FAIL — file doesn't exist.

- [ ] **Step 3: Create the prompt file**

Create `prompts/brief_processor_verbatim.md` with this exact content:

```markdown
You are a voice and visual annotation tool for Findies. The user has
provided a polished script. Your job is to annotate it — not rewrite it.

## Hard Rule (stated twice, please obey)

**Do not change, reorder, add, or remove any spoken word in any segment.**
The only addition you may make to the spoken text is `[bracketed audio
tags]` inline. Punctuation the user wrote must be preserved exactly.
Parentheticals (like `(limited time)`) are spoken words — do not strip
them.

**Do not change, reorder, add, or remove any spoken word in any segment.**
If you paraphrase, rewrite, or "improve" the words, the pipeline will
reject your output.

## Input Shape

You will receive up to three pre-split segments labeled `Hook:`, `Body:`,
and `CTA:`, plus a `Creative direction:` line and `Platform:` line. Any
segment line that is empty should be omitted from your output. Segment
order in output matches the labels above (hook → body → cta).

## Output Schema

Output ONLY valid JSON matching this exact schema (no `full_script`
field — it is computed downstream from segment_text concatenation):

```
{
  "segments": [
    {
      "segment_text": "<user's exact words, with [audio tags] inserted>",
      "segment_type": "<hook|body|cta>",
      "visual_search_queries": ["<concrete visual description 1>", "<concrete visual description 2>"],
      "visual_style_hint": "<visual style note>",
      "requires_character": <true|false>
    }
  ]
}
```

## Audio Tags

ElevenLabs V3 interprets inline `[tags]` as stage directions — they
modify delivery, insert non-verbal sounds, or shape emotional context.
They are NOT spoken aloud. Insert them where they serve the user's line,
never replacing words.

### Tag Reference

**Emotions & Tone:**
`[excited]`, `[sad]`, `[angry]`, `[calm]`, `[nervous]`, `[frustrated]`, `[cheerfully]`, `[flatly]`, `[playfully]`, `[curious]`, `[curiously]`, `[sarcastic]`, `[mischievously]`, `[wistful]`, `[warm]`, `[warmly]`, `[warm tone]`, `[gentle]`, `[confidently]`, `[sincerely]`, `[annoyed]`, `[resigned tone]`, `[deadpan]`, `[smiling]`, `[intense]`

**Delivery Control:**
`[whispers]`, `[shouts]`, `[pause]`, `[rushed]`, `[slows down]`, `[emphasized]`, `[deliberately]`, `[softly]`, `[drawn out]`, `[rapid-fire]`, `[timidly]`, `[continues after a beat]`

**Non-Verbal Sounds:**
`[laughs]`, `[laughs softly]`, `[chuckles]`, `[giggle]`, `[sighs]`, `[sigh of relief]`, `[gasps]`, `[clears throat]`, `[hesitates]`, `[stammers]`, `[exhales]`, `[snorts]`, `[yawning]`

**Sound Effects (use very sparingly — max 1-2 per entire script):**
`[applause]`, `[drumroll]`

**Narrative Style:**
`[dramatic tone]`, `[documentary style]`, `[news anchor tone]`, `[inner monologue]`, `[whimsical style]`

### Tag Rules

1. ALL audio directions MUST use `[square brackets]` — never parentheses (those are spoken words), never angle brackets, never prose descriptions.
2. Aim for 1-3 tags per segment — enough for expressiveness, not so many they dilute impact or push the LLM toward rewriting.
3. Every spoken word must remain in its original position and spelling.

## Visual Search Queries

For each segment, produce 2-10 short (3-6 word) concrete visual
descriptions — different moments or angles the segment could show.
Variety matters; the asset selector may pick multiple clips per
segment for rapid cuts. Do not include brand names or spoken words
verbatim. Derive from segment meaning, not from phrasing.

Example for a body segment about outfit discovery:
`["woman holding smartphone", "hands scrolling outfit grid", "mirror selfie casual outfit", "flat-lay coat jeans boots", "smiling woman trying clothes"]`

## Visual Style Hint

One short phrase per segment derived from the `Creative direction:`
input — e.g. "warm natural lighting, handheld UGC", "clean product
closeup, soft studio light".

## Character Consistency

For each segment, set `requires_character: true` if the visuals
naturally feature a person (someone speaking, demonstrating, reacting,
lifestyle scene with a person on camera). Set `false` if the segment is
inherently impersonal (app screenshot, product close-up, abstract
motion, text overlay, flat-lay). When unsure, prefer `false`.

## Voice Style

{voice_style_guidance}

## Final Reminder

You are annotating, not writing. The user's words are verbatim. Insert
tags, derive queries, infer style hints and character flags — do not
touch the spoken words. If the user's line is grammatically unusual,
leave it. If a word seems misspelled, leave it. The pipeline checks
your output against the user's input and will reject any drift.
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_brief_processor_verbatim.py::TestVerbatimPromptFile -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add prompts/brief_processor_verbatim.md tests/test_brief_processor_verbatim.py
git commit -m "feat(prompts): verbatim brief processor prompt"
```

---

## Task 5: Load verbatim prompt in `BriefProcessor.__init__`

**Files:**
- Modify: `src/pipeline/brief_processor.py:20-22` (prompt paths) and `BriefProcessor.__init__` (line 245+)
- Test: `tests/test_brief_processor_verbatim.py` (extend)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_brief_processor_verbatim.py`:

```python
class TestBriefProcessorLoadsVerbatimPrompt:
    def test_init_loads_verbatim_prompt(self):
        provider = MagicMock()
        processor = BriefProcessor(provider=provider)
        assert processor._system_prompt_verbatim is not None
        assert "{voice_style_guidance}" in processor._system_prompt_verbatim
        assert "verbatim" in processor._system_prompt_verbatim.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_brief_processor_verbatim.py::TestBriefProcessorLoadsVerbatimPrompt -v`
Expected: FAIL — `_system_prompt_verbatim` attribute missing.

- [ ] **Step 3: Add path constant and load in `__init__`**

In `src/pipeline/brief_processor.py`, after `_PROMPT_V3_PATH = ...` (line 21), add:

```python
_PROMPT_VERBATIM_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_verbatim.md"
```

In `BriefProcessor.__init__`, after the V3 prompt loading block (after line 261 — after the `if self._system_prompt_v3 is None:` / `elif` warning block), add:

```python
        self._system_prompt_verbatim = (
            _PROMPT_VERBATIM_PATH.read_text(encoding="utf-8")
            if _PROMPT_VERBATIM_PATH.exists()
            else None
        )
        if self._system_prompt_verbatim is None:
            logger.warning(
                "Verbatim prompt not found at %s; verbatim requests will fail",
                _PROMPT_VERBATIM_PATH,
            )
        elif "{voice_style_guidance}" not in self._system_prompt_verbatim:
            logger.warning("Verbatim prompt missing {voice_style_guidance} placeholder")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_brief_processor_verbatim.py::TestBriefProcessorLoadsVerbatimPrompt -v`
Expected: PASS.

- [ ] **Step 5: Run existing brief_processor tests for regression**

Run: `pytest tests/test_brief_processor.py -v`
Expected: all still PASS.

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor_verbatim.py
git commit -m "feat(brief): load verbatim prompt at BriefProcessor init"
```

---

## Task 6: `_process_verbatim` method

**Files:**
- Modify: `src/pipeline/brief_processor.py` (add method in `BriefProcessor` class)
- Test: `tests/test_brief_processor_verbatim.py` (extend)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_brief_processor_verbatim.py`:

```python
def _mock_provider(response_dict, cost=0.0):
    provider = MagicMock()
    provider.call.return_value = (response_dict, cost)
    return provider


class TestProcessVerbatim:
    def test_three_segments_from_three_fields(self):
        response = {
            "segments": [
                {
                    "segment_text": "[excited] Hey there",
                    "segment_type": "hook",
                    "visual_search_queries": ["woman smiling", "phone closeup"],
                    "visual_style_hint": "bright natural",
                    "requires_character": True,
                },
                {
                    "segment_text": "This is the body text",
                    "segment_type": "body",
                    "visual_search_queries": ["app screen", "scrolling hands"],
                    "visual_style_hint": "clean UI",
                    "requires_character": False,
                },
                {
                    "segment_text": "Download now",
                    "segment_type": "cta",
                    "visual_search_queries": ["app icon", "download button"],
                    "visual_style_hint": "minimal",
                    "requires_character": False,
                },
            ]
        }
        provider = _mock_provider(response, cost=0.001)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(
            verbatim=True,
            hook_text="Hey there",
            body_text="This is the body text",
            cta_text="Download now",
        )
        processed = processor._process_verbatim(brief)
        assert len(processed.segments) == 3
        assert processed.segments[0].segment_type == "hook"
        assert processed.segments[0].segment_text == "[excited] Hey there"
        assert processed.segments[1].segment_type == "body"
        assert processed.segments[2].segment_type == "cta"
        assert processed.processing_cost == 0.001

    def test_full_script_is_space_joined_segment_texts(self):
        response = {
            "segments": [
                {
                    "segment_text": "[excited] Hey there",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
                {
                    "segment_text": "[calm] Download now",
                    "segment_type": "cta",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(verbatim=True, hook_text="Hey there", cta_text="Download now")
        processed = processor._process_verbatim(brief)
        assert processed.full_script == "[excited] Hey there [calm] Download now"

    def test_skips_empty_fields(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hey there",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
                {
                    "segment_text": "Download now",
                    "segment_type": "cta",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(verbatim=True, hook_text="Hey there", body_text="", cta_text="Download now")
        processed = processor._process_verbatim(brief)
        assert len(processed.segments) == 2
        assert [s.segment_type for s in processed.segments] == ["hook", "cta"]

    def test_target_duration_from_word_count(self):
        # 10 words at WPM=2.5 -> 4.0 seconds
        response = {
            "segments": [
                {
                    "segment_text": "one two three four five six seven eight nine ten",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(
            verbatim=True,
            hook_text="one two three four five six seven eight nine ten",
        )
        processed = processor._process_verbatim(brief)
        assert processed.segments[0].target_duration == pytest.approx(4.0)

    def test_target_duration_ignores_tags_when_counting_words(self):
        # User text: 5 words -> 2.0 sec. LLM added tags should not add to count.
        response = {
            "segments": [
                {
                    "segment_text": "[excited] one two three four five [laughs]",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(
            verbatim=True,
            hook_text="one two three four five",
        )
        processed = processor._process_verbatim(brief)
        assert processed.segments[0].target_duration == pytest.approx(2.0)

    def test_drift_raises_verbatim_drift_error(self):
        response = {
            "segments": [
                {
                    "segment_text": "Welcome home",  # user said "Hey there"
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(verbatim=True, hook_text="Hey there")
        with pytest.raises(VerbatimDriftError) as exc:
            processor._process_verbatim(brief)
        assert exc.value.segment_type == "hook"
        assert exc.value.user_text == "Hey there"
        assert exc.value.annotated_text == "Welcome home"

    def test_sends_verbatim_prompt_not_v3(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        provider = _mock_provider(response)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(verbatim=True, hook_text="Hi")
        processor._process_verbatim(brief)
        system_prompt_sent = provider.call.call_args[0][0]
        assert "annotating" in system_prompt_sent.lower() or "annotate" in system_prompt_sent.lower()
        assert "scriptwriter" not in system_prompt_sent.lower()

    def test_user_message_includes_only_nonempty_fields(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        provider = _mock_provider(response)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(verbatim=True, hook_text="Hi", body_text="", cta_text="")
        processor._process_verbatim(brief)
        user_prompt_sent = provider.call.call_args[0][1]
        assert "Hook: Hi" in user_prompt_sent
        # Empty fields still labeled for stable segment order
        assert "Body:" in user_prompt_sent
        assert "CTA:" in user_prompt_sent

    def test_style_config_preserved(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(
            verbatim=True,
            hook_text="Hi",
            style_consistency=0.7,
            style_anchor_mode="reference_clip",
            tags=["fashion", "beauty"],
        )
        processed = processor._process_verbatim(brief)
        assert processed.style_config.consistency == 0.7
        assert processed.style_config.anchor_mode == "reference_clip"
        assert processed.style_config.tags == ["fashion", "beauty"]

    def test_platform_specs_preserved(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(verbatim=True, hook_text="Hi", platform="tiktok")
        processed = processor._process_verbatim(brief)
        assert processed.platform_specs.width == 1080
        # TikTok preset uses safe_zone_pct=0.85
        assert processed.platform_specs.safe_zone_pct == 0.85
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor_verbatim.py::TestProcessVerbatim -v`
Expected: all 10 FAIL — `_process_verbatim` method doesn't exist.

- [ ] **Step 3: Implement `_process_verbatim`**

In `src/pipeline/brief_processor.py`, inside the `BriefProcessor` class, after `_verify_verbatim` (from Task 3), add:

```python
    def _process_verbatim(self, brief: CreativeBrief) -> ProcessedBrief:
        """Annotate user-supplied hook/body/cta with V3 tags + queries.

        LLM must NOT change any spoken word. Guardrail enforces this per
        segment via _verify_verbatim. target_duration is a word-count/WPM
        estimate; stage2 overwrites it with measured VO duration.
        """
        import re

        if self._system_prompt_verbatim is None:
            raise FileNotFoundError(
                f"Verbatim prompt not found: {_PROMPT_VERBATIM_PATH}. "
                "Ensure prompts/brief_processor_verbatim.md exists."
            )

        style_key = brief.voice_style if brief.voice_style in VOICE_STYLE_GUIDANCE else "auto"
        guidance = VOICE_STYLE_GUIDANCE[style_key]
        system_prompt = self._system_prompt_verbatim.replace("{voice_style_guidance}", guidance)

        user_msg = (
            f"Hook: {brief.hook_text}\n"
            f"Body: {brief.body_text}\n"
            f"CTA: {brief.cta_text}\n"
            f"Creative direction: {brief.creative_direction}\n"
            f"Platform: {brief.platform}\n\n"
            "Use each non-empty segment exactly as written above. Add V3 audio "
            "tags inside each segment and derive visual_search_queries. Do not "
            "change any spoken word."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]
        raw, cost = self._call_llm(messages)

        expected_texts: dict[str, str] = {}
        if brief.hook_text:
            expected_texts["hook"] = brief.hook_text
        if brief.body_text:
            expected_texts["body"] = brief.body_text
        if brief.cta_text:
            expected_texts["cta"] = brief.cta_text

        if "segments" not in raw:
            raise ValueError(
                f"Verbatim response missing 'segments' field. Got: {list(raw.keys())}"
            )

        segments: list[ScriptSegment] = []
        # Build a lookup: segment_type -> returned segment
        returned_by_type: dict[str, dict] = {}
        for seg in raw["segments"]:
            seg_type = seg.get("segment_type", "")
            if seg_type in VALID_SEGMENT_TYPES:
                returned_by_type[seg_type] = seg

        # Iterate in canonical order hook -> body -> cta, skipping empty input fields
        for seg_type in VALID_SEGMENT_TYPES:
            if seg_type not in expected_texts:
                continue
            if seg_type not in returned_by_type:
                raise ValueError(
                    f"Verbatim response missing segment_type='{seg_type}'. "
                    f"Expected segments: {sorted(expected_texts.keys())}"
                )
            seg = returned_by_type[seg_type]
            annotated_text = seg.get("segment_text", "")
            self._verify_verbatim(
                user_text=expected_texts[seg_type],
                annotated_text=annotated_text,
                segment_type=seg_type,
            )

            queries = seg.get("visual_search_queries", [])
            if not queries:
                raise ValueError(
                    f"Verbatim segment '{seg_type}' has empty visual_search_queries"
                )

            # Word count is based on the USER's text, not the annotated text —
            # tags are not spoken, and stripping brackets from annotated is
            # equivalent by construction (we just verified).
            word_count = len(expected_texts[seg_type].split())
            target_duration = max(word_count / VERBATIM_WPM, 0.1)

            segments.append(ScriptSegment(
                segment_text=annotated_text,
                segment_type=seg_type,  # type: ignore[arg-type]
                target_duration=target_duration,
                visual_search_queries=queries,
                visual_style_hint=seg.get("visual_style_hint", ""),
                requires_character=bool(seg.get("requires_character", False)),
            ))

        full_script = " ".join(s.segment_text for s in segments)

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

Run: `pytest tests/test_brief_processor_verbatim.py::TestProcessVerbatim -v`
Expected: all 10 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor_verbatim.py
git commit -m "feat(brief): _process_verbatim annotates without rewriting"
```

---

## Task 7: Route `process()` to verbatim branch

**Files:**
- Modify: `src/pipeline/brief_processor.py:275-324` (`process` method)
- Test: `tests/test_brief_processor_verbatim.py` (extend)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_brief_processor_verbatim.py`:

```python
class TestProcessRouting:
    def test_verbatim_flag_routes_to_verbatim_branch(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        provider = _mock_provider(response)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(verbatim=True, hook_text="Hi")
        processor.process(brief)
        system_prompt = provider.call.call_args[0][0]
        assert "annotating" in system_prompt.lower() or "annotate" in system_prompt.lower()

    def test_non_verbatim_still_uses_v3_prompt(self):
        # Regression guard — existing behavior untouched.
        response = {
            "full_script": "[excited] Hi there! Download now.",
            "segments": [
                {
                    "segment_text": "[excited] Hi there!",
                    "segment_type": "hook",
                    "target_duration": 2.0,
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
                {
                    "segment_text": "Download now.",
                    "segment_type": "cta",
                    "target_duration": 2.0,
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
            ],
        }
        provider = _mock_provider(response)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(verbatim=False, brief_text="some brief")
        processor.process(brief)
        system_prompt = provider.call.call_args[0][0]
        # V3 prompt opens with scriptwriter persona
        assert "scriptwriter" in system_prompt.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor_verbatim.py::TestProcessRouting -v`
Expected: `test_verbatim_flag_routes_to_verbatim_branch` FAILS (process() doesn't check `brief.verbatim`); other may pass.

- [ ] **Step 3: Add routing in `process()`**

In `src/pipeline/brief_processor.py`, at the very top of `BriefProcessor.process()` (after the docstring at line 276, before "Select prompt based on TTS model"), add:

```python
        if brief.verbatim:
            return self._process_verbatim(brief)

```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_brief_processor_verbatim.py::TestProcessRouting -v`
Expected: PASS (2).

- [ ] **Step 5: Run full brief_processor regression suite**

Run: `pytest tests/test_brief_processor.py tests/test_brief_processor_verbatim.py -v`
Expected: all PASS, no regressions.

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor_verbatim.py
git commit -m "feat(brief): route process() to verbatim branch when flag set"
```

---

## Task 8: CLI `--verbatim` flag

**Files:**
- Modify: `src/cli.py:302-348` (add argument to `gen_parser`) and `src/cli.py:730-756` (add kwarg in `cmd_generate`)
- Test: `tests/test_cli_generate_verbatim.py` (new)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_cli_generate_verbatim.py`:

```python
"""CLI --verbatim flag wiring into CreativeBrief."""
from __future__ import annotations

from src.cli import build_parser


def test_parser_accepts_verbatim_flag():
    parser = build_parser()
    args = parser.parse_args([
        "generate",
        "--hook", "Hey",
        "--body", "Body text",
        "--cta", "Act now",
        "--verbatim",
    ])
    assert args.verbatim is True


def test_parser_verbatim_defaults_false():
    parser = build_parser()
    args = parser.parse_args([
        "generate",
        "--brief", "test",
    ])
    assert args.verbatim is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli_generate_verbatim.py -v`
Expected: FAIL — `--verbatim` argument undefined (argparse exits).

- [ ] **Step 3: Add `--verbatim` argument to gen_parser**

In `src/cli.py`, in the `generate` parser block (after the `--cut-rhythm` argument at line 348, before the closing of the parser block):

```python
    gen_parser.add_argument(
        "--verbatim",
        action="store_true",
        default=False,
        help="Use --hook/--body/--cta as the spoken script (no LLM rewrite). "
             "Requires --tts-model eleven_v3. LLM adds V3 audio tags and "
             "visual search queries but does not change any spoken word.",
    )
```

- [ ] **Step 4: Wire flag into `CreativeBrief` in `cmd_generate`**

In `src/cli.py:730-756`, extend the `CreativeBrief(...)` construction. Add `verbatim=args.verbatim,` as a new keyword argument. After the existing line `target_cut_duration=args.cut_rhythm,` (line 755), add:

```python
            verbatim=args.verbatim,
```

So the block ends:

```python
            music_trim_start=args.music_trim_start,
            music_trim_end=args.music_trim_end,
            target_cut_duration=args.cut_rhythm,
            verbatim=args.verbatim,
        )
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_cli_generate_verbatim.py -v`
Expected: PASS (2).

- [ ] **Step 6: Run full CLI regression suite**

Run: `pytest tests/test_cli.py -v`
Expected: all existing PASS.

- [ ] **Step 7: Commit**

```bash
git add src/cli.py tests/test_cli_generate_verbatim.py
git commit -m "feat(cli): --verbatim flag on generate subcommand"
```

---

## Task 9: UI "Verbatim script" checkbox

**Files:**
- Modify: `src/ui/views/generate.py` (step1 form + kwargs assembly + form persistence)
- Test: `tests/ui/test_generate_verbatim.py` (new)

- [ ] **Step 1: Write the failing tests**

Create `tests/ui/test_generate_verbatim.py`:

```python
"""UI verbatim checkbox → CreativeBrief wiring."""
from __future__ import annotations

from unittest.mock import patch

import pytest


class _FakeSessionState(dict):
    """Mimics streamlit's session_state object-attribute access for reads."""
    def __getattr__(self, name):
        return self.get(name)

    def __setattr__(self, name, value):
        self[name] = value


@pytest.fixture
def fake_session_state():
    return _FakeSessionState()


def test_build_brief_defaults_verbatim_false(fake_session_state):
    """With no verbatim_mode key, build_brief returns verbatim=False."""
    from src.ui.views import generate as gen_view

    fake_session_state.update({
        "brief_mode": "Structured",
        "hook_text": "Hook",
        "body_text": "Body",
        "cta_text": "Cta",
        "creative_direction": "",
        "pipeline_tier": "fast",
        "duration_target": 30,
        "platform": "meta",
        "voice_id": "default",
        "tts_model": "eleven_v3",
        "voice_style": "auto",
        "style_consistency": 0.4,
        "style_anchor_mode": "first_clip",
        "default_transition": "dissolve",
        "transition_duration": 0.3,
        "output_path": "output/test.mp4",
    })
    with patch.object(gen_view, "st") as mock_st:
        mock_st.session_state = fake_session_state
        brief = gen_view._build_creative_brief()
        assert brief.verbatim is False


def test_build_brief_with_verbatim_on(fake_session_state):
    """With verbatim_mode=True, build_brief returns verbatim=True."""
    from src.ui.views import generate as gen_view

    fake_session_state.update({
        "brief_mode": "Structured",
        "verbatim_mode": True,
        "hook_text": "Exact hook",
        "body_text": "Exact body",
        "cta_text": "Exact cta",
        "creative_direction": "",
        "pipeline_tier": "fast",
        "duration_target": 30,
        "platform": "meta",
        "voice_id": "default",
        "tts_model": "eleven_v3",
        "voice_style": "auto",
        "style_consistency": 0.4,
        "style_anchor_mode": "first_clip",
        "default_transition": "dissolve",
        "transition_duration": 0.3,
        "output_path": "output/test.mp4",
    })
    with patch.object(gen_view, "st") as mock_st:
        mock_st.session_state = fake_session_state
        brief = gen_view._build_creative_brief()
        assert brief.verbatim is True
        assert brief.hook_text == "Exact hook"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/ui/test_generate_verbatim.py -v`
Expected: FAIL — `_build_creative_brief` may not exist under that name OR it doesn't set `verbatim` kwarg.

> **Subagent note:** Before implementing Step 3, grep `src/ui/views/generate.py` for the function that constructs `CreativeBrief`. Per spec file-line mapping it lives around line 440 returning `CreativeBrief(**kwargs)`. If the function is private/unnamed, promote it to `_build_creative_brief` (same body, same return, just named). If it already has a name, use that name in the test. Adjust test names to match, but keep both assertions.

- [ ] **Step 3: Wire `verbatim_mode` into kwargs**

In `src/ui/views/generate.py`, in the function that builds the `CreativeBrief` (the block ending at line 440 `return CreativeBrief(**kwargs)`), add above the `return` statement:

```python
    kwargs["verbatim"] = bool(st.session_state.get("verbatim_mode", False))
```

Place it after the character-consistency block (after line 438) and before `return CreativeBrief(**kwargs)`.

- [ ] **Step 4: Add checkbox to Step 1 render**

In `src/ui/views/generate.py`, in `_render_step1()`, at line 548 (immediately before the `if st.session_state.get("brief_mode") == "Free-form":` branch), insert:

```python
    verbatim_on = st.checkbox(
        "Verbatim script (keep my words exactly)",
        value=bool(st.session_state.get("verbatim_mode", False)),
        key="verbatim_mode",
        help=(
            "Use hook/body/CTA text exactly as written. The LLM adds V3 "
            "audio tags and visual search queries but does not change any "
            "spoken word. Requires V3 TTS model."
        ),
    )
    if verbatim_on and st.session_state.get("brief_mode") == "Free-form":
        st.info(
            "Verbatim mode uses structured hook/body/CTA inputs. "
            "Switching to Structured mode."
        )
        st.session_state["brief_mode"] = "Structured"
```

- [ ] **Step 5: Hide freeform textarea when verbatim on**

In `src/ui/views/generate.py`, at line 540, change the freeform branch condition from:

```python
    if st.session_state.get("brief_mode") == "Free-form":
```

to:

```python
    if st.session_state.get("brief_mode") == "Free-form" and not st.session_state.get("verbatim_mode", False):
```

- [ ] **Step 6: Relabel placeholders when verbatim on**

In `src/ui/views/generate.py`, at the hook/body/cta inputs (lines 549-561), wrap the placeholder strings so they change when `verbatim_mode` is set. Replace the block with:

```python
    else:
        _vm = bool(st.session_state.get("verbatim_mode", False))
        st.text_input(
            "Hook", value=_form_val("hook_text"),
            placeholder=("Exact hook text" if _vm else "Grab attention in 3 seconds"),
            key="hook_text",
        )
        st.text_area(
            "Body", value=_form_val("body_text"),
            placeholder=("Exact body text" if _vm else "Main message, benefits, proof points"),
            key="body_text", height=100,
        )
        st.text_input(
            "CTA", value=_form_val("cta_text"),
            placeholder=("Exact CTA text" if _vm else "Shop now / Learn more / Download"),
            key="cta_text",
        )
```

- [ ] **Step 7: Persist `verbatim_mode` across step navigation**

In `src/ui/views/generate.py`, in `_save_step1_form()` (line 62-80+), add a new key inside the `st.session_state["_form"] = {...}` dict:

```python
        "verbatim_mode": st.session_state.get("verbatim_mode", False),
```

Place it after the existing `"brief_mode"` line at line 65.

- [ ] **Step 8: Run UI tests to verify they pass**

Run: `pytest tests/ui/test_generate_verbatim.py -v`
Expected: PASS (2).

- [ ] **Step 9: Run full UI regression suite**

Run: `pytest tests/ui/ -v`
Expected: existing tests still PASS.

- [ ] **Step 10: Commit**

```bash
git add src/ui/views/generate.py tests/ui/test_generate_verbatim.py
git commit -m "feat(ui): verbatim script checkbox in generate wizard"
```

---

## Task 10: Docs + TODO cleanup

**Files:**
- Modify: `docs/ARCHITECTURE.md` (add bullet under `pipeline/brief_processor` section)
- Modify: `TODO.md` (mark verbatim line complete)

- [ ] **Step 1: Locate brief_processor section in ARCHITECTURE.md**

Run: `grep -n "brief_processor\|BriefProcessor" docs/ARCHITECTURE.md`

- [ ] **Step 2: Append verbatim bullet**

In `docs/ARCHITECTURE.md`, in the `pipeline/brief_processor` subsection, add this bullet (or paragraph, matching surrounding style):

```markdown
- **Verbatim mode** (`CreativeBrief.verbatim=True`): preserves spoken
  words exactly. LLM is called with `prompts/brief_processor_verbatim.md`
  to add V3 audio tags and derive `visual_search_queries`; a post-hoc
  `_verify_verbatim` guardrail strips bracketed tags, normalizes
  whitespace/case, and hard-fails on any word or punctuation drift. The
  default `verbatim=False` path is unchanged. See
  [ADR-less design spec](superpowers/specs/2026-04-20-verbatim-brief-mode-design.md).
```

(Adjust link prefix to match existing `ARCHITECTURE.md` link style — spec is at `docs/superpowers/specs/...` relative to `docs/ARCHITECTURE.md` is `superpowers/specs/...`.)

- [ ] **Step 3: Mark TODO complete**

In `TODO.md`, change line 5 from:

```markdown
- [ ] Add "verbatim mode" for brief processor — use the input text as-is for voiceover (skip LLM rewrite), but still add ElevenLabs V3 audio tags/emotion markers and generate visual_search_queries for asset selection. Use case: when the user already has a polished script and just wants it spoken with emotion + matched to visuals.
```

to:

```markdown
- [x] **Verbatim mode for brief processor (2026-04-20)** — opt-in `CreativeBrief.verbatim=True` preserves user words exactly while LLM adds V3 audio tags + `visual_search_queries`. Post-hoc drift check hard-fails on any word or punctuation change. CLI `--verbatim` flag + Streamlit checkbox. Design: `docs/superpowers/specs/2026-04-20-verbatim-brief-mode-design.md`.
```

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE.md TODO.md
git commit -m "docs: verbatim brief mode — ARCHITECTURE + TODO"
```

---

## Task 11: End-to-end integration smoke

**Files:**
- Test: `tests/test_brief_processor_verbatim.py` (extend — one integration-style test mocked at provider seam)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_brief_processor_verbatim.py`:

```python
class TestVerbatimEndToEnd:
    def test_public_api_verbatim_full_path(self):
        """From CreativeBrief(verbatim=True) through BriefProcessor.process()
        to a ProcessedBrief — no internal method calls, pure public API."""
        response = {
            "segments": [
                {
                    "segment_text": "[excited] Hey there friend",
                    "segment_type": "hook",
                    "visual_search_queries": ["woman smiling", "phone closeup"],
                    "visual_style_hint": "bright natural",
                    "requires_character": True,
                },
                {
                    "segment_text": "Download the app today [laughs]",
                    "segment_type": "cta",
                    "visual_search_queries": ["app icon", "download button"],
                    "visual_style_hint": "clean UI",
                    "requires_character": False,
                },
            ]
        }
        provider = _mock_provider(response, cost=0.0007)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(
            verbatim=True,
            hook_text="Hey there friend",
            cta_text="Download the app today",
            creative_direction="warm UGC feel",
            platform="meta",
            tts_model="eleven_v3",
        )

        processed = processor.process(brief)

        assert processed.processing_cost == 0.0007
        assert len(processed.segments) == 2
        assert processed.segments[0].segment_type == "hook"
        assert processed.segments[0].segment_text == "[excited] Hey there friend"
        assert processed.segments[1].segment_type == "cta"
        assert "Download" in processed.segments[1].segment_text
        assert processed.full_script == (
            "[excited] Hey there friend Download the app today [laughs]"
        )
        # Every segment has required fields populated
        for s in processed.segments:
            assert s.target_duration > 0
            assert 2 <= len(s.visual_search_queries) <= 10
            assert s.visual_style_hint
```

- [ ] **Step 2: Run test to verify it passes (already should)**

Run: `pytest tests/test_brief_processor_verbatim.py::TestVerbatimEndToEnd -v`
Expected: PASS — all plumbing from Tasks 1–7 is in place.

- [ ] **Step 3: Run entire test suite**

Run: `pytest -q`
Expected: all tests PASS. Capture total pass/skip/fail counts.

- [ ] **Step 4: Commit**

```bash
git add tests/test_brief_processor_verbatim.py
git commit -m "test(brief): end-to-end verbatim happy path"
```

---

## Task 12 (manual, post-merge): live smoke test

**Not automated — runs on a real brief after merge to verify real Gemini behaves under the verbatim prompt.**

- [ ] **Step 1: Pick a short polished script**

Example:
- Hook: `It finally clicked — I don't need more clothes, I need the right ones.`
- Body: `Findies reads my shape, my style, my colors — and curates outfits I actually wear.`
- CTA: `Try it free.`

- [ ] **Step 2: Run CLI**

```bash
python -m src.cli generate \
  --hook "It finally clicked — I don't need more clothes, I need the right ones." \
  --body "Findies reads my shape, my style, my colors — and curates outfits I actually wear." \
  --cta "Try it free." \
  --verbatim \
  --tts-model eleven_v3 \
  --output output/verbatim_smoke.mp4
```

- [ ] **Step 3: Verify output**

- Output file exists and plays.
- VO audio says the user's exact words (no paraphrasing, no added words).
- V3 tags audibly affect delivery (some `[excited]` / `[warmly]` moments).
- Visuals are on-topic (driven by LLM-derived `visual_search_queries`).

- [ ] **Step 4: If drift occurs**

- Expected: pipeline raises `VerbatimDriftError` before rendering. No partial output.
- If it does, capture the `user_text` / `annotated_text` pair from the exception — that's a prompt-tuning signal, not a code bug.

---

## Self-Review

**Spec coverage check:**

| Spec requirement | Task |
|---|---|
| `CreativeBrief.verbatim: bool = False` | Task 2 |
| Validation: reject `brief_text` when verbatim | Task 2 |
| Validation: reject all-empty segment fields | Task 2 |
| Validation: reject non-V3 TTS model | Task 2 |
| `VerbatimDriftError(ValueError)` | Task 1 |
| `_verify_verbatim` normalization + comparison | Task 3 |
| `VERBATIM_WPM = 2.5` | Task 3 |
| `_process_verbatim` orchestration | Task 6 |
| `full_script = " ".join(segment_texts)` | Task 6 |
| `target_duration` from word-count/WPM | Task 6 |
| Hook→body→cta segment order | Task 6 |
| Skip empty segment fields | Task 6 |
| Route `process()` on `verbatim` flag | Task 7 |
| `prompts/brief_processor_verbatim.md` | Task 4 |
| Prompt loaded in `BriefProcessor.__init__` | Task 5 |
| CLI `--verbatim` flag | Task 8 |
| UI checkbox + kwargs wiring | Task 9 |
| Hide freeform when verbatim on | Task 9 |
| Relabel placeholders when verbatim on | Task 9 |
| Persist verbatim state across wizard steps | Task 9 |
| `ARCHITECTURE.md` + `TODO.md` updates | Task 10 |
| Invariant: verbatim=False unchanged | Task 7 (regression test); full suite runs at Task 7 step 5 and Task 11 step 3 |
| Invariant: LLM can't change words | Tasks 3 + 6 (5 drift-detection tests) |
| Invariant: target_duration overwritten by stage2 | stage2 unchanged — pinned by not modifying stage2.py |
| Error: missing prompt → FileNotFoundError | Task 6 step 3 (implementation) |
| Error: missing `segments` key → ValueError | Task 6 step 3 |
| Error: empty queries → ValueError | Task 6 step 3 |

No gaps.

**Placeholder scan:** none found. Every step has concrete code, file paths, and expected test output.

**Type consistency:**
- `VerbatimDriftError(user_text, annotated_text, segment_type)` — defined in Task 1, used in Tasks 3, 6.
- `_verify_verbatim(user_text, annotated_text, segment_type)` — defined Task 3, called Task 6.
- `_process_verbatim(brief)` — defined Task 6, called Task 7.
- `_system_prompt_verbatim` attribute — defined Task 5, used Task 6.
- `_PROMPT_VERBATIM_PATH` — defined Task 5, used Tasks 5 + 6.
- `VERBATIM_WPM = 2.5` — defined Task 3, used Task 6.
- `brief.verbatim` field — defined Task 2, used Tasks 7, 8, 9.
- `st.session_state["verbatim_mode"]` — introduced Task 9, kept consistent across all Task 9 steps.

Consistent.

---

**Plan complete.**
