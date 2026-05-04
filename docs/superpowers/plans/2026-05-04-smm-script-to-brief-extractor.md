# SMM Script→Brief LLM Extractor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement `src/smm/extraction/` — given a VO script and SRT cues, emit a validated `ExtractionResult` (segments + optional outro) that the orchestrator can stitch into a full Brief.

**Architecture:** Pure-function `extract()` takes script/cues/palette/LLMClient, calls Claude 4.7 (Anthropic SDK with prompt caching), parses + validates JSON output, returns `ExtractionResult`. LLM I/O is behind an `LLMClient` Protocol so unit tests inject a `FakeLLMClient`; real Anthropic calls are gated by `RUN_EXTERNAL=1`. The CLI subcommand `smm extract` is a thin wrapper that emits the segments+outro YAML fragment.

**Tech Stack:** Python 3.11, anthropic SDK (new dependency), pydantic-settings (existing), pytest, dataclasses, YAML.

**Sub-spec:** `src/smm/specs/01-script-to-brief.md` (parent: `00-architecture.md`).

---

## File Structure

**New files:**
- `src/smm/extraction/__init__.py` — re-exports public API (`extract`, `ExtractionResult`, errors, `LLMClient`)
- `src/smm/extraction/extractor.py` — `extract()`, `ExtractionResult`, `LLMClient` Protocol, error types, validation
- `src/smm/extraction/prompts.py` — `build_system_prompt(palette)` + `format_user_prompt(script, srt_cues)`
- `src/smm/extraction/anthropic_client.py` — `AnthropicClient` implementing `LLMClient` with prompt caching
- `src/smm/cli_extract.py` — `extract_cmd` entry for CLI subcommand
- `tests/test_smm_extraction.py` — unit tests (FakeLLMClient injected)
- `tests/test_smm_extraction_prompts.py` — prompt-formatting unit tests
- `tests/test_smm_anthropic_client.py` — AnthropicClient unit tests (mocked SDK) + gated smoke
- `tests/test_smm_cli_extract.py` — CLI subcommand tests
- `tests/fixtures/smm/extraction/canned_response_happy.json` — happy-path LLM output
- `tests/fixtures/smm/extraction/sample_script.txt` — sample script text matching `full_sample.srt`

**Modified files:**
- `src/smm/cli.py` — add `extract` subparser
- `src/config.py` — add `anthropic_api_key: str = ""` to `Settings`
- `pyproject.toml` — add `anthropic = "^0.40.0"` to `[tool.poetry.dependencies]`

**Module boundaries:**
- `extractor.py` is pure (no I/O); takes an `LLMClient` and a `Palette` as parameters.
- `anthropic_client.py` is the only file that imports `anthropic`.
- `prompts.py` has no LLM dependency — formats strings only.
- CLI is thin: parse args → load palette + SRT → build LLMClient → call `extract()` → emit YAML fragment.

---

## Conventions for this plan

- All `pytest` runs use the project's host venv: `PYTHONPATH=src pytest tests/test_smm_extraction.py -v` (or per-test). Do not invoke docker compose.
- Commit after every task. Use `feat(smm-extract): ...` / `test(smm-extract): ...` / `chore(smm-extract): ...` prefixes.
- All code uses `from __future__ import annotations` at the top of each module (project convention).

---

## Task 0: Spec corrections preamble

This plan was written against an earlier snapshot of `src/smm/specs/01-script-to-brief.md`. Subsequent deep tech reviews surfaced spec/plan defects that were fixed out-of-band. Future executions of this plan should re-read the spec freshly rather than relying on what is captured below.

**Already applied in commit `fbf81b2` (deep-review fixes round 1):**
- C1 — Sub-spec 01 contiguity wording (segments must start at cue 1 and be contiguous; no gaps).
- I1 — Probe verdict reflected in spec.
- I2 — `caption_url` → `subtitle_url` rename across spec.

**Applied by this cleanup (deep-review fixes round 2):**
- Spec correction #1 — `pantone_colors: dict[str, str]` → `palette: Palette` in the public API signature.
- I8 — `_parse_json` now strips ```json fences before parsing.
- I7 — `LLMClient.complete` Protocol docstring sharpened (transport-error contract).
- I5 — `extract()` docstring carries a v0.x WARNING that validation is incomplete; orchestrator must not be wired.
- I4 — `import pytest` hoisted to module scope in `tests/test_smm_extraction.py`.
- I3 — AnthropicClient model rationale added to Task 6 step 5.
- Spec correction #7 — Task 4 gains positive contiguity tests (success path, not just negatives).

**Deferred (separate follow-up branch):**
- I6 — Frozen-dataclass ratchet on `src/smm/brief.py` value objects (Half / Segment / Outro / Brief). Tracked at `~/.claude/projects/.../memory/project_smm_brief_freeze_followup.md`.

> **Reminder for future agents:** Re-read `src/smm/specs/01-script-to-brief.md` from disk before starting any task. Do not rely on the spec text quoted in this plan.

---

## Task 1: Module scaffold + types + LLMClient protocol

**Files:**
- Create: `src/smm/extraction/__init__.py`
- Create: `src/smm/extraction/extractor.py`
- Test: `tests/test_smm_extraction.py`

- [ ] **Step 1: Write the failing test for module imports + types**

Create `tests/test_smm_extraction.py`:

```python
"""Unit tests for src/smm/extraction. Real LLM calls gated by RUN_EXTERNAL=1."""
from __future__ import annotations

import pytest

from smm.brief import Half, Outro, Segment


def test_extraction_module_exports_public_api():
    from smm.extraction import (
        ExtractionResult,
        ExtractionError,
        NoColorContentError,
        LLMClient,
        extract,
    )
    assert callable(extract)
    # Protocol class is a class
    assert isinstance(LLMClient, type)


def test_extraction_result_holds_segments_and_optional_outro():
    from smm.extraction import ExtractionResult
    seg = Segment(cue_range=[1, 1], base="red",
                  halves=[Half("black", "bold"), Half("cream", "elegant")])
    result = ExtractionResult(segments=[seg], outro=None)
    assert result.segments == [seg]
    assert result.outro is None


def test_extraction_errors_are_distinct_subclasses():
    from smm.extraction import ExtractionError, NoColorContentError
    assert issubclass(NoColorContentError, ExtractionError)
    assert issubclass(ExtractionError, RuntimeError)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=src pytest tests/test_smm_extraction.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'smm.extraction'`

- [ ] **Step 3: Create the module skeleton**

Create `src/smm/extraction/__init__.py`:

```python
"""LLM-driven extractor: VO script + SRT cues → segments + optional outro."""
from __future__ import annotations

from smm.extraction.extractor import (
    ExtractionError,
    ExtractionResult,
    LLMClient,
    NoColorContentError,
    extract,
)

__all__ = [
    "ExtractionError",
    "ExtractionResult",
    "LLMClient",
    "NoColorContentError",
    "extract",
]
```

Create `src/smm/extraction/extractor.py`:

```python
"""LLM-driven extractor for SMM color-combo segments.

Public API:
    extract(script, srt_cues, palette, *, llm) -> ExtractionResult

The extractor is pure: it takes an LLMClient (Protocol) and never performs I/O
itself. The orchestrator (sub-spec 07) is responsible for combining the result
with Source/HeygenConfig/CompositorConfig to write a full Brief.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from smm.brief import Outro, Segment
from smm.heygen.srt import SrtCue
from smm.pantone import Palette


class ExtractionError(RuntimeError):
    """Raised when the LLM output cannot be turned into a valid ExtractionResult."""


class NoColorContentError(ExtractionError):
    """Raised when the script does not mention recognizable colors (zero segments)."""


class LLMClient(Protocol):
    """Minimal LLM contract: take system + user prompts, return raw text response.

    Implementations are responsible for SDK setup, prompt caching, and surfacing
    transport errors. They do NOT parse the response — the extractor owns that.
    """

    def complete(self, *, system: str, user: str) -> str: ...


@dataclass
class ExtractionResult:
    """Output of `extract()`. Caller combines with Source/Compositor → full Brief."""

    segments: list[Segment]
    outro: Outro | None


def extract(
    script: str,
    srt_cues: list[SrtCue],
    palette: Palette,
    *,
    llm: LLMClient,
) -> ExtractionResult:
    """Extract color-combo segments from script + SRT cues using `llm`.

    Raises:
        ExtractionError: LLM JSON is invalid after one retry, or the result
            fails schema/color/cue validation.
        NoColorContentError: extractor parsed valid JSON but found zero segments.
    """
    raise NotImplementedError("implemented in Task 3+")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `PYTHONPATH=src pytest tests/test_smm_extraction.py -v`
Expected: 3 PASS

- [ ] **Step 5: Commit**

```bash
git add src/smm/extraction/__init__.py src/smm/extraction/extractor.py tests/test_smm_extraction.py
git commit -m "feat(smm-extract): scaffold extraction module + LLMClient protocol"
```

---

## Task 2: prompts.py — system prompt + user prompt formatting

**Files:**
- Create: `src/smm/extraction/prompts.py`
- Test: `tests/test_smm_extraction_prompts.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_smm_extraction_prompts.py`:

```python
"""Unit tests for prompt formatting (no LLM)."""
from __future__ import annotations

from pathlib import Path

from smm.heygen.srt import parse_srt
from smm.pantone import load_palette

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm"


def test_build_system_prompt_includes_all_palette_colors():
    from smm.extraction.prompts import build_system_prompt
    palette = load_palette()
    prompt = build_system_prompt(palette)
    for color in palette:
        assert color in prompt, f"system prompt missing palette color {color!r}"


def test_build_system_prompt_describes_output_schema():
    from smm.extraction.prompts import build_system_prompt
    palette = load_palette()
    prompt = build_system_prompt(palette)
    # Must describe expected JSON keys so the LLM emits the right shape
    for key in ("segments", "cue_range", "base", "halves", "contrast", "adj"):
        assert key in prompt, f"system prompt missing schema key {key!r}"


def test_build_system_prompt_documents_default_outro():
    """LLM must know to use FIND YOUR STYLE / COMMENT 'QUIZ' → BIO when script
    doesn't specify a CTA. Defaults are also enforced extractor-side, but the
    prompt should ask for them explicitly to keep behavior predictable."""
    from smm.extraction.prompts import build_system_prompt
    palette = load_palette()
    prompt = build_system_prompt(palette)
    assert "FIND YOUR STYLE" in prompt
    assert "QUIZ" in prompt


def test_build_system_prompt_states_single_cue_v1_rule():
    """LLM must split source text such that each segment maps to a single SRT cue."""
    from smm.extraction.prompts import build_system_prompt
    palette = load_palette()
    prompt = build_system_prompt(palette)
    # Either phrasing is acceptable; the rule must be stated
    assert ("single" in prompt.lower() and "cue" in prompt.lower()) \
        or "cue_range[start] == cue_range[end]" in prompt


def test_format_user_prompt_numbers_cues_with_text():
    from smm.extraction.prompts import format_user_prompt
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    out = format_user_prompt("My script", cues)
    # Format: [1] 00:00:00,000 → 00:00:04,356 — Red with black ...
    assert "[1]" in out
    assert "[2]" in out
    assert "00:00:00,000" in out
    assert "00:00:04,356" in out
    # Segment text must appear (single-line collapsed)
    assert "Red with black" in out


def test_format_user_prompt_separates_script_from_cues():
    """Spec: '{script}\\n\\n---\\n\\n{numbered_srt_cues}'."""
    from smm.extraction.prompts import format_user_prompt
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    out = format_user_prompt("My script", cues)
    assert "My script" in out
    assert "---" in out
    # Script comes before the separator, cues after
    sep_idx = out.index("---")
    assert out[:sep_idx].strip().endswith("My script")
    assert "[1]" in out[sep_idx:]


def test_format_user_prompt_collapses_multiline_cue_text():
    """SRT cue text may be multi-line ('Red with black feels bold, but\\nwith cream...').
    The user prompt must collapse to a single line so '[1] ts → ts — text' stays parseable."""
    from smm.extraction.prompts import format_user_prompt
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    out = format_user_prompt("scr", cues)
    for line in out.splitlines():
        if line.startswith("[1]"):
            assert "\n" not in line
            assert "feels bold" in line
            break
    else:
        raise AssertionError("no [1] line found in user prompt")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src pytest tests/test_smm_extraction_prompts.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'smm.extraction.prompts'`

- [ ] **Step 3: Implement prompts.py**

Create `src/smm/extraction/prompts.py`:

```python
"""Prompt-formatting helpers for the SMM extractor. No LLM dependency."""
from __future__ import annotations

from smm.heygen.srt import SrtCue
from smm.pantone import Palette


# Defaults the extractor injects when LLM omits outro fields.
# Keep in sync with extractor._DEFAULT_OUTRO_TEXT and _DEFAULT_OUTRO_SUBTITLE.
_DEFAULT_OUTRO_TEXT = "FIND YOUR STYLE"
_DEFAULT_OUTRO_SUBTITLE = 'COMMENT  "QUIZ"  →  BIO'


_SYSTEM_PROMPT_TEMPLATE = """\
You convert a short voiceover script into a structured "color combo" segment list \
for a social-media reel.

# Pipeline context
A reel narrator describes color combinations (e.g. "Red with black feels bold, \
but with cream, it feels elegant"). Each SRT cue (a chunk of subtitle text \
roughly 2-5 seconds long) corresponds to one color segment. A segment names a \
"base" color and two "halves" — each half pairs the base with a "contrast" \
color and gives an adjective (e.g. "bold").

# Canonical color list (the ONLY valid color names)
{color_list}

Any color you emit (in `base` or `contrast`) MUST be drawn from this list \
exactly. Do not paraphrase, lowercase variants only, no near-matches.

# Output JSON shape (emit ONLY this JSON, no prose)
{{
  "segments": [
    {{
      "cue_range": [<int>, <int>],
      "base": "<color from list>",
      "halves": [
        {{"contrast": "<color from list>", "adj": "<short adjective>"}},
        {{"contrast": "<color from list>", "adj": "<short adjective>"}}
      ]
    }}
  ],
  "outro": {{
    "cue_range": [<int>, <int>],
    "text": "<≤40-char CTA title>",
    "cta_subtitle": "<≤60-char pill subtitle>"
  }}
}}

# Hard rules
- Every segment MUST have cue_range[start] == cue_range[end] (v1 single-cue rule). \
Split source text so each segment maps to one SRT cue.
- Segments MUST be contiguous and non-overlapping. The first segment starts at cue 1. \
Each subsequent segment starts at the previous segment's cue index + 1.
- `halves` MUST contain exactly 2 entries.
- `adj` is a short evocative word from the script ("bold", "elegant", "soft"). \
Free-form — not validated against any list.
- If the script ends with a CTA / call-to-action that mentions no color (e.g. \
"comment 'quiz' for a guide"), emit it as `outro` covering those trailing cues. \
Otherwise omit the `outro` key entirely.
- If the outro text is not specified by the script, default to:
  text: "{default_outro_text}"
  cta_subtitle: '{default_outro_subtitle}'
- The union of segment cue_ranges and outro cue_range MUST cover ALL SRT cues \
[1..N]. No gaps, no overlap.

Output MUST be a single valid JSON object. Do not include any prose, code \
fences, or commentary.
"""


def build_system_prompt(palette: Palette) -> str:
    """Build the system prompt with the canonical color list embedded.

    The result is constant per palette, so it is the prompt-cache target on
    the AnthropicClient side.
    """
    color_list = "\n".join(f"- {name}" for name in sorted(palette))
    return _SYSTEM_PROMPT_TEMPLATE.format(
        color_list=color_list,
        default_outro_text=_DEFAULT_OUTRO_TEXT,
        default_outro_subtitle=_DEFAULT_OUTRO_SUBTITLE,
    )


def _format_timestamp(seconds: float) -> str:
    """Float seconds → 'HH:MM:SS,mmm' (SRT style)."""
    ms_total = int(round(seconds * 1000))
    hh, rem = divmod(ms_total, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def format_user_prompt(script: str, srt_cues: list[SrtCue]) -> str:
    """Format the user message: '{script}\\n\\n---\\n\\n{numbered_cues}'.

    Each cue is collapsed to a single line:
        [1] 00:00:00,000 → 00:00:04,356 — Red with black feels bold, but with cream, it feels elegant.
    """
    lines = []
    for c in srt_cues:
        single_line_text = " ".join(c.text.split())  # collapse whitespace + newlines
        ts0 = _format_timestamp(c.start_s)
        ts1 = _format_timestamp(c.end_s)
        lines.append(f"[{c.index}] {ts0} → {ts1} — {single_line_text}")
    cues_block = "\n".join(lines)
    return f"{script}\n\n---\n\n{cues_block}"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=src pytest tests/test_smm_extraction_prompts.py -v`
Expected: 7 PASS

- [ ] **Step 5: Commit**

```bash
git add src/smm/extraction/prompts.py tests/test_smm_extraction_prompts.py
git commit -m "feat(smm-extract): system + user prompt builders"
```

---

## Task 3: extract() — JSON parse + retry + happy-path ExtractionResult

**Files:**
- Modify: `src/smm/extraction/extractor.py`
- Create: `tests/fixtures/smm/extraction/canned_response_happy.json`
- Test: `tests/test_smm_extraction.py` (extends from Task 1)

- [ ] **Step 1: Create the canned happy-path fixture**

Create `tests/fixtures/smm/extraction/canned_response_happy.json`:

```json
{
  "segments": [
    {
      "cue_range": [1, 1],
      "base": "red",
      "halves": [
        {"contrast": "black", "adj": "bold"},
        {"contrast": "cream", "adj": "elegant"}
      ]
    },
    {
      "cue_range": [2, 2],
      "base": "pink",
      "halves": [
        {"contrast": "white", "adj": "soft"},
        {"contrast": "navy", "adj": "refined"}
      ]
    },
    {
      "cue_range": [3, 3],
      "base": "blue",
      "halves": [
        {"contrast": "white", "adj": "fresh"},
        {"contrast": "brown", "adj": "expensive"}
      ]
    },
    {
      "cue_range": [4, 4],
      "base": "yellow",
      "halves": [
        {"contrast": "white", "adj": "bright"},
        {"contrast": "black", "adj": "powerful"}
      ]
    },
    {
      "cue_range": [5, 5],
      "base": "gray",
      "halves": [
        {"contrast": "black", "adj": "minimal"},
        {"contrast": "burgundy", "adj": "rich"}
      ]
    },
    {
      "cue_range": [6, 6],
      "base": "purple",
      "halves": [
        {"contrast": "white", "adj": "dreamy"},
        {"contrast": "black", "adj": "dramatic"}
      ]
    }
  ],
  "outro": {
    "cue_range": [7, 8],
    "text": "FIND YOUR STYLE",
    "cta_subtitle": "COMMENT  \"QUIZ\"  →  BIO"
  }
}
```

- [ ] **Step 2: Write failing tests for happy path + retry behavior**

Append to `tests/test_smm_extraction.py`:

```python
import json
from pathlib import Path

from smm.heygen.srt import parse_srt
from smm.pantone import load_palette

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm"
EXTRACTION_FIX = FIXTURE_DIR / "extraction"


class FakeLLMClient:
    """Returns canned responses in order. Tracks calls for assertions."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system: str, user: str) -> str:
        self.calls.append((system, user))
        if not self.responses:
            raise AssertionError("FakeLLMClient ran out of canned responses")
        return self.responses.pop(0)


def _load_canned(name: str) -> str:
    return (EXTRACTION_FIX / name).read_text()


def test_extract_happy_path():
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([_load_canned("canned_response_happy.json")])
    result = extract("dummy script", cues, load_palette(), llm=llm)
    assert len(result.segments) == 6
    assert result.segments[0].base == "red"
    assert result.segments[0].halves[0].contrast == "black"
    assert result.segments[0].halves[0].adj == "bold"
    assert result.outro is not None
    assert result.outro.cue_range == [7, 8]
    assert result.outro.text == "FIND YOUR STYLE"
    assert len(llm.calls) == 1


def test_extract_invalid_json_retries_once():
    """First response is broken JSON; second is valid. Should succeed and call twice."""
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([
        "this is not json at all",
        _load_canned("canned_response_happy.json"),
    ])
    result = extract("dummy script", cues, load_palette(), llm=llm)
    assert len(result.segments) == 6
    assert len(llm.calls) == 2
    # The retry must use a stricter system prompt
    first_system, _ = llm.calls[0]
    second_system, _ = llm.calls[1]
    assert second_system != first_system
    assert "valid JSON" in second_system or "MUST" in second_system


def test_extract_invalid_json_fails_after_retry():
    """Both attempts fail to parse → ExtractionError."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient(["not json", "still not json"])
    import pytest as _pytest
    with _pytest.raises(ExtractionError, match="JSON"):
        extract("dummy script", cues, load_palette(), llm=llm)
    assert len(llm.calls) == 2


def test_extract_no_segments_raises_no_color_content():
    from smm.extraction import NoColorContentError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient(['{"segments": []}'])
    import pytest as _pytest
    with _pytest.raises(NoColorContentError):
        extract("script with no colors", cues, load_palette(), llm=llm)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `PYTHONPATH=src pytest tests/test_smm_extraction.py -v`
Expected: 4 FAIL with `NotImplementedError`

- [ ] **Step 4: Implement extract() with parse + retry + happy path**

Replace the `extract()` stub in `src/smm/extraction/extractor.py` (and add helpers below the existing types). Final state of `src/smm/extraction/extractor.py`:

```python
"""LLM-driven extractor for SMM color-combo segments.

Public API:
    extract(script, srt_cues, palette, *, llm) -> ExtractionResult

The extractor is pure: it takes an LLMClient (Protocol) and never performs I/O
itself. The orchestrator (sub-spec 07) is responsible for combining the result
with Source/HeygenConfig/CompositorConfig to write a full Brief.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

from smm.brief import Half, Outro, Segment
from smm.extraction.prompts import build_system_prompt, format_user_prompt
from smm.heygen.srt import SrtCue
from smm.pantone import Palette


_RETRY_SYSTEM_SUFFIX = (
    "\n\nIMPORTANT: Output MUST be a single valid JSON object. "
    "Do not include any prose, code fences, or commentary."
)
_DEFAULT_OUTRO_TEXT = "FIND YOUR STYLE"
_DEFAULT_OUTRO_SUBTITLE = 'COMMENT  "QUIZ"  →  BIO'
_MAX_OUTRO_TEXT = 40
_MAX_OUTRO_SUBTITLE = 60


class ExtractionError(RuntimeError):
    """Raised when the LLM output cannot be turned into a valid ExtractionResult."""


class NoColorContentError(ExtractionError):
    """Raised when the script does not mention recognizable colors (zero segments)."""


class LLMClient(Protocol):
    """Minimal LLM contract: take system + user prompts, return raw text response.

    Implementations are responsible for SDK setup, prompt caching, and surfacing
    transport errors. They do NOT parse the response — the extractor owns that.
    """

    def complete(self, *, system: str, user: str) -> str: ...


@dataclass
class ExtractionResult:
    """Output of `extract()`. Caller combines with Source/Compositor → full Brief."""

    segments: list[Segment]
    outro: Outro | None


def extract(
    script: str,
    srt_cues: list[SrtCue],
    palette: Palette,
    *,
    llm: LLMClient,
) -> ExtractionResult:
    """Extract color-combo segments from script + SRT cues using `llm`.

    Raises:
        ExtractionError: LLM JSON is invalid after one retry, or the result
            fails schema/color/cue validation.
        NoColorContentError: extractor parsed valid JSON but found zero segments.
    """
    system = build_system_prompt(palette)
    user = format_user_prompt(script, srt_cues)

    raw = llm.complete(system=system, user=user)
    try:
        data = _parse_json(raw)
    except ValueError:
        raw = llm.complete(system=system + _RETRY_SYSTEM_SUFFIX, user=user)
        try:
            data = _parse_json(raw)
        except ValueError as e:
            raise ExtractionError(
                f"LLM returned invalid JSON twice. Last attempt:\n{raw[:500]}"
            ) from e

    return _build_result(data, palette=palette, n_cues=len(srt_cues))


def _parse_json(raw: str) -> dict[str, Any]:
    """Strict JSON parse. Raises ValueError on failure."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("empty LLM response")
    return json.loads(raw)


def _build_result(
    data: dict[str, Any], *, palette: Palette, n_cues: int,
) -> ExtractionResult:
    """Convert parsed JSON dict → ExtractionResult, raising on validation error.

    Validation order:
      1. schema (presence + shape of `segments`)
      2. zero-segment short-circuit → NoColorContentError
      3. per-segment field validation (cue_range, halves, colors)  [Task 4]
      4. cross-segment validation (single-cue, contiguity, no-overlap, coverage) [Task 4]
      5. outro (defaults, length, cue placement)  [Task 5]
    """
    if not isinstance(data, dict):
        raise ExtractionError(f"top-level JSON must be an object; got {type(data).__name__}")
    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list):
        raise ExtractionError("missing or non-list `segments` in LLM output")
    if len(raw_segments) == 0:
        raise NoColorContentError("LLM emitted zero segments — script may have no color mentions")

    segments: list[Segment] = []
    for i, s in enumerate(raw_segments):
        if not isinstance(s, dict):
            raise ExtractionError(f"segment {i}: must be an object; got {type(s).__name__}")
        try:
            cue_range = list(s["cue_range"])
            base = s["base"]
            halves_raw = s["halves"]
        except KeyError as e:
            raise ExtractionError(f"segment {i}: missing required field {e}") from e
        if not isinstance(halves_raw, list):
            raise ExtractionError(f"segment {i}: `halves` must be a list")
        halves = [_build_half(h, seg_idx=i, half_idx=j) for j, h in enumerate(halves_raw)]
        segments.append(Segment(cue_range=cue_range, base=base, halves=halves))

    outro = _build_outro(data.get("outro"))
    return ExtractionResult(segments=segments, outro=outro)


def _build_half(h: Any, *, seg_idx: int, half_idx: int) -> Half:
    if not isinstance(h, dict):
        raise ExtractionError(
            f"segment {seg_idx} half {half_idx}: must be an object; got {type(h).__name__}"
        )
    try:
        return Half(contrast=h["contrast"], adj=h["adj"])
    except KeyError as e:
        raise ExtractionError(
            f"segment {seg_idx} half {half_idx}: missing required field {e}"
        ) from e


def _build_outro(raw: Any) -> Outro | None:
    """Stub for Task 3; full validation lands in Task 5."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ExtractionError(f"`outro` must be an object or null; got {type(raw).__name__}")
    cue_range = list(raw["cue_range"])  # KeyError → caller turns into ExtractionError
    text = raw.get("text") or _DEFAULT_OUTRO_TEXT
    subtitle = raw.get("cta_subtitle") or _DEFAULT_OUTRO_SUBTITLE
    return Outro(cue_range=cue_range, text=text, cta_subtitle=subtitle)
```

- [ ] **Step 5: Run tests to verify happy-path + retry tests pass**

Run: `PYTHONPATH=src pytest tests/test_smm_extraction.py -v`
Expected: All 4 tests in this task PASS (plus the 3 from Task 1).

- [ ] **Step 6: Commit**

```bash
git add src/smm/extraction/extractor.py tests/test_smm_extraction.py tests/fixtures/smm/extraction/canned_response_happy.json
git commit -m "feat(smm-extract): JSON parse + retry-once + happy path"
```

---

## Task 4: Color and cue-range validation

**Files:**
- Modify: `src/smm/extraction/extractor.py`
- Test: `tests/test_smm_extraction.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_smm_extraction.py`:

```python
import pytest


def _canned_with(segments: list, outro: dict | None = None) -> str:
    obj: dict = {"segments": segments}
    if outro is not None:
        obj["outro"] = outro
    return json.dumps(obj)


def test_extract_unknown_color_in_base_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {
            "cue_range": [1, 1],
            "base": "chartreuse",
            "halves": [
                {"contrast": "black", "adj": "bold"},
                {"contrast": "cream", "adj": "elegant"},
            ],
        }
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="chartreuse"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_unknown_color_in_contrast_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {
            "cue_range": [1, 1],
            "base": "red",
            "halves": [
                {"contrast": "chartreuse", "adj": "bold"},
                {"contrast": "cream", "adj": "elegant"},
            ],
        }
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="chartreuse"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_multi_cue_segment_raises():
    """v1 contract: cue_range[start] == cue_range[end] for every segment."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {
            "cue_range": [1, 2],
            "base": "red",
            "halves": [
                {"contrast": "black", "adj": "bold"},
                {"contrast": "cream", "adj": "elegant"},
            ],
        }
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="single|one cue"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_cue_range_out_of_bounds_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {
            "cue_range": [99, 99],
            "base": "red",
            "halves": [
                {"contrast": "black", "adj": "bold"},
                {"contrast": "cream", "adj": "elegant"},
            ],
        }
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="bounds|out of"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_overlapping_cue_ranges_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {"cue_range": [1, 1], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]},
        {"cue_range": [1, 1], "base": "blue",
         "halves": [{"contrast": "white", "adj": "x"}, {"contrast": "brown", "adj": "y"}]},
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="overlap"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_gap_in_cue_ranges_raises():
    """Segments cover [1,1] and [3,3] but not [2,2] and no outro covers it → error."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {"cue_range": [1, 1], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]},
        {"cue_range": [3, 3], "base": "blue",
         "halves": [{"contrast": "white", "adj": "x"}, {"contrast": "brown", "adj": "y"}]},
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="gap|coverage|uncovered"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_first_segment_must_start_at_cue_one():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {"cue_range": [2, 2], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]},
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="cue 1|start|coverage"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_segments_running_to_end_no_outro_ok():
    """Segments cover all 8 cues, no outro → valid."""
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 9)
    ]
    llm = FakeLLMClient([_canned_with(segments)])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert len(result.segments) == 8
    assert result.outro is None


def test_extract_halves_must_be_length_two():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {"cue_range": [1, 1], "base": "red",
         "halves": [{"contrast": "black", "adj": "bold"}]},  # only one half
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="halves"):
        extract("scr", cues, load_palette(), llm=llm)


# --- Positive contiguity tests (spec correction #7) ---
# Document the happy path of contiguity validation, complementing
# the negative tests above (gap, overlap, out-of-bounds, non-1 start).
# Note: the existing fixture full_sample.srt is 8 cues; these positive
# tests use a smaller in-memory cue list so they can stand alone.


def test_validate_coverage_contiguous_with_outro_succeeds():
    """Segments [1,1] [2,2] + outro [3,3] for a 3-cue SRT — happy path."""
    from smm.extraction import extract
    # Use first 3 cues from the fixture (load all, then truncate)
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")[:3]
    payload = _canned_with(
        [
            {"cue_range": [1, 1], "base": "red",
             "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]},
            {"cue_range": [2, 2], "base": "blue",
             "halves": [{"contrast": "white", "adj": "x"}, {"contrast": "brown", "adj": "y"}]},
        ],
        outro={"cue_range": [3, 3], "text": "FIND YOUR STYLE", "cta_subtitle": "OK"},
    )
    llm = FakeLLMClient([payload])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert len(result.segments) == 2
    assert result.outro is not None
    assert result.outro.cue_range == [3, 3]


def test_validate_coverage_contiguous_no_outro_succeeds():
    """Segments cover [1, n_cues] without outro — happy path of "last segment runs to end".

    Spec correction #7 originally specified `[1,1] [2,3]` for a 3-cue SRT, but
    v1 contract enforces `cue_range[start] == cue_range[end]` for every segment.
    The equivalent positive shape under v1 is N consecutive single-cue segments
    covering all cues.
    """
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")[:3]
    payload = _canned_with([
        {"cue_range": [1, 1], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]},
        {"cue_range": [2, 2], "base": "blue",
         "halves": [{"contrast": "white", "adj": "x"}, {"contrast": "brown", "adj": "y"}]},
        {"cue_range": [3, 3], "base": "yellow",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "white", "adj": "y"}]},
    ])
    llm = FakeLLMClient([payload])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert len(result.segments) == 3
    assert result.outro is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src pytest tests/test_smm_extraction.py -v`
Expected: most of the new tests FAIL (some may pass via _build_result raising on missing fields).

- [ ] **Step 3: Add validation logic to extractor.py**

In `src/smm/extraction/extractor.py`, replace the existing helpers (`_build_result`, `_build_half`, `_build_outro`) AND add the new validators (`_build_segment`, `_validate_segments`, `_validate_coverage`, `_validate_outro`). The full set of helpers below the public types should be exactly as shown:

```python
def _build_result(
    data: dict[str, Any], *, palette: Palette, n_cues: int,
) -> ExtractionResult:
    """Convert parsed JSON dict → ExtractionResult, raising on validation error."""
    if not isinstance(data, dict):
        raise ExtractionError(f"top-level JSON must be an object; got {type(data).__name__}")
    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list):
        raise ExtractionError("missing or non-list `segments` in LLM output")
    if len(raw_segments) == 0:
        raise NoColorContentError("LLM emitted zero segments — script may have no color mentions")

    segments = [_build_segment(s, idx=i) for i, s in enumerate(raw_segments)]
    outro = _build_outro(data.get("outro"))

    _validate_segments(segments, palette=palette, n_cues=n_cues)
    _validate_coverage(segments, outro=outro, n_cues=n_cues)
    if outro is not None:
        _validate_outro(outro, n_cues=n_cues, last_segment_end=segments[-1].cue_range[1])

    return ExtractionResult(segments=segments, outro=outro)


def _build_segment(s: Any, *, idx: int) -> Segment:
    if not isinstance(s, dict):
        raise ExtractionError(f"segment {idx}: must be an object; got {type(s).__name__}")
    try:
        cue_range_raw = s["cue_range"]
        base = s["base"]
        halves_raw = s["halves"]
    except KeyError as e:
        raise ExtractionError(f"segment {idx}: missing required field {e}") from e
    if not isinstance(cue_range_raw, list) or len(cue_range_raw) != 2:
        raise ExtractionError(
            f"segment {idx}: cue_range must be [start, end]; got {cue_range_raw!r}"
        )
    if not isinstance(halves_raw, list):
        raise ExtractionError(f"segment {idx}: `halves` must be a list")
    halves = [_build_half(h, seg_idx=idx, half_idx=j) for j, h in enumerate(halves_raw)]
    return Segment(cue_range=list(cue_range_raw), base=base, halves=halves)


def _validate_segments(
    segments: list[Segment], *, palette: Palette, n_cues: int,
) -> None:
    """Per-segment + cross-segment validation (palette, single-cue, ordering, no-overlap)."""
    prev_end = 0
    for i, seg in enumerate(segments):
        # color membership
        if seg.base not in palette:
            raise ExtractionError(
                f"segment {i}: base color {seg.base!r} not in canonical palette"
            )
        for j, h in enumerate(seg.halves):
            if h.contrast not in palette:
                raise ExtractionError(
                    f"segment {i} half {j}: contrast {h.contrast!r} not in canonical palette"
                )
        # halves length (v1: exactly 2)
        if len(seg.halves) != 2:
            raise ExtractionError(
                f"segment {i}: halves must be length 2; got {len(seg.halves)}"
            )
        # cue_range entries: int (not bool)
        a, b = seg.cue_range
        for x in (a, b):
            if not isinstance(x, int) or isinstance(x, bool):
                raise ExtractionError(
                    f"segment {i}: cue_range entries must be int; got {seg.cue_range!r}"
                )
        # bounds
        if a < 1 or b > n_cues:
            raise ExtractionError(
                f"segment {i}: cue_range {seg.cue_range} out of bounds "
                f"(valid range is [1, {n_cues}])"
            )
        # single-cue v1 contract
        if a != b:
            raise ExtractionError(
                f"segment {i}: cue_range {seg.cue_range} spans multiple cues; "
                f"v1 requires every segment to be exactly one cue (start == end)"
            )
        # ordering / overlap
        if a <= prev_end:
            raise ExtractionError(
                f"segment {i}: cue_range {seg.cue_range} overlaps previous "
                f"(previous ended at {prev_end})"
            )
        prev_end = b


def _validate_coverage(
    segments: list[Segment], *, outro: Outro | None, n_cues: int,
) -> None:
    """No gaps in [1, n_cues] between segments + (optional) outro."""
    expected = 1
    for i, seg in enumerate(segments):
        a, _ = seg.cue_range
        if a != expected:
            raise ExtractionError(
                f"segment {i}: cue_range starts at {a} but expected {expected}; "
                f"segments must start at cue 1 and be contiguous (no gaps)"
            )
        expected = seg.cue_range[1] + 1
    # `expected` now points at the cue immediately after the last segment.
    last_covered = expected - 1
    if outro is None:
        if last_covered != n_cues:
            raise ExtractionError(
                f"segments cover cues 1..{last_covered}; "
                f"need either segments through cue {n_cues} or an outro covering "
                f"cues {expected}..{n_cues}"
            )
    else:
        oa, ob = outro.cue_range
        if oa != expected or ob != n_cues:
            raise ExtractionError(
                f"outro cue_range {outro.cue_range} must be "
                f"[{expected}, {n_cues}] to fully cover the timeline"
            )


def _build_half(h: Any, *, seg_idx: int, half_idx: int) -> Half:
    if not isinstance(h, dict):
        raise ExtractionError(
            f"segment {seg_idx} half {half_idx}: must be an object; got {type(h).__name__}"
        )
    try:
        return Half(contrast=h["contrast"], adj=h["adj"])
    except KeyError as e:
        raise ExtractionError(
            f"segment {seg_idx} half {half_idx}: missing required field {e}"
        ) from e


def _build_outro(raw: Any) -> Outro | None:
    """Build Outro with default text/subtitle if missing. Full validation in _validate_outro (Task 5)."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ExtractionError(f"`outro` must be an object or null; got {type(raw).__name__}")
    try:
        cue_range_raw = raw["cue_range"]
    except KeyError as e:
        raise ExtractionError(f"outro: missing required field {e}") from e
    if not isinstance(cue_range_raw, list) or len(cue_range_raw) != 2:
        raise ExtractionError(
            f"outro: cue_range must be [start, end]; got {cue_range_raw!r}"
        )
    text = (raw.get("text") or "").strip() or _DEFAULT_OUTRO_TEXT
    subtitle = (raw.get("cta_subtitle") or "").strip() or _DEFAULT_OUTRO_SUBTITLE
    return Outro(cue_range=list(cue_range_raw), text=text, cta_subtitle=subtitle)


def _validate_outro(outro: Outro, *, n_cues: int, last_segment_end: int) -> None:
    """Stub for Task 5 (length checks). _validate_coverage already enforces placement."""
    return
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=src pytest tests/test_smm_extraction.py -v`
Expected: all tests PASS (Task 1 + Task 3 + Task 4).

- [ ] **Step 5: Commit**

```bash
git add src/smm/extraction/extractor.py tests/test_smm_extraction.py
git commit -m "feat(smm-extract): color + cue-range + coverage validation"
```

---

## Task 5: Outro length validation + outro defaults

**Files:**
- Modify: `src/smm/extraction/extractor.py`
- Test: `tests/test_smm_extraction.py`

- [ ] **Step 1: Write failing tests for outro defaults + length checks**

Append to `tests/test_smm_extraction.py`:

```python
def test_extract_outro_text_defaults_when_missing():
    """LLM omits `text` → extractor injects FIND YOUR STYLE."""
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 7)
    ]
    bad_outro = {"cue_range": [7, 8], "cta_subtitle": "DO IT"}  # no text
    llm = FakeLLMClient([_canned_with(segments, outro=bad_outro)])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert result.outro is not None
    assert result.outro.text == "FIND YOUR STYLE"
    assert result.outro.cta_subtitle == "DO IT"


def test_extract_outro_subtitle_defaults_when_missing():
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 7)
    ]
    bad_outro = {"cue_range": [7, 8], "text": "GO!"}  # no cta_subtitle
    llm = FakeLLMClient([_canned_with(segments, outro=bad_outro)])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert result.outro is not None
    assert result.outro.text == "GO!"
    assert result.outro.cta_subtitle == 'COMMENT  "QUIZ"  →  BIO'


def test_extract_outro_text_too_long_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 7)
    ]
    bad_outro = {"cue_range": [7, 8], "text": "X" * 41,
                 "cta_subtitle": "OK"}
    llm = FakeLLMClient([_canned_with(segments, outro=bad_outro)])
    with pytest.raises(ExtractionError, match="too long"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_outro_subtitle_too_long_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 7)
    ]
    bad_outro = {"cue_range": [7, 8], "text": "OK",
                 "cta_subtitle": "x" * 61}
    llm = FakeLLMClient([_canned_with(segments, outro=bad_outro)])
    with pytest.raises(ExtractionError, match="cta_subtitle"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_outro_misplaced_raises():
    """Outro cue_range that doesn't immediately follow last segment is invalid."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 5)
    ]
    bad_outro = {"cue_range": [7, 8], "text": "OK", "cta_subtitle": "OK"}  # gap at 5,6
    llm = FakeLLMClient([_canned_with(segments, outro=bad_outro)])
    with pytest.raises(ExtractionError, match="cover|fully"):
        extract("scr", cues, load_palette(), llm=llm)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src pytest tests/test_smm_extraction.py -v -k outro`
Expected: text/subtitle length tests FAIL; defaults tests may already pass (the Task 4 _build_outro uses `or` defaults).

- [ ] **Step 3: Implement length validation + final outro validator**

In `src/smm/extraction/extractor.py`, replace `_validate_outro` with:

```python
def _validate_outro(outro: Outro, *, n_cues: int, last_segment_end: int) -> None:
    """Length checks for outro text/subtitle. Coverage already enforced upstream."""
    if len(outro.text) > _MAX_OUTRO_TEXT:
        raise ExtractionError(
            f"outro.text too long ({len(outro.text)} > {_MAX_OUTRO_TEXT})"
        )
    if len(outro.cta_subtitle) > _MAX_OUTRO_SUBTITLE:
        raise ExtractionError(
            f"outro.cta_subtitle too long ({len(outro.cta_subtitle)} > {_MAX_OUTRO_SUBTITLE})"
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=src pytest tests/test_smm_extraction.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Sanity-check the extractor result is a valid Brief input**

Add an integration-flavored test to `tests/test_smm_extraction.py` that proves the extractor's output round-trips through `validate_brief`:

```python
def test_extract_result_passes_brief_validation():
    """Wire ExtractionResult into a Brief and validate it. Smoke test for the orchestrator path."""
    from smm.brief import (
        Brief, CompositorConfig, HeygenConfig, Source, SourceArtifacts,
        validate_brief,
    )
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([_load_canned("canned_response_happy.json")])
    result = extract("scr", cues, load_palette(), llm=llm)

    brief = Brief(
        schema_version=1,
        source=Source(
            script="scr",
            heygen=HeygenConfig(avatar_id="a", voice_id="v"),
            artifacts=SourceArtifacts(
                video_path=str(FIXTURE_DIR / "full_sample.mp4"),
                srt_path=str(FIXTURE_DIR / "full_sample.srt"),
                duration_s=33.802,
            ),
        ),
        segments=result.segments,
        outro=result.outro,
        compositor=CompositorConfig(),
    )
    validate_brief(brief, palette=load_palette(), srt_cues=cues)
```

Run: `PYTHONPATH=src pytest tests/test_smm_extraction.py::test_extract_result_passes_brief_validation -v`
Expected: PASS (no warnings: full coverage 1..6 + outro 7..8).

- [ ] **Step 6: Commit**

```bash
git add src/smm/extraction/extractor.py tests/test_smm_extraction.py
git commit -m "feat(smm-extract): outro length validation + defaults + brief round-trip"
```

---

## Task 6: AnthropicClient with prompt caching + add anthropic dep + Settings

**Files:**
- Modify: `pyproject.toml`
- Modify: `src/config.py`
- Create: `src/smm/extraction/anthropic_client.py`
- Test: `tests/test_smm_anthropic_client.py`

- [ ] **Step 1: Add anthropic to project dependencies**

Edit `pyproject.toml`:

In the `[tool.poetry.dependencies]` block, after the line `google-genai = "^1.0"`, add:

```
anthropic = "^0.40.0"
```

Run: `poetry lock --no-update && poetry install` (or your existing install workflow).

If `poetry` is unavailable in the host venv, run: `pip install 'anthropic>=0.40.0,<0.50.0'`

Verify: `python -c "import anthropic; print(anthropic.__version__)"` — should print a 0.4x version.

- [ ] **Step 2: Add anthropic_api_key to Settings**

Edit `src/config.py`. Find the line:

```python
    openai_api_key: str = ""
    gemini_api_key: str = ""
```

Replace with:

```python
    openai_api_key: str = ""
    gemini_api_key: str = ""
    anthropic_api_key: str = ""
```

- [ ] **Step 3: Write failing tests for AnthropicClient**

Create `tests/test_smm_anthropic_client.py`:

```python
"""Unit tests for AnthropicClient. Real API calls gated by RUN_EXTERNAL=1."""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest


def test_anthropic_client_complete_returns_text_from_first_block():
    """Mock the SDK and verify the client extracts text from response.content[0].text."""
    from smm.extraction.anthropic_client import AnthropicClient

    mock_block = MagicMock()
    mock_block.text = "RESPONSE_TEXT"
    mock_response = MagicMock()
    mock_response.content = [mock_block]

    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_response

    with patch("smm.extraction.anthropic_client.anthropic.Anthropic",
               return_value=mock_client):
        client = AnthropicClient(api_key="fake")
        out = client.complete(system="SYS", user="USR")
        assert out == "RESPONSE_TEXT"


def test_anthropic_client_uses_prompt_caching_on_system():
    """The system block must be tagged with cache_control: ephemeral."""
    from smm.extraction.anthropic_client import AnthropicClient

    mock_block = MagicMock()
    mock_block.text = "{}"
    mock_response = MagicMock()
    mock_response.content = [mock_block]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_response

    with patch("smm.extraction.anthropic_client.anthropic.Anthropic",
               return_value=mock_client):
        client = AnthropicClient(api_key="fake")
        client.complete(system="SYS", user="USR")

    args, kwargs = mock_client.messages.create.call_args
    system_arg = kwargs["system"]
    # System must be a list of blocks (the only way to attach cache_control)
    assert isinstance(system_arg, list), "system must be a list of blocks for cache_control"
    assert system_arg[0]["type"] == "text"
    assert system_arg[0]["text"] == "SYS"
    assert system_arg[0]["cache_control"] == {"type": "ephemeral"}


def test_anthropic_client_default_model_is_claude_4_7():
    """Spec: Claude 4.7. Default model id is `claude-opus-4-7`."""
    from smm.extraction.anthropic_client import AnthropicClient
    assert AnthropicClient.DEFAULT_MODEL == "claude-opus-4-7"


def test_anthropic_client_passes_temperature_zero():
    """Extraction is deterministic; temperature must be 0 by default."""
    from smm.extraction.anthropic_client import AnthropicClient

    mock_block = MagicMock()
    mock_block.text = "{}"
    mock_response = MagicMock()
    mock_response.content = [mock_block]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_response

    with patch("smm.extraction.anthropic_client.anthropic.Anthropic",
               return_value=mock_client):
        client = AnthropicClient(api_key="fake")
        client.complete(system="SYS", user="USR")

    _, kwargs = mock_client.messages.create.call_args
    assert kwargs["temperature"] == 0.0
    assert kwargs["model"] == "claude-opus-4-7"
    assert kwargs["max_tokens"] >= 2048


def test_anthropic_client_no_api_key_raises():
    from smm.extraction.anthropic_client import AnthropicClient
    client = AnthropicClient(api_key="")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        client.complete(system="s", user="u")


def test_anthropic_client_empty_response_raises():
    from smm.extraction.anthropic_client import AnthropicClient

    mock_response = MagicMock()
    mock_response.content = []  # empty
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_response

    with patch("smm.extraction.anthropic_client.anthropic.Anthropic",
               return_value=mock_client):
        client = AnthropicClient(api_key="fake")
        with pytest.raises(RuntimeError, match="empty"):
            client.complete(system="s", user="u")


@pytest.mark.skipif(
    os.environ.get("RUN_EXTERNAL") != "1",
    reason="RUN_EXTERNAL=1 required for live Anthropic call",
)
def test_anthropic_client_smoke_real_api():
    """Real round-trip — costs a few cents per run."""
    from smm.extraction.anthropic_client import AnthropicClient
    client = AnthropicClient()  # picks up settings.anthropic_api_key
    out = client.complete(
        system='Reply with the JSON object {"ok": true}.',
        user="ping",
    )
    assert "ok" in out.lower()
    assert "true" in out.lower()
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `PYTHONPATH=src pytest tests/test_smm_anthropic_client.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'smm.extraction.anthropic_client'` (the `RUN_EXTERNAL` smoke test is skipped).

- [ ] **Step 5: Implement AnthropicClient**

> **Model rationale:** Claude Opus 4.7 selected because it's the latest Claude
> family member as of 2026-05; revisit when 4.8 ships. Per memory: model IDs
> are stable strings, not aliases.

Create `src/smm/extraction/anthropic_client.py`:

```python
"""Anthropic SDK adapter implementing LLMClient.

Prompt caching (ephemeral) is enabled on the system block. Since the system
prompt is constant per palette, every call after the first hits the cache.

Real API is used only when explicitly invoked. Unit tests mock anthropic.Anthropic.
"""
from __future__ import annotations

import anthropic

from src.config import settings


class AnthropicClient:
    """LLMClient backed by claude-opus-4-7 with prompt caching."""

    DEFAULT_MODEL = "claude-opus-4-7"
    DEFAULT_MAX_TOKENS = 4096

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else settings.anthropic_api_key
        self.model = model or self.DEFAULT_MODEL
        self.max_tokens = max_tokens or self.DEFAULT_MAX_TOKENS
        self._client: anthropic.Anthropic | None = None

    def _get_client(self) -> anthropic.Anthropic:
        if self._client is None:
            if not self._api_key:
                raise ValueError(
                    "ANTHROPIC_API_KEY not configured. Set anthropic_api_key in .env"
                )
            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    def complete(self, *, system: str, user: str) -> str:
        """Call Claude with cached system prompt + user message. Return raw text."""
        client = self._get_client()
        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=0.0,
            system=[
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ],
            messages=[{"role": "user", "content": user}],
        )
        if not response.content:
            raise RuntimeError("Anthropic returned empty content (possibly content filtered)")
        block = response.content[0]
        # Use getattr to keep the protocol loose if SDK adds new block types
        text = getattr(block, "text", None)
        if not isinstance(text, str):
            raise RuntimeError(
                f"Anthropic response first block has no .text (type={type(block).__name__})"
            )
        return text
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `PYTHONPATH=src pytest tests/test_smm_anthropic_client.py -v`
Expected: 6 PASS, 1 SKIPPED (the `RUN_EXTERNAL` smoke).

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml poetry.lock src/config.py src/smm/extraction/anthropic_client.py tests/test_smm_anthropic_client.py
git commit -m "feat(smm-extract): AnthropicClient with prompt caching + anthropic dep"
```

(If `poetry.lock` was not regenerated, omit it from the `git add`.)

---

## Task 7: smm extract CLI subcommand

**Files:**
- Create: `src/smm/cli_extract.py`
- Modify: `src/smm/cli.py`
- Test: `tests/test_smm_cli_extract.py`
- Create: `tests/fixtures/smm/extraction/sample_script.txt`

- [ ] **Step 1: Create the sample script fixture**

Create `tests/fixtures/smm/extraction/sample_script.txt`:

```
Red with black feels bold, but with cream, it feels elegant. Pink with white feels soft, but with navy, it feels refined. Blue with white feels fresh, but with brown, it feels expensive. Yellow with white feels bright, but with black, it feels powerful. Gray with black feels minimal, but with burgundy, it feels rich. Purple with white feels dreamy, but with black, it feels dramatic. And if you want to find your style, comment "quiz" or find it in my bio — it's faster.
```

- [ ] **Step 2: Write failing tests for the CLI**

Create `tests/test_smm_cli_extract.py`:

```python
"""Tests for `smm extract` subcommand."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(PROJECT_ROOT / "src")
ENV = {**os.environ, "PYTHONPATH": SRC_PATH}
FIXTURE_DIR = PROJECT_ROOT / "tests" / "fixtures" / "smm"
EXTRACTION_FIX = FIXTURE_DIR / "extraction"


def test_smm_extract_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "extract", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "script" in r.stdout
    assert "srt" in r.stdout.lower()


def test_extract_cmd_writes_yaml_with_segments_and_outro(tmp_path, monkeypatch):
    """Inject a fake LLM and verify the CLI emits valid segments+outro YAML."""
    from smm.cli_extract import extract_cmd
    from argparse import Namespace

    canned = (EXTRACTION_FIX / "canned_response_happy.json").read_text()

    class FakeLLM:
        def complete(self, *, system: str, user: str) -> str:
            return canned

    monkeypatch.setattr(
        "smm.cli_extract._build_default_llm_client", lambda: FakeLLM()
    )

    out_path = tmp_path / "extracted.yaml"
    args = Namespace(
        script=str(EXTRACTION_FIX / "sample_script.txt"),
        srt=str(FIXTURE_DIR / "full_sample.srt"),
        out=str(out_path),
    )
    rc = extract_cmd(args)
    assert rc == 0
    assert out_path.exists()
    data = yaml.safe_load(out_path.read_text())
    assert "segments" in data
    assert len(data["segments"]) == 6
    assert data["segments"][0]["base"] == "red"
    assert "outro" in data
    assert data["outro"]["text"] == "FIND YOUR STYLE"


def test_extract_cmd_stdout_when_no_out_arg(tmp_path, monkeypatch, capsys):
    from smm.cli_extract import extract_cmd
    from argparse import Namespace

    canned = (EXTRACTION_FIX / "canned_response_happy.json").read_text()

    class FakeLLM:
        def complete(self, *, system: str, user: str) -> str:
            return canned

    monkeypatch.setattr(
        "smm.cli_extract._build_default_llm_client", lambda: FakeLLM()
    )

    args = Namespace(
        script=str(EXTRACTION_FIX / "sample_script.txt"),
        srt=str(FIXTURE_DIR / "full_sample.srt"),
        out=None,
    )
    rc = extract_cmd(args)
    assert rc == 0
    captured = capsys.readouterr()
    data = yaml.safe_load(captured.out)
    assert "segments" in data


def test_extract_cmd_propagates_extraction_error(tmp_path, monkeypatch):
    """A malformed LLM response surfaces as a non-zero exit."""
    from smm.cli_extract import extract_cmd
    from argparse import Namespace

    class BrokenLLM:
        def complete(self, *, system: str, user: str) -> str:
            return "not json"

    monkeypatch.setattr(
        "smm.cli_extract._build_default_llm_client", lambda: BrokenLLM()
    )

    args = Namespace(
        script=str(EXTRACTION_FIX / "sample_script.txt"),
        srt=str(FIXTURE_DIR / "full_sample.srt"),
        out=str(tmp_path / "out.yaml"),
    )
    rc = extract_cmd(args)
    assert rc != 0
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `PYTHONPATH=src pytest tests/test_smm_cli_extract.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'smm.cli_extract'`.

- [ ] **Step 4: Implement cli_extract.py**

Create `src/smm/cli_extract.py`:

```python
"""`smm extract` subcommand: script + SRT → segments+outro YAML fragment.

Emits ONLY `segments:` and `outro:` (when present). The orchestrator (sub-spec 07)
combines this with Source/Heygen/Compositor config to write a full Brief.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

from smm.extraction import ExtractionError, LLMClient, extract
from smm.heygen.srt import parse_srt
from smm.pantone import load_palette


def _build_default_llm_client() -> LLMClient:
    """Lazy import — keeps the anthropic dependency optional for non-extract subcommands.

    Tests monkeypatch this seam to inject a FakeLLMClient.
    """
    from smm.extraction.anthropic_client import AnthropicClient
    return AnthropicClient()


def extract_cmd(args: argparse.Namespace) -> int:
    script_path = Path(args.script)
    if not script_path.exists():
        print(f"error: script file not found: {script_path}", file=sys.stderr)
        return 2

    srt_path = Path(args.srt)
    if not srt_path.exists():
        print(f"error: srt file not found: {srt_path}", file=sys.stderr)
        return 2

    script = script_path.read_text(encoding="utf-8")
    cues = parse_srt(srt_path)
    palette = load_palette()
    llm = _build_default_llm_client()

    try:
        result = extract(script, cues, palette, llm=llm)
    except ExtractionError as e:
        print(f"error: extraction failed: {e}", file=sys.stderr)
        return 1

    payload: dict = {"segments": [asdict(s) for s in result.segments]}
    if result.outro is not None:
        payload["outro"] = asdict(result.outro)
    out_str = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_str, encoding="utf-8")
    else:
        sys.stdout.write(out_str)
    return 0
```

- [ ] **Step 5: Wire `extract` into the CLI**

Edit `src/smm/cli.py`. After the `p_render` block (where `--legacy-rng` is defined), add:

```python
    p_extract = sub.add_parser(
        "extract",
        help="LLM-extract segments+outro from a script + SRT",
    )
    p_extract.add_argument("script", help="Path to script.txt")
    p_extract.add_argument("srt", help="Path to source.srt (SRT cues)")
    p_extract.add_argument("-o", "--out", default=None,
                           help="Output YAML path (default: stdout)")
```

After the `if args.cmd == "render":` block, add:

```python
    if args.cmd == "extract":
        from smm.cli_extract import extract_cmd
        return extract_cmd(args)
```

- [ ] **Step 6: Run tests to verify all CLI tests pass**

Run: `PYTHONPATH=src pytest tests/test_smm_cli_extract.py -v`
Expected: 4 PASS.

Run the full SMM suite to catch regressions:

`PYTHONPATH=src pytest tests/test_smm_*.py -v`
Expected: all SMM tests PASS (Task 1-6 + this task).

- [ ] **Step 7: Commit**

```bash
git add src/smm/cli.py src/smm/cli_extract.py tests/test_smm_cli_extract.py tests/fixtures/smm/extraction/sample_script.txt
git commit -m "feat(smm-extract): smm extract CLI subcommand"
```

---

## Task 8: Update specs + final smoke run

**Files:**
- Modify: `src/smm/specs/01-script-to-brief.md`
- Modify: `src/smm/specs/00-architecture.md`

- [ ] **Step 1: Update sub-spec 01 to mark implementation done**

Edit `src/smm/specs/01-script-to-brief.md`. At the top (under the title), add a status line. Find:

```markdown
**Parent:** `00-architecture.md`
```

Replace with:

```markdown
**Status:** implemented 2026-05-04 (extractor + AnthropicClient + `smm extract` CLI)
**Parent:** `00-architecture.md`
```

In the "Public API" section, the spec currently says `pantone_colors: dict[str, str]`. We deviated and accept `Palette` (the codebase's idiomatic type). Find:

```python
def extract(
    script: str,
    srt_cues: list[SrtCue],
    pantone_colors: dict[str, str],   # canonical name → hex (validation set)
) -> ExtractionResult:
```

Replace with:

```python
def extract(
    script: str,
    srt_cues: list[SrtCue],
    palette: Palette,            # SMM color palette (smm.pantone.Palette)
    *,
    llm: LLMClient,              # inject a FakeLLMClient in tests; AnthropicClient in prod
) -> ExtractionResult:
```

- [ ] **Step 2: Update architecture index to point to AnthropicClient**

Edit `src/smm/specs/00-architecture.md`. Find the "Module layout" section (it lists `extraction/extractor.py` and `extraction/prompts.py`). Add `extraction/anthropic_client.py` if missing — it should already be implied. No change needed if the listing is generic; otherwise add the new file.

Find the line:

```
│   ├── extractor.py             # LLM call: (script, srt_cues) → Brief
│   └── prompts.py               # system prompt + few-shot examples
```

Replace with:

```
│   ├── extractor.py             # LLM call: (script, srt_cues) → ExtractionResult
│   ├── prompts.py               # system prompt with embedded canonical color list
│   └── anthropic_client.py      # AnthropicClient (claude-opus-4-7, prompt caching)
```

In the CLI surface section, the line:

```
smm extract <script.txt> <srt_path> [-o brief.yaml]
    LLM extraction only; no HeyGen/render side effects.
```

Replace with:

```
smm extract <script.txt> <srt_path> [-o output.yaml]
    LLM extraction only; emits a `segments:` + `outro:` YAML fragment
    (NOT a full brief.yaml; the orchestrator stitches it with Source/Compositor).
    No HeyGen/render side effects.
```

- [ ] **Step 3: Run the full SMM test suite as a final smoke**

Run: `PYTHONPATH=src pytest tests/test_smm_*.py -v --tb=short`
Expected: all PASS.

If any test from a prior cleanup (e.g. `test_smm_compose_state.py`) flakes due to environment, document it but do not block the commit — it is unrelated.

- [ ] **Step 4: Commit**

```bash
git add src/smm/specs/00-architecture.md src/smm/specs/01-script-to-brief.md
git commit -m "docs(smm-extract): mark sub-spec 01 implemented; update API + CLI surface"
```

---

## Self-Review (engineer notes)

**Spec coverage check (against `src/smm/specs/01-script-to-brief.md`):**

- Public API `extract(script, srt_cues, palette, *, llm) → ExtractionResult` — Task 1 + 3
- `ExtractionResult` with `segments` + optional `outro` — Task 1
- `ExtractionError`, `NoColorContentError` — Task 1
- `LLMClient` Protocol — Task 1
- Anthropic SDK + Claude 4.7 + prompt caching — Task 6
- System prompt with canonical color list, schema, hard rules — Task 2
- User prompt format `{script}\n\n---\n\n{numbered_srt_cues}` — Task 2
- Output JSON shape — driven by Task 2 prompt + Task 3 parsing
- `outro` defaults (`FIND YOUR STYLE` / `COMMENT "QUIZ" → BIO`) — Task 4 (`_build_outro`) + Task 5 (length checks)
- Validation pipeline (parse → schema → palette → cue ranges → no-color) — Task 3 + 4 + 5
- One JSON-retry behavior — Task 3
- Failure-modes table — covered by tests in Tasks 3, 4, 5
- v1 single-cue contract — Task 4
- Tests: `test_extract_happy_path`, `test_extract_invalid_json_retries_once`, `test_extract_invalid_json_fails_after_retry`, `test_extract_unknown_color_raises`, `test_extract_overlapping_cue_ranges_raises`, `test_extract_gap_in_cue_ranges_raises`, `test_extract_no_color_mentions_raises`, `test_prompt_includes_canonical_color_list`, `test_prompt_caching_enabled` — all present in Tasks 1-6.
- "What the extractor is NOT responsible for" — split-halves-across-cue-range is downstream (compositor); the extractor only emits the two `(contrast, adj)` pairs, which Tasks 3/4 enforce.

**Type consistency check:**
- `LLMClient.complete(*, system: str, user: str) → str` — used identically in extractor, anthropic_client, and tests.
- `extract(script, srt_cues, palette, *, llm)` signature — consistent across Tasks 1, 3, and CLI.
- `ExtractionResult.segments: list[Segment]`, `ExtractionResult.outro: Outro | None` — consistent.
- `_build_default_llm_client` in `cli_extract.py` is the test seam — consistent in CLI tests.

**Deviations from the spec (intentional):**
- Public API takes `palette: Palette` (idiomatic) instead of `pantone_colors: dict[str, str]` (spec). Updated spec doc in Task 8.
- `LLMClient.complete` returns raw text (not parsed JSON); the extractor owns parsing + retry. This makes the retry semantics (one stricter retry on parse failure) visible in `extract()`, not buried in clients.
- Coverage rule is stricter than `validate_brief`: gaps are errors, not warnings. The LLM has the full SRT and should always emit complete coverage; gaps indicate model failure, not user choice.
- `smm extract` emits a YAML fragment (`segments:` + `outro:`), not a complete `brief.yaml`. A complete brief requires Source/HeygenConfig — provided by `smm render-source` (sub-spec 02) or the orchestrator (sub-spec 07).

---

Plan complete and saved to `docs/superpowers/plans/2026-05-04-smm-script-to-brief-extractor.md`. Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints

Which approach?
