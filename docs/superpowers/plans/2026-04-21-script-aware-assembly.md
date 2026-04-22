# Script-Aware Assembly Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an optional pre-TTS rewrite loop that detects script segments the library can't serve well and rewrites them toward concepts the library can show — composable with FAST or ALIGNED, off by default.

**Architecture:** New coordinator module (`src/pipeline/script_aware_rewrite.py`) sits between `BriefProcessor.process()` and TTS. Phase A uses embedding-similarity threshold on retrieval scores; Phase B layers a Gemini Flash judge on borderline segments. Behavior is gated by both a `CreativeBrief.script_aware_rewrite` boolean (per-brief, UI-facing) AND a `settings.enable_script_aware_rewrite` default (ops / env).

**Tech Stack:** Python 3.11, pytest, Pydantic settings, Streamlit UI, Gemini (via existing `GeminiProvider`), postgres/pgvector (unchanged).

**Spec:** `docs/superpowers/specs/2026-04-21-script-aware-assembly-design.md`

---

## Working directory

All commands assume `cwd = /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly`. Branch: `feature/script-aware-assembly`. Base: `main` at `d2c48d8`.

**Every subagent dispatched for a task MUST include this cwd in its prompt and MUST confirm `pwd` before any git operation.** Worktrees do not auto-cd subagents; they inherit whatever cwd the shell gave them.

## File structure

- **Modify** `src/config.py` — add 6 settings (Task 1)
- **Create** `src/pipeline/script_aware_rewrite.py` — dataclasses, `evaluate_coverage`, `ScriptAwareRewriter`, `run_script_aware_loop` (Tasks 2, 3, 5, 6)
- **Create** `prompts/script_aware_rewrite.md` — LLM prompt (Task 4)
- **Modify** `src/pipeline/brief_processor.py` — add `script_aware_rewrite: bool = False` to `CreativeBrief` (Task 7)
- **Modify** `src/ui/pipeline_runner.py` — call coordinator between `process_brief` and `generate_voiceover`; propagate `needs_review` after final selection (Task 8)
- **Modify** `src/ui/views/generate.py` — add checkbox in Step 1, persist in `_save_step1_form`, thread into `_build_brief` (Task 9)
- **Create** `docs/adr/014-script-aware-assembly.md` (Task 12)
- **Modify** `docs/ARCHITECTURE.md` — add bullet under brief_processor section (Task 12)

**Tests (all new):**
- `tests/test_script_aware_rewrite.py` — unit (Tasks 2–6)
- `tests/pipeline/test_runner_script_aware.py` — integration (Tasks 10, 11)
- `tests/ui/test_generate_script_aware.py` — UI (Task 9)

**Phase B adds:**
- **Create** `prompts/script_aware_judge.md` (Task 14)
- **Modify** `src/pipeline/script_aware_rewrite.py` — add `CoverageJudge` callable + judge-band branch in `evaluate_coverage` (Tasks 14, 15)

---

## Phase A — Embedding threshold (v1, ships enabled via flag)

### Task 1: Config settings

**Files:**
- Modify: `src/config.py` (inside `class Settings`, after `rewrite_soft_threshold` around line 62)
- Test: `tests/test_config_script_aware.py` (new)

- [ ] **Step 1: Write the failing test**

Create `tests/test_config_script_aware.py`:

```python
from src.config import Settings


def test_script_aware_settings_default_off():
    s = Settings()
    assert s.enable_script_aware_rewrite is False
    assert s.script_aware_content_threshold == 0.55
    assert s.script_aware_max_rewrites == 5
    assert s.script_aware_judge_model == "gemini-2.5-flash"
    assert s.script_aware_judge_band == 0.10
    assert s.enable_script_aware_judge is False


def test_script_aware_threshold_accepts_override():
    s = Settings(script_aware_content_threshold=0.7)
    assert s.script_aware_content_threshold == 0.7
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config_script_aware.py -v`
Expected: FAIL with `AttributeError: 'Settings' object has no attribute 'enable_script_aware_rewrite'`

- [ ] **Step 3: Implement minimal settings**

In `src/config.py`, add after the `rewrite_soft_threshold` line (around line 62):

```python
    # Script-aware assembly (see docs/adr/014-script-aware-assembly.md)
    enable_script_aware_rewrite: bool = False          # master toggle (default off)
    script_aware_content_threshold: float = 0.55       # floor on max(per_asset_content_scores) per segment
    script_aware_max_rewrites: int = 5                 # global budget per brief
    script_aware_judge_model: str = "gemini-2.5-flash" # Phase B only
    script_aware_judge_band: float = 0.10              # Phase B borderline band: threshold ± band
    enable_script_aware_judge: bool = False            # Phase B toggle (default off)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config_script_aware.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add src/config.py tests/test_config_script_aware.py
git commit -m "feat(config): script-aware rewrite settings (Phase A + B toggles)

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 2: Dataclasses `RewriteDecision` + `ScriptAwareRewriteResult`

**Files:**
- Create: `src/pipeline/script_aware_rewrite.py`
- Test: `tests/test_script_aware_rewrite.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_script_aware_rewrite.py`:

```python
import pytest
from src.pipeline.script_aware_rewrite import RewriteDecision, ScriptAwareRewriteResult


def test_rewrite_decision_defaults():
    d = RewriteDecision(
        segment_id="seg-1",
        original_text="original",
        rewritten_text=None,
        original_max_score=0.40,
        final_max_score=0.40,
        top_k_captions=["a"],
    )
    assert d.judge_verdict is None
    assert d.needs_review is False


def test_rewrite_decision_with_rewrite():
    d = RewriteDecision(
        segment_id="seg-2",
        original_text="orig",
        rewritten_text="new",
        original_max_score=0.40,
        final_max_score=0.70,
        top_k_captions=["caption"],
        judge_verdict="weak",
        needs_review=False,
    )
    assert d.judge_verdict == "weak"


def test_script_aware_result_aggregates():
    r = ScriptAwareRewriteResult(
        decisions=[],
        total_rewrites=0,
        total_cost_usd=0.0,
        flagged_segment_ids=set(),
    )
    assert r.total_rewrites == 0
    assert r.flagged_segment_ids == set()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_script_aware_rewrite.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.pipeline.script_aware_rewrite'`

- [ ] **Step 3: Implement minimal dataclasses**

Create `src/pipeline/script_aware_rewrite.py`:

```python
"""Pre-TTS script-aware assembly (Option D).

Coordinator that detects script segments whose best library match scores
below a threshold, rewrites those segments via LLM seeded with the top-K
captions of the near-miss candidates, and re-runs retrieval on the
rewritten text.

See docs/superpowers/specs/2026-04-21-script-aware-assembly-design.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RewriteDecision:
    """Telemetry for one segment that went through the coverage check."""
    segment_id: str
    original_text: str
    rewritten_text: str | None        # None = no rewrite (met threshold)
    original_max_score: float
    final_max_score: float
    top_k_captions: list[str]          # what the rewriter saw
    judge_verdict: str | None = None   # Phase B: "strong" | "weak" | None
    needs_review: bool = False         # post-rewrite still below threshold


@dataclass
class ScriptAwareRewriteResult:
    """Aggregate telemetry for the pre-TTS rewrite loop."""
    decisions: list[RewriteDecision]
    total_rewrites: int
    total_cost_usd: float
    flagged_segment_ids: set[str] = field(default_factory=set)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_script_aware_rewrite.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add src/pipeline/script_aware_rewrite.py tests/test_script_aware_rewrite.py
git commit -m "feat(script-aware): RewriteDecision + ScriptAwareRewriteResult dataclasses

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 3: `evaluate_coverage` — Phase A

**Files:**
- Modify: `src/pipeline/script_aware_rewrite.py`
- Modify: `tests/test_script_aware_rewrite.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_script_aware_rewrite.py`:

```python
from dataclasses import dataclass

from src.pipeline.script_aware_rewrite import evaluate_coverage


@dataclass
class _FakeSegment:
    segment_id: str


@dataclass
class _FakeSA:
    """Minimal stand-in for SegmentAssets used only in evaluate_coverage tests."""
    segment: _FakeSegment
    per_asset_content_scores: list[float]


def test_evaluate_coverage_flags_below_threshold():
    sa_weak = _FakeSA(_FakeSegment("weak-id"), [0.40, 0.35, 0.30])
    sa_strong = _FakeSA(_FakeSegment("strong-id"), [0.80, 0.70])
    result = evaluate_coverage([sa_weak, sa_strong], threshold=0.55)
    assert [w.segment.segment_id for w in result] == ["weak-id"]


def test_evaluate_coverage_strong_segments_pass():
    sa = _FakeSA(_FakeSegment("strong-id"), [0.90, 0.80])
    assert evaluate_coverage([sa], threshold=0.55) == []


def test_evaluate_coverage_empty_scores_treated_as_zero():
    sa = _FakeSA(_FakeSegment("empty-id"), [])
    result = evaluate_coverage([sa], threshold=0.55)
    assert len(result) == 1
    assert result[0].segment.segment_id == "empty-id"


def test_evaluate_coverage_sorts_weakest_first():
    sa_a = _FakeSA(_FakeSegment("a"), [0.40])
    sa_b = _FakeSA(_FakeSegment("b"), [0.30])
    sa_c = _FakeSA(_FakeSegment("c"), [0.50])
    result = evaluate_coverage([sa_a, sa_b, sa_c], threshold=0.55)
    assert [w.segment.segment_id for w in result] == ["b", "a", "c"]


def test_evaluate_coverage_at_threshold_passes():
    sa = _FakeSA(_FakeSegment("edge"), [0.55])
    assert evaluate_coverage([sa], threshold=0.55) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_script_aware_rewrite.py -v -k evaluate_coverage`
Expected: FAIL with `ImportError: cannot import name 'evaluate_coverage'`

- [ ] **Step 3: Implement `evaluate_coverage`**

Append to `src/pipeline/script_aware_rewrite.py`:

```python
def _segment_max_score(sa) -> float:
    """Best content-score among picked clips; 0.0 if none."""
    scores = getattr(sa, "per_asset_content_scores", None) or []
    return max(scores) if scores else 0.0


def evaluate_coverage(segment_assets, threshold: float):
    """Return the subset of segment_assets whose best clip scores below threshold.

    Output is sorted worst-first so downstream rewriters address the
    biggest coverage gaps first. Pure function — no side effects.
    Phase B will add an optional ``judge`` parameter; Phase A ignores it.
    """
    weak = [sa for sa in segment_assets if _segment_max_score(sa) < threshold]
    weak.sort(key=_segment_max_score)
    return weak
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_script_aware_rewrite.py -v`
Expected: PASS (8 tests total)

- [ ] **Step 5: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add src/pipeline/script_aware_rewrite.py tests/test_script_aware_rewrite.py
git commit -m "feat(script-aware): evaluate_coverage Phase A threshold filter

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 4: Prompt file `script_aware_rewrite.md`

**Files:**
- Create: `prompts/script_aware_rewrite.md`
- Modify: `tests/test_script_aware_rewrite.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_script_aware_rewrite.py`:

```python
from pathlib import Path


def test_script_aware_prompt_file_exists():
    assert Path("prompts/script_aware_rewrite.md").is_file()


def test_script_aware_prompt_has_required_placeholders():
    content = Path("prompts/script_aware_rewrite.md").read_text()
    for placeholder in (
        "{original_segment}",
        "{segment_type}",
        "{top_k_captions}",
        "{style_guidance}",
        "{character_hint}",
    ):
        assert placeholder in content, f"missing placeholder {placeholder}"


def test_script_aware_prompt_demands_query_drift():
    content = Path("prompts/script_aware_rewrite.md").read_text().lower()
    assert "visual_search_queries" in content
    assert "must differ" in content or "cannot be identical" in content or "new queries" in content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_script_aware_rewrite.py -v -k prompt`
Expected: FAIL — file doesn't exist

- [ ] **Step 3: Create the prompt file**

Create `prompts/script_aware_rewrite.md`:

```markdown
# Script-aware segment rewriter

You are revising ONE segment of an ad script so it aligns with what the asset
library can actually show. You are NOT free to change the ad's overall goal,
tone, or other segments — only this one segment.

## Inputs

- **Segment type:** {segment_type}   (hook | body | cta)
- **Original segment text:** {original_segment}
- **Style guidance:** {style_guidance}
- **Character hint:** {character_hint}
- **Best clips the library offered for the original wording (top 5):**
{top_k_captions}

## What to do

1. Read the 5 captions. They describe what the library has that came CLOSEST
   to the original segment. None of them scored high enough, so the narration
   needs to pivot toward concepts the library can actually serve.
2. Rewrite the segment to keep the same segment-type intent:
   - **hook**: grab attention in one line
   - **body**: explain value or feature
   - **cta**: call the viewer to act
3. If a character hint is given, preserve the character's presence — don't
   rewrite them out.
4. Produce 2–4 fresh `visual_search_queries` describing what the NEW
   narration will show. These queries must be different from the original
   queries (the original queries already failed).
5. Keep the rewritten segment roughly the same spoken length as the original
   (within ±25%).

## Output format (JSON, no markdown fences, no commentary)

```json
{"segment_text": "...", "visual_search_queries": ["...", "..."]}
```

Hard rules:
- Output ONLY the JSON. No prose, no explanations, no code fences.
- `visual_search_queries` must be a list of 2–4 short phrases.
- `visual_search_queries` must differ from the originals — new queries
  only; identical lists are treated as a no-op by the pipeline.
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_script_aware_rewrite.py -v -k prompt`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add prompts/script_aware_rewrite.md tests/test_script_aware_rewrite.py
git commit -m "feat(script-aware): rewriter prompt with drift + character guards

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 5: `ScriptAwareRewriter` class

**Files:**
- Modify: `src/pipeline/script_aware_rewrite.py`
- Modify: `tests/test_script_aware_rewrite.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_script_aware_rewrite.py`:

```python
from unittest.mock import MagicMock

from src.pipeline.script_aware_rewrite import ScriptAwareRewriter


def _make_llm(response_text: str, cost: float = 0.001):
    llm = MagicMock()
    resp = MagicMock()
    resp.text = response_text
    resp.cost_usd = cost
    llm.complete.return_value = resp
    return llm


def test_rewriter_returns_parsed_json():
    llm = _make_llm(
        '{"segment_text": "new text", "visual_search_queries": ["a", "b"]}'
    )
    rw = ScriptAwareRewriter(llm_provider=llm, prompt_path="prompts/script_aware_rewrite.md")
    out = rw.rewrite(
        original_segment="orig",
        segment_type="body",
        top_k_captions=["cap1", "cap2"],
        style_guidance="hype",
        character_hint="",
    )
    assert out.new_text == "new text"
    assert out.new_queries == ["a", "b"]
    assert out.cost_usd > 0


def test_rewriter_rejects_non_json():
    llm = _make_llm("not json at all")
    rw = ScriptAwareRewriter(llm_provider=llm, prompt_path="prompts/script_aware_rewrite.md")
    out = rw.rewrite(
        original_segment="orig", segment_type="body",
        top_k_captions=[], style_guidance="", character_hint="",
    )
    assert out is None


def test_rewriter_rejects_missing_keys():
    llm = _make_llm('{"segment_text": "only text"}')
    rw = ScriptAwareRewriter(llm_provider=llm, prompt_path="prompts/script_aware_rewrite.md")
    out = rw.rewrite(
        original_segment="orig", segment_type="body",
        top_k_captions=[], style_guidance="", character_hint="",
    )
    assert out is None


def test_rewriter_strips_markdown_fences():
    llm = _make_llm(
        '```json\n{"segment_text": "t", "visual_search_queries": ["q"]}\n```'
    )
    rw = ScriptAwareRewriter(llm_provider=llm, prompt_path="prompts/script_aware_rewrite.md")
    out = rw.rewrite(
        original_segment="orig", segment_type="body",
        top_k_captions=[], style_guidance="", character_hint="",
    )
    assert out is not None
    assert out.new_text == "t"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_script_aware_rewrite.py -v -k rewriter`
Expected: FAIL with `ImportError: cannot import name 'ScriptAwareRewriter'`

- [ ] **Step 3: Implement `ScriptAwareRewriter`**

Append to `src/pipeline/script_aware_rewrite.py`:

```python
import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class RewriterOutput:
    new_text: str
    new_queries: list[str]
    cost_usd: float


_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.MULTILINE)


class ScriptAwareRewriter:
    """Wraps an LLM provider with the script-aware rewrite prompt.

    The provider must expose ``.complete(prompt: str) -> Response`` where
    Response has ``.text: str`` and ``.cost_usd: float``. GeminiProvider
    already matches this shape (see src/pipeline/llm_provider.py).
    """

    def __init__(self, llm_provider, prompt_path: str):
        self._llm = llm_provider
        self._prompt_template = Path(prompt_path).read_text()

    def rewrite(
        self,
        *,
        original_segment: str,
        segment_type: str,
        top_k_captions: list[str],
        style_guidance: str,
        character_hint: str,
    ) -> RewriterOutput | None:
        """Call the LLM; return None on parse/shape failure."""
        prompt = self._prompt_template.format(
            original_segment=original_segment,
            segment_type=segment_type,
            top_k_captions="\n".join(f"- {c}" for c in top_k_captions) or "- (none)",
            style_guidance=style_guidance or "(no guidance)",
            character_hint=character_hint or "(no character)",
        )
        try:
            resp = self._llm.complete(prompt)
        except Exception:
            logger.warning("script-aware rewriter LLM call failed", exc_info=True)
            return None

        raw = (resp.text or "").strip()
        raw = _FENCE_RE.sub("", raw).strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("script-aware rewriter returned non-JSON: %r", raw[:200])
            return None
        if not isinstance(parsed, dict):
            return None
        new_text = parsed.get("segment_text")
        new_queries = parsed.get("visual_search_queries")
        if not isinstance(new_text, str) or not isinstance(new_queries, list):
            return None
        if not new_text.strip() or not new_queries:
            return None
        return RewriterOutput(
            new_text=new_text.strip(),
            new_queries=[str(q) for q in new_queries],
            cost_usd=float(getattr(resp, "cost_usd", 0.0) or 0.0),
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_script_aware_rewrite.py -v`
Expected: PASS (all tests to date, ~12)

- [ ] **Step 5: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add src/pipeline/script_aware_rewrite.py tests/test_script_aware_rewrite.py
git commit -m "feat(script-aware): ScriptAwareRewriter with JSON parse + fence strip

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 6: `run_script_aware_loop` coordinator

**Files:**
- Modify: `src/pipeline/script_aware_rewrite.py`
- Modify: `tests/test_script_aware_rewrite.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_script_aware_rewrite.py`:

```python
from unittest.mock import MagicMock

from src.pipeline.script_aware_rewrite import run_script_aware_loop


def _make_sa(segment_id: str, text: str, scores: list[float], captions: list[str]):
    """Fake SegmentAssets for the coordinator tests."""
    sa = MagicMock()
    sa.segment = MagicMock()
    sa.segment.segment_id = segment_id
    sa.segment.segment_text = text
    sa.segment.segment_type = MagicMock(value="body")
    sa.segment.visual_search_queries = ["orig-q-1", "orig-q-2"]
    sa.per_asset_content_scores = list(scores)
    # assets carry captions for the rewriter to see
    sa.assets = [MagicMock(caption_text=c) for c in captions]
    return sa


def _make_rewriter(responses):
    """Stub whose .rewrite returns items from ``responses`` in order."""
    rw = MagicMock()
    rw.rewrite.side_effect = responses
    return rw


def _make_selector(reselect_fn):
    """Stub selector whose _select_for_segment delegates to reselect_fn(segment)."""
    sel = MagicMock()
    sel._select_for_segment.side_effect = lambda segment, **kw: reselect_fn(segment)
    return sel


def test_loop_disabled_is_noop():
    sa = _make_sa("s1", "orig", [0.30], ["cap"])
    selection = MagicMock(segment_assets=[sa])
    result = run_script_aware_loop(
        processed=MagicMock(segments=[sa.segment]),
        pre_tts_selection=selection,
        rewriter=MagicMock(),
        selector=MagicMock(),
        threshold=0.55,
        max_rewrites=5,
        rewrite_enabled=False,
        rescore_kwargs={},
    )
    assert result.total_rewrites == 0
    assert result.decisions == []


def test_loop_happy_path_rewrites_weak_segment():
    from src.pipeline.script_aware_rewrite import RewriterOutput
    sa = _make_sa("s1", "orig text", [0.30], ["beach scene", "desk shot"])
    processed = MagicMock(segments=[sa.segment])
    selection = MagicMock(segment_assets=[sa])

    rw = _make_rewriter([
        RewriterOutput(new_text="new text", new_queries=["new-q-1"], cost_usd=0.001)
    ])

    def _reselect(segment):
        new_sa = _make_sa(segment.segment_id, segment.segment_text, [0.72], [])
        return new_sa
    selector = _make_selector(_reselect)

    result = run_script_aware_loop(
        processed=processed,
        pre_tts_selection=selection,
        rewriter=rw,
        selector=selector,
        threshold=0.55,
        max_rewrites=5,
        rewrite_enabled=True,
        rescore_kwargs={},
    )
    assert result.total_rewrites == 1
    assert sa.segment.segment_text == "new text"
    assert sa.segment.visual_search_queries == ["new-q-1"]
    assert result.flagged_segment_ids == set()
    assert result.decisions[0].original_max_score == 0.30
    assert result.decisions[0].final_max_score == 0.72


def test_loop_flags_segment_when_rewrite_did_not_help():
    from src.pipeline.script_aware_rewrite import RewriterOutput
    sa = _make_sa("s1", "orig", [0.30], ["cap"])
    processed = MagicMock(segments=[sa.segment])
    selection = MagicMock(segment_assets=[sa])
    rw = _make_rewriter([
        RewriterOutput(new_text="new", new_queries=["new-q"], cost_usd=0.001)
    ])
    def _reselect(segment):
        return _make_sa(segment.segment_id, segment.segment_text, [0.35], [])
    selector = _make_selector(_reselect)

    result = run_script_aware_loop(
        processed=processed, pre_tts_selection=selection,
        rewriter=rw, selector=selector,
        threshold=0.55, max_rewrites=5,
        rewrite_enabled=True, rescore_kwargs={},
    )
    assert result.flagged_segment_ids == {"s1"}
    assert result.decisions[0].needs_review is True


def test_loop_skips_rewriter_drift():
    """If rewriter returns identical queries, treat as no-op."""
    from src.pipeline.script_aware_rewrite import RewriterOutput
    sa = _make_sa("s1", "orig", [0.30], ["cap"])
    # Identical to sa.segment.visual_search_queries
    rw = _make_rewriter([
        RewriterOutput(new_text="n", new_queries=["orig-q-1", "orig-q-2"], cost_usd=0.001)
    ])
    selector = _make_selector(lambda s: _make_sa(s.segment_id, s.segment_text, [0.30], []))

    result = run_script_aware_loop(
        processed=MagicMock(segments=[sa.segment]),
        pre_tts_selection=MagicMock(segment_assets=[sa]),
        rewriter=rw, selector=selector,
        threshold=0.55, max_rewrites=5,
        rewrite_enabled=True, rescore_kwargs={},
    )
    assert result.total_rewrites == 0
    # No re-retrieval happened
    selector._select_for_segment.assert_not_called()
    assert result.decisions[0].rewritten_text is None


def test_loop_respects_budget():
    """6 weak segments, budget 5: exactly 5 rewrites, 1 untouched."""
    from src.pipeline.script_aware_rewrite import RewriterOutput
    sas = [_make_sa(f"s{i}", f"o{i}", [0.30], ["c"]) for i in range(6)]
    rw = _make_rewriter([
        RewriterOutput(new_text=f"new-{i}", new_queries=[f"q-{i}"], cost_usd=0.001)
        for i in range(5)
    ])
    selector = _make_selector(
        lambda s: _make_sa(s.segment_id, s.segment_text, [0.70], [])
    )

    result = run_script_aware_loop(
        processed=MagicMock(segments=[sa.segment for sa in sas]),
        pre_tts_selection=MagicMock(segment_assets=sas),
        rewriter=rw, selector=selector,
        threshold=0.55, max_rewrites=5,
        rewrite_enabled=True, rescore_kwargs={},
    )
    assert result.total_rewrites == 5
    # The 6th weak segment was above budget: not rewritten but flagged
    untouched = [d for d in result.decisions if d.rewritten_text is None]
    assert len(untouched) == 1
    assert untouched[0].needs_review is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_script_aware_rewrite.py -v -k loop`
Expected: FAIL with `ImportError: cannot import name 'run_script_aware_loop'`

- [ ] **Step 3: Implement `run_script_aware_loop`**

Append to `src/pipeline/script_aware_rewrite.py`:

```python
def _top_k_captions(sa, k: int = 5) -> list[str]:
    captions: list[str] = []
    for asset in (getattr(sa, "assets", None) or [])[:k]:
        cap = getattr(asset, "caption_text", None)
        if cap:
            captions.append(str(cap))
    return captions


def _segment_type_str(segment) -> str:
    st = getattr(segment, "segment_type", None)
    return st.value if hasattr(st, "value") else str(st)


def run_script_aware_loop(
    *,
    processed,
    pre_tts_selection,
    rewriter: "ScriptAwareRewriter | None",
    selector,
    threshold: float,
    max_rewrites: int,
    rewrite_enabled: bool,
    rescore_kwargs: dict,
) -> ScriptAwareRewriteResult:
    """Pre-TTS coverage check + bounded rewrite loop.

    Mutates ``processed.segments[i].segment_text`` and ``.visual_search_queries``
    in place for segments that are rewritten. The ``pre_tts_selection`` is used
    ONLY for coverage decisions and is then discarded — callers must re-run
    ``AssetSelector.select()`` post-TTS for final clip picks. ``flagged_segment_ids``
    on the result is the caller's signal to set ``SegmentAssets.needs_review=True``
    on the post-TTS selection.

    ``selector`` must expose ``_select_for_segment(segment, **rescore_kwargs)``.
    """
    if not rewrite_enabled or rewriter is None:
        return ScriptAwareRewriteResult(decisions=[], total_rewrites=0, total_cost_usd=0.0)

    weak = evaluate_coverage(pre_tts_selection.segment_assets, threshold)
    decisions: list[RewriteDecision] = []
    total_rewrites = 0
    total_cost = 0.0
    flagged: set[str] = set()

    segments_by_id = {s.segment_id: s for s in processed.segments}

    for rank, sa in enumerate(weak):
        segment = sa.segment
        seg_id = segment.segment_id
        original_text = segment.segment_text
        original_queries = list(getattr(segment, "visual_search_queries", []) or [])
        original_max = _segment_max_score(sa)
        captions = _top_k_captions(sa)

        if rank >= max_rewrites:
            # Budget exhausted — record as flagged, no rewrite attempted.
            decisions.append(RewriteDecision(
                segment_id=seg_id,
                original_text=original_text,
                rewritten_text=None,
                original_max_score=original_max,
                final_max_score=original_max,
                top_k_captions=captions,
                needs_review=True,
            ))
            flagged.add(seg_id)
            continue

        character_hint = getattr(segment, "character_hint", "") or ""
        style_guidance = rescore_kwargs.get("style_guidance", "") or ""
        out = rewriter.rewrite(
            original_segment=original_text,
            segment_type=_segment_type_str(segment),
            top_k_captions=captions,
            style_guidance=style_guidance,
            character_hint=character_hint,
        )
        if out is None:
            decisions.append(RewriteDecision(
                segment_id=seg_id,
                original_text=original_text,
                rewritten_text=None,
                original_max_score=original_max,
                final_max_score=original_max,
                top_k_captions=captions,
                needs_review=True,
            ))
            flagged.add(seg_id)
            continue

        total_cost += out.cost_usd

        # Drift guard — if the new queries match the old, skip re-retrieval.
        if out.new_queries == original_queries:
            decisions.append(RewriteDecision(
                segment_id=seg_id,
                original_text=original_text,
                rewritten_text=None,
                original_max_score=original_max,
                final_max_score=original_max,
                top_k_captions=captions,
            ))
            continue

        # Apply rewrite and re-retrieve this segment only.
        segments_by_id[seg_id].segment_text = out.new_text
        segments_by_id[seg_id].visual_search_queries = out.new_queries

        new_sa = selector._select_for_segment(segments_by_id[seg_id], **rescore_kwargs)
        final_max = _segment_max_score(new_sa)
        total_rewrites += 1

        needs_review = final_max < threshold
        if needs_review:
            flagged.add(seg_id)

        decisions.append(RewriteDecision(
            segment_id=seg_id,
            original_text=original_text,
            rewritten_text=out.new_text,
            original_max_score=original_max,
            final_max_score=final_max,
            top_k_captions=captions,
            needs_review=needs_review,
        ))

    return ScriptAwareRewriteResult(
        decisions=decisions,
        total_rewrites=total_rewrites,
        total_cost_usd=total_cost,
        flagged_segment_ids=flagged,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_script_aware_rewrite.py -v`
Expected: PASS (all ~17 tests)

- [ ] **Step 5: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add src/pipeline/script_aware_rewrite.py tests/test_script_aware_rewrite.py
git commit -m "feat(script-aware): run_script_aware_loop coordinator (Phase A)

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 7: `CreativeBrief.script_aware_rewrite` field

**Files:**
- Modify: `src/pipeline/brief_processor.py` (around line 100 where `verbatim: bool = False` was added)
- Modify: `tests/test_brief_processor_script_aware.py` (new)

- [ ] **Step 1: Write the failing test**

Create `tests/test_brief_processor_script_aware.py`:

```python
from src.pipeline.brief_processor import CreativeBrief


def test_creative_brief_script_aware_defaults_false():
    brief = CreativeBrief(
        hook_text="h", body_text="b", cta_text="c",
        duration_target=15.0,
    )
    assert brief.script_aware_rewrite is False


def test_creative_brief_script_aware_opt_in():
    brief = CreativeBrief(
        hook_text="h", body_text="b", cta_text="c",
        duration_target=15.0,
        script_aware_rewrite=True,
    )
    assert brief.script_aware_rewrite is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_brief_processor_script_aware.py -v`
Expected: FAIL with `TypeError: __init__() got an unexpected keyword argument 'script_aware_rewrite'`

- [ ] **Step 3: Add the field**

In `src/pipeline/brief_processor.py`, find the `CreativeBrief` dataclass and add after the `verbatim` field (the field added in the verbatim feature — grep for `verbatim: bool = False`):

```python
    verbatim: bool = False
    script_aware_rewrite: bool = False  # pre-TTS rewrite of segments with weak library coverage
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_brief_processor_script_aware.py -v`
Expected: PASS (2 tests)

Also verify no regressions:
Run: `pytest tests/test_brief_processor.py tests/test_brief_processor_verbatim.py -v`
Expected: PASS (all existing tests still green)

- [ ] **Step 5: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add src/pipeline/brief_processor.py tests/test_brief_processor_script_aware.py
git commit -m "feat(brief): CreativeBrief.script_aware_rewrite field

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 8: `PipelineRunner` integration

**Files:**
- Modify: `src/ui/pipeline_runner.py` (add `run_script_aware_rewrite` method; wire in `run_aligned_selection` and also in the generate flow between `process_brief` and `generate_voiceover`)
- Modify: `tests/pipeline/test_runner_script_aware.py` (new)

**Important context:** The current Streamlit flow in `src/ui/views/generate.py` calls `PipelineRunner` methods in this order:
```
runner.process_brief(brief)
runner.generate_voiceover(...)
runner.run_aligned_selection(processed, voiceover, brief)
```
We insert the script-aware loop BEFORE `generate_voiceover`. The new method returns `(processed, ScriptAwareRewriteResult)` — callers pass the (possibly mutated) processed onward. `run_aligned_selection` gets a new `flagged_segment_ids` parameter so it can set `needs_review` on the final selection.

- [ ] **Step 1: Write the failing test**

Create `tests/pipeline/test_runner_script_aware.py`:

```python
from unittest.mock import MagicMock, patch

import pytest

from src.config import PipelineTier
from src.pipeline.brief_processor import CreativeBrief, ProcessedBrief, ScriptSegment, SegmentType, StyleConfig, PlatformSpecs
from src.pipeline.script_aware_rewrite import ScriptAwareRewriteResult, RewriteDecision


@pytest.fixture
def minimal_brief():
    return CreativeBrief(
        hook_text="hook", body_text="body", cta_text="cta",
        duration_target=15.0,
    )


@pytest.fixture
def minimal_processed():
    seg = ScriptSegment(
        segment_text="body line", segment_type=SegmentType.BODY,
        target_duration=5.0, visual_search_queries=["q1"],
        visual_style_hint="",
    )
    return ProcessedBrief(
        full_script="body line", segments=[seg],
        platform_specs=PlatformSpecs.for_platform("meta"),
        style_config=StyleConfig(consistency=0.5, anchor_mode="auto", reference_path=None),
    )


def test_runner_script_aware_disabled_when_flag_off(minimal_brief, minimal_processed):
    from src.ui.pipeline_runner import PipelineRunner
    minimal_brief.script_aware_rewrite = False

    with patch("src.ui.pipeline_runner.AssetDatabase"), \
         patch("src.ui.pipeline_runner.EmbeddingService"), \
         patch("src.ui.pipeline_runner.AssetIngestor"), \
         patch("src.ui.pipeline_runner.Stage1Pipeline"):
        runner = PipelineRunner(tier=PipelineTier.FAST)
    runner.asset_selector = MagicMock()

    result = runner.run_script_aware_rewrite(minimal_processed, minimal_brief)
    assert result.total_rewrites == 0
    runner.asset_selector.select.assert_not_called()


def test_runner_script_aware_runs_when_flag_on(minimal_brief, minimal_processed):
    from src.ui.pipeline_runner import PipelineRunner
    from src.pipeline.asset_selector import SegmentAssets, SelectionResult
    minimal_brief.script_aware_rewrite = True

    with patch("src.ui.pipeline_runner.AssetDatabase"), \
         patch("src.ui.pipeline_runner.EmbeddingService"), \
         patch("src.ui.pipeline_runner.AssetIngestor"), \
         patch("src.ui.pipeline_runner.Stage1Pipeline"):
        runner = PipelineRunner(tier=PipelineTier.FAST)

    # Pre-TTS selection with one weak segment
    weak_sa = MagicMock()
    weak_sa.segment = minimal_processed.segments[0]
    weak_sa.per_asset_content_scores = [0.30]
    weak_sa.assets = [MagicMock(caption_text="close-but-no")]

    sel_result = MagicMock(segment_assets=[weak_sa])
    runner.asset_selector = MagicMock()
    runner.asset_selector.select.return_value = sel_result

    # Stub the rewriter construction
    with patch("src.ui.pipeline_runner._build_script_aware_rewriter") as mk_rw:
        rw = MagicMock()
        from src.pipeline.script_aware_rewrite import RewriterOutput
        rw.rewrite.return_value = RewriterOutput(
            new_text="new body", new_queries=["new-q"], cost_usd=0.001
        )
        mk_rw.return_value = rw

        # Reselect returns a healthy score
        new_sa = MagicMock()
        new_sa.per_asset_content_scores = [0.80]
        runner.asset_selector._select_for_segment.return_value = new_sa

        result = runner.run_script_aware_rewrite(minimal_processed, minimal_brief)

    assert result.total_rewrites == 1
    assert minimal_processed.segments[0].segment_text == "new body"


def test_runner_script_aware_flags_propagate_to_final_selection():
    """When flagged_segment_ids is passed to run_aligned_selection, matching
    SegmentAssets are marked needs_review=True on the final selection."""
    from src.ui.pipeline_runner import PipelineRunner, _apply_flagged_review

    sa = MagicMock()
    sa.segment = MagicMock(segment_id="seg-X")
    sa.needs_review = False
    selection = MagicMock(segment_assets=[sa])

    _apply_flagged_review(selection, {"seg-X"})

    assert sa.needs_review is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/pipeline/test_runner_script_aware.py -v`
Expected: FAIL — `run_script_aware_rewrite`, `_build_script_aware_rewriter`, `_apply_flagged_review` don't exist.

- [ ] **Step 3: Implement**

In `src/ui/pipeline_runner.py`, after the imports, add the module-level helper:

```python
def _apply_flagged_review(selection, flagged_segment_ids: set[str]) -> None:
    """Set needs_review=True on segment_assets whose segment_id is flagged.

    Exported for testability; called from run_aligned_selection after the
    post-TTS selection is built.
    """
    if not flagged_segment_ids:
        return
    for sa in selection.segment_assets:
        seg_id = getattr(getattr(sa, "segment", None), "segment_id", None)
        if seg_id in flagged_segment_ids:
            sa.needs_review = True


def _build_script_aware_rewriter():
    """Construct a ScriptAwareRewriter with the project's Gemini provider.

    Extracted as a helper so integration tests can patch it.
    """
    from src.pipeline.llm_provider import GeminiProvider
    from src.pipeline.script_aware_rewrite import ScriptAwareRewriter
    provider = GeminiProvider(model=settings.llm_model or None)
    return ScriptAwareRewriter(
        llm_provider=provider,
        prompt_path="prompts/script_aware_rewrite.md",
    )
```

Then, as a new method on `PipelineRunner` (place it after `process_brief`, before `plan_shots`):

```python
    def run_script_aware_rewrite(
        self,
        processed: ProcessedBrief,
        brief: CreativeBrief,
    ):
        """Pre-TTS coverage check + bounded rewrite loop.

        Returns a ScriptAwareRewriteResult. Mutates processed.segments in place
        for rewritten segments. Caller propagates
        ``result.flagged_segment_ids`` to the final SegmentAssets via
        run_aligned_selection(..., flagged_segment_ids=...).

        No-op when brief.script_aware_rewrite is False OR
        settings.enable_script_aware_rewrite is False.
        """
        from src.pipeline.script_aware_rewrite import (
            ScriptAwareRewriteResult, run_script_aware_loop,
        )
        flag_on = bool(getattr(brief, "script_aware_rewrite", False)) \
                  or settings.enable_script_aware_rewrite
        if not flag_on:
            return ScriptAwareRewriteResult(
                decisions=[], total_rewrites=0, total_cost_usd=0.0,
            )

        # Pre-TTS retrieval (uses estimated durations).
        character_id = brief.character_id if brief.character_consistency else None
        pre_sel = self.asset_selector.select(
            processed.segments, processed.style_config,
            self.database, self.embedding_service,
            character_id=character_id,
        )

        rewriter = _build_script_aware_rewriter()

        rescore_kwargs = dict(
            database=self.database,
            embedding_service=self.embedding_service,
            style_anchor=getattr(pre_sel, "style_anchor_embedding", None),
            style_consistency=processed.style_config.consistency,
            selected_asset_ids=set(),
            candidates_per_query=self.asset_selector.candidates_per_query,
            character_id=character_id,
        )

        result = run_script_aware_loop(
            processed=processed,
            pre_tts_selection=pre_sel,
            rewriter=rewriter,
            selector=self.asset_selector,
            threshold=settings.script_aware_content_threshold,
            max_rewrites=settings.script_aware_max_rewrites,
            rewrite_enabled=True,
            rescore_kwargs=rescore_kwargs,
        )
        logger.info(
            "script-aware rewrite: total_rewrites=%d, cost_usd=%.4f, flagged=%s",
            result.total_rewrites, result.total_cost_usd, result.flagged_segment_ids,
        )
        return result
```

Also, modify `run_aligned_selection` signature (around line 547) to accept a new keyword arg and apply the flag at the end:

```python
    def run_aligned_selection(
        self,
        processed: ProcessedBrief,
        voiceover_result: VoiceoverResult,
        brief: CreativeBrief,
        progress_callback: Callable[[str, str | None], None] | None = None,
        flagged_segment_ids: set[str] | None = None,
    ) -> tuple[SelectionResult, VoiceoverResult, ProcessedBrief, object]:
```

At the end of that method (both branches — ALIGNED and non-ALIGNED), before the final `return`, add:

```python
        _apply_flagged_review(selection, flagged_segment_ids or set())
```

**Exact location to add — ALIGNED branch:** inside `run_aligned_selection`, right before `return self._attempt_aligned_selection(...)` at the top of the ALIGNED path — change to:

```python
        if self.tier == PipelineTier.ALIGNED:
            selection, vo, processed_out, shot_plan = self._attempt_aligned_selection(
                processed, voiceover_result, brief, progress_callback=progress_callback
            )
            _apply_flagged_review(selection, flagged_segment_ids or set())
            return selection, vo, processed_out, shot_plan
```

And at the end of the non-ALIGNED branch, before `return selection, voiceover_result, processed, None`:

```python
        _apply_flagged_review(selection, flagged_segment_ids or set())
        return selection, voiceover_result, processed, None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/pipeline/test_runner_script_aware.py -v`
Expected: PASS (3 tests)

Also verify no regressions:
Run: `pytest tests/pipeline/ -v -x`
Expected: PASS (all existing pipeline tests green)

- [ ] **Step 5: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add src/ui/pipeline_runner.py tests/pipeline/test_runner_script_aware.py
git commit -m "feat(runner): wire script-aware rewrite pre-TTS; propagate needs_review

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 9: UI checkbox in Step 1

**Files:**
- Modify: `src/ui/views/generate.py`
- Modify: `tests/ui/test_generate_script_aware.py` (new)

- [ ] **Step 1: Write the failing test**

Create `tests/ui/test_generate_script_aware.py`:

```python
from unittest.mock import MagicMock, patch

import streamlit as st


def test_build_brief_passes_script_aware_flag():
    """When verbatim_mode is off and script_aware_mode is on, the built
    CreativeBrief carries script_aware_rewrite=True."""
    from src.ui.views.generate import _build_brief

    # Minimal session state to satisfy _build_brief
    st.session_state.clear()
    st.session_state.update({
        "brief_mode": "Structured",
        "verbatim_mode": False,
        "script_aware_mode": True,
        "hook_text": "h", "body_text": "b", "cta_text": "c",
        "brief_freeform": "",
        "creative_direction": "", "platform": "meta",
        "duration_target": 15.0, "default_voice_id": "v",
        "tts_model": "eleven_v3",
        "character_mode": False,
    })
    brief = _build_brief()
    assert brief.script_aware_rewrite is True


def test_build_brief_script_aware_defaults_false():
    from src.ui.views.generate import _build_brief

    st.session_state.clear()
    st.session_state.update({
        "brief_mode": "Structured",
        "verbatim_mode": False,
        "hook_text": "h", "body_text": "b", "cta_text": "c",
        "brief_freeform": "", "creative_direction": "",
        "platform": "meta", "duration_target": 15.0,
        "default_voice_id": "v", "tts_model": "eleven_v3",
        "character_mode": False,
    })
    brief = _build_brief()
    assert brief.script_aware_rewrite is False


def test_save_step1_form_persists_script_aware():
    from src.ui.views.generate import _save_step1_form

    st.session_state.clear()
    st.session_state["script_aware_mode"] = True
    _save_step1_form()
    assert st.session_state["_form"]["script_aware_mode"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/ui/test_generate_script_aware.py -v`
Expected: FAIL — key not read/written.

- [ ] **Step 3: Implement**

In `src/ui/views/generate.py`:

**(a)** In `_save_step1_form` (the dict literal around line 64-90), add after `"verbatim_mode"`:

```python
        "script_aware_mode": st.session_state.get("script_aware_mode", False),
```

**(b)** In `_build_brief` (around line 449, after the `verbatim` assignment), add:

```python
    kwargs["script_aware_rewrite"] = bool(st.session_state.get("script_aware_mode", False))
```

**(c)** In `_render_step1` (near the verbatim checkbox around line 551-566), add a new checkbox block. Place it AFTER the verbatim checkbox:

```python
    st.checkbox(
        "Script-aware assembly (rewrite weak segments before TTS)",
        value=bool(st.session_state.get("script_aware_mode", False)),
        key="script_aware_mode",
        help=(
            "Before generating audio, check whether the library has strong "
            "matches for each segment. Segments with weak coverage are "
            "rewritten toward concepts the library can actually show. "
            "Adds ~2-5 s and a few cents per brief. Off by default."
        ),
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/ui/test_generate_script_aware.py -v`
Expected: PASS (3 tests)

Also verify no regressions:
Run: `pytest tests/ui/ -v -x`
Expected: PASS (all existing UI tests green)

- [ ] **Step 5: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add src/ui/views/generate.py tests/ui/test_generate_script_aware.py
git commit -m "feat(ui): Step 1 script-aware assembly checkbox

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 10: Wire UI call-site to invoke `run_script_aware_rewrite`

**Files:**
- Modify: `src/ui/views/generate.py` (the generate flow that calls `runner.process_brief`, `runner.generate_voiceover`, `runner.run_aligned_selection`)

**Context:** Find where `runner.process_brief(brief)` is invoked in `generate.py` (grep for `process_brief`). Between that line and the `generate_voiceover` call, insert the script-aware step. Then pass `result.flagged_segment_ids` to `run_aligned_selection`.

- [ ] **Step 1: Locate call-site**

Run: `grep -n "process_brief\|generate_voiceover\|run_aligned_selection" src/ui/views/generate.py`

Expected: 3-6 call-site lines. Note the function name containing them (likely `_generate_ad` or similar).

- [ ] **Step 2: Write the failing test**

Append to `tests/ui/test_generate_script_aware.py`:

```python
def test_generate_flow_calls_script_aware_between_brief_and_tts():
    """The generate flow must call run_script_aware_rewrite AFTER
    process_brief and BEFORE generate_voiceover, then pass flagged ids to
    run_aligned_selection."""
    from src.ui.views.generate import _run_generation_pipeline
    from src.pipeline.script_aware_rewrite import ScriptAwareRewriteResult

    runner = MagicMock()
    runner.process_brief.return_value = MagicMock()  # processed
    runner.run_script_aware_rewrite.return_value = ScriptAwareRewriteResult(
        decisions=[], total_rewrites=0, total_cost_usd=0.0,
        flagged_segment_ids={"seg-X"},
    )
    runner.generate_voiceover.return_value = MagicMock()
    runner.run_aligned_selection.return_value = (
        MagicMock(), MagicMock(), MagicMock(), None
    )

    _run_generation_pipeline(runner, brief=MagicMock())

    # Order check
    names_called = [c[0] for c in runner.method_calls]
    brief_i = names_called.index("process_brief")
    script_i = names_called.index("run_script_aware_rewrite")
    vo_i = names_called.index("generate_voiceover")
    select_i = names_called.index("run_aligned_selection")
    assert brief_i < script_i < vo_i < select_i

    # flagged_segment_ids is threaded through
    _, kwargs = runner.run_aligned_selection.call_args
    assert kwargs.get("flagged_segment_ids") == {"seg-X"}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/ui/test_generate_script_aware.py::test_generate_flow_calls_script_aware_between_brief_and_tts -v`
Expected: FAIL — `_run_generation_pipeline` doesn't exist, or order is wrong.

- [ ] **Step 4: Implement**

If the existing generate flow is embedded in a callback (e.g., `_generate_ad_button_handler`), extract a pure orchestrator function `_run_generation_pipeline(runner, brief) -> ...` that makes the sequential calls. The extraction is mechanical: move the body of the existing handler into `_run_generation_pipeline`, call it from the handler.

Inside `_run_generation_pipeline`:

```python
def _run_generation_pipeline(runner, brief):
    processed = runner.process_brief(brief)
    script_aware = runner.run_script_aware_rewrite(processed, brief)
    voiceover = runner.generate_voiceover(
        full_script=processed.full_script,
        # ... existing kwargs for this call stay identical to pre-refactor
    )
    selection, vo, processed_out, shot_plan = runner.run_aligned_selection(
        processed, voiceover, brief,
        flagged_segment_ids=script_aware.flagged_segment_ids,
    )
    return selection, vo, processed_out, shot_plan, script_aware
```

The exact kwargs for `generate_voiceover` must be copied from the existing call — do not invent new ones.

- [ ] **Step 5: Run test + regressions**

Run: `pytest tests/ui/test_generate_script_aware.py -v`
Expected: PASS

Run: `pytest tests/ui/ -v -x`
Expected: PASS (existing UI tests unchanged)

- [ ] **Step 6: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add src/ui/views/generate.py tests/ui/test_generate_script_aware.py
git commit -m "feat(ui): thread run_script_aware_rewrite into generate pipeline

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 11: Integration regression — flag off = byte-identical

**Files:**
- Modify: `tests/pipeline/test_runner_script_aware.py`

- [ ] **Step 1: Add the regression test**

Append to `tests/pipeline/test_runner_script_aware.py`:

```python
def test_flag_off_pipeline_invokes_no_script_aware_calls(minimal_brief, minimal_processed):
    """When script_aware_rewrite is False, runner.run_script_aware_rewrite
    returns immediately and does NOT call asset_selector.select or build
    the rewriter."""
    from src.ui.pipeline_runner import PipelineRunner
    minimal_brief.script_aware_rewrite = False

    with patch("src.ui.pipeline_runner.AssetDatabase"), \
         patch("src.ui.pipeline_runner.EmbeddingService"), \
         patch("src.ui.pipeline_runner.AssetIngestor"), \
         patch("src.ui.pipeline_runner.Stage1Pipeline"), \
         patch("src.ui.pipeline_runner._build_script_aware_rewriter") as mk_rw:
        runner = PipelineRunner(tier=PipelineTier.FAST)
    runner.asset_selector = MagicMock()

    result = runner.run_script_aware_rewrite(minimal_processed, minimal_brief)

    assert result.total_rewrites == 0
    assert result.decisions == []
    runner.asset_selector.select.assert_not_called()
    runner.asset_selector._select_for_segment.assert_not_called()
    mk_rw.assert_not_called()
```

- [ ] **Step 2: Run test**

Run: `pytest tests/pipeline/test_runner_script_aware.py -v -k flag_off`
Expected: PASS

- [ ] **Step 3: Full test sweep**

Run: `pytest -x`
Expected: PASS all (including all pre-existing tests).

If any pre-existing test fails because `run_aligned_selection` now accepts `flagged_segment_ids`: the signature added is keyword-only with a `None` default, so existing callers work unchanged. Investigate before editing.

- [ ] **Step 4: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add tests/pipeline/test_runner_script_aware.py
git commit -m "test(script-aware): pin flag-off = zero side effects

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 12: ADR-014 + ARCHITECTURE.md

**Files:**
- Create: `docs/adr/014-script-aware-assembly.md`
- Modify: `docs/ARCHITECTURE.md` (under the brief_processor section — grep `brief_processor` to locate)

- [ ] **Step 1: Create ADR-014**

Create `docs/adr/014-script-aware-assembly.md`:

```markdown
# ADR-014: Script-Aware Assembly (Option D)

**Status:** Accepted
**Date:** 2026-04-21

## Context

ADR-013 (dense-caption hybrid retrieval) closed most of the unprepared-brief
coverage gap: Findies TryOn gained +15 L2 / +14 action on 2026-04-21 eval.
The residual gap is whether the ScriptWriter steers toward library concepts
or writes freely and hopes for matches. Phase 2d's post-judge
`rewrite_soft_threshold` is the ALIGNED-only half: runs after VisionJudge
and pays TTS cost per rewrite attempt.

## Decision

Add a pre-TTS rewrite loop that detects script segments whose best library
match scores below a threshold, rewrites them via LLM seeded with the top-K
captions of the near-miss candidates, and re-runs retrieval on the new
wording — all before TTS renders audio.

Gated by `CreativeBrief.script_aware_rewrite` (per-brief UI flag) and
`settings.enable_script_aware_rewrite` (ops default), both off by default.
Orthogonal to `PipelineTier`: composable with FAST or ALIGNED.

Phase A uses an embedding-similarity threshold as the coverage signal.
Phase B (ships off) layers a Gemini Flash judge on borderline segments.

## Consequences

- No DB changes, no new dependencies, no migrations.
- Cost: +1 embedding-retrieval pass per brief (sub-second). +N Gemini
  Flash calls where N = number of weak segments (typically 0–3).
  Per-rewrite ~\$0.001. Latency: +2–5 s.
- When combined with ALIGNED, pre-TTS rewrite runs first, then ALIGNED's
  Phase 2d soft-rewrite runs unchanged on the rewritten script.
- `SegmentAssets.needs_review` already exists (from Phase 2d) and is
  reused: set post-TTS by `_apply_flagged_review` using
  `ScriptAwareRewriteResult.flagged_segment_ids`.
- Kill-switch: `enable_script_aware_rewrite=False` + unchecked UI box
  reverts to pre-feature behavior.

## Outcomes

Measured after Phase A rollout on Findies TryOn (unprepared) + Amazon UGC
(prepared), via `eval/alignment/runner.py`, 2 runs per brief with flag on
vs. off. Outcomes table TBD (filled after eval run in Task 13).

**Success criterion:** Findies TryOn L2 improves ≥ +5 pts average without
regressing Amazon below ±5 noise floor.

Phase B rollout gate: if Phase A alone meets the success criterion, Phase B
stays shipped but off. If the failure mode is borderline-score segments
that shouldn't have been rewritten, we turn Phase B on.

## Alternatives Considered

- **Third `PipelineTier.SCRIPT_AWARE` enum value.** Rejected — chose
  orthogonal composable flag so FAST+script-aware and ALIGNED+script-aware
  are both reachable. Enum forces one-of-three.
- **LLM coverage judge as the only signal (Phase B as Phase A).**
  Rejected — adds LLM cost on every segment before we know the feature
  helps. Embedding score is free; judge layered on when cheap signal
  is ambiguous.
- **Full inventory-aware ScriptWriter** (original Option D Stage A/B/C
  framing). Rejected — larger rewrite of `BriefProcessor`, touches initial
  script generation. Deferred; this ADR is strictly additive.
- **Multi-pass rewrite per segment.** Rejected — Phase 2d already learned
  second-pass rewrites converge on similar failure modes. One attempt
  then accept keeps cost bounded and predictable.
- **Per-segment TTS regeneration** (rewrite AFTER first TTS). Rejected —
  introduces a new pattern (today TTS runs once on full script). Two
  retrieval passes is simpler and keeps Eleven V3 prosody consistent.

## References

- Spec: `docs/superpowers/specs/2026-04-21-script-aware-assembly-design.md`
- Plan: `docs/superpowers/plans/2026-04-21-script-aware-assembly.md`
- Related: [ADR-013](013-caption-hybrid-retrieval.md) (prerequisite),
  [ADR-010](010-shot-list-vision-judge-alignment.md) (ALIGNED tier composition)
```

- [ ] **Step 2: Update ARCHITECTURE.md**

Find the brief_processor section in `docs/ARCHITECTURE.md` (grep for `brief_processor`). Add a bullet:

```markdown
- **Script-aware assembly (optional, pre-TTS).** When enabled via
  `CreativeBrief.script_aware_rewrite`, `PipelineRunner.run_script_aware_rewrite`
  runs a coverage check on a pre-TTS retrieval pass; segments with
  `max(per_asset_content_scores) < settings.script_aware_content_threshold`
  are rewritten once via `ScriptAwareRewriter` using the top-K captions of
  the near-miss candidates. Orthogonal to `PipelineTier`. See ADR-014.
```

- [ ] **Step 3: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add docs/adr/014-script-aware-assembly.md docs/ARCHITECTURE.md
git commit -m "docs(adr-014): script-aware assembly decision + ARCHITECTURE update

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 13: Phase A eval gate (manual — informs Phase B)

**Files:** none modified.

This is a **manual step performed by the user**, not by a subagent.

- [ ] **Step 1: Smoke test locally with Findies brief**

Run the UI, tick the "Script-aware assembly" box, generate on the Findies TryOn brief. Confirm in logs that `script-aware rewrite: total_rewrites=N, ...` appears. If N=0 on an unprepared brief, the threshold is likely too low — try `script_aware_content_threshold=0.70` env override.

- [ ] **Step 2: Run eval alignment harness**

Run both briefs, 2 runs per config (flag on / flag off):

```bash
docker compose exec ui python -m eval.alignment.runner --brief findies_tryon
# x2 with SCRIPT_AWARE_REWRITE=1
# x2 with SCRIPT_AWARE_REWRITE=0

docker compose exec ui python -m eval.alignment.runner --brief amazon_ugc
# same 4 runs
```

- [ ] **Step 3: Decide Phase B gate**

Fill ADR-014 Outcomes table. Decision:

- **Findies +5 L2 or more, Amazon within ±5:** Phase A wins. Phase B becomes optional — ship it but leave disabled.
- **Findies moves but Amazon regresses materially:** tune `script_aware_content_threshold` higher; Phase B likely helps (its judge would skip borderline Amazon segments). Proceed.
- **No meaningful move:** investigate — probably threshold mis-set or captions don't reflect library breadth.

---

## Phase B — LLM coverage judge (v2, ships disabled)

Only build Phase B if the Phase A gate recommends it.

### Task 14: `CoverageJudge` + prompt

**Files:**
- Create: `prompts/script_aware_judge.md`
- Modify: `src/pipeline/script_aware_rewrite.py`
- Modify: `tests/test_script_aware_rewrite.py`

- [ ] **Step 1: Create prompt**

Create `prompts/script_aware_judge.md`:

```markdown
# Script-aware coverage judge

You are deciding whether the asset library has a clip that genuinely matches
one script segment, or whether the segment needs to be rewritten.

## Inputs

- **Segment narration:** {segment_text}
- **Top 5 candidate clip captions (what retrieval thinks is closest):**
{captions}

## Decision

Answer with ONE word, no punctuation:
- `strong` — at least one caption describes a clip that a viewer would
  plausibly see while hearing the narration.
- `weak` — no caption describes a clip that fits; narration should be
  rewritten.

## Output

Just `strong` or `weak`. No explanation.
```

- [ ] **Step 2: Write failing tests**

Append to `tests/test_script_aware_rewrite.py`:

```python
from src.pipeline.script_aware_rewrite import CoverageJudge


def test_coverage_judge_parses_strong():
    llm = _make_llm("strong")
    judge = CoverageJudge(llm_provider=llm, prompt_path="prompts/script_aware_judge.md")
    assert judge.judge(segment_text="run on beach", captions=["beach runner"]) == "strong"


def test_coverage_judge_parses_weak():
    llm = _make_llm("weak")
    judge = CoverageJudge(llm_provider=llm, prompt_path="prompts/script_aware_judge.md")
    assert judge.judge(segment_text="x", captions=[]) == "weak"


def test_coverage_judge_unexpected_output_defaults_weak():
    """Conservative default — if the judge answers anything odd, assume weak
    so we bias toward rewriting rather than silently skipping."""
    llm = _make_llm("maybe strong, with caveats")
    judge = CoverageJudge(llm_provider=llm, prompt_path="prompts/script_aware_judge.md")
    assert judge.judge(segment_text="x", captions=[]) == "weak"


def test_evaluate_coverage_with_judge_borderline_consults_judge():
    sa = _FakeSA(_FakeSegment("edge"), [0.52])  # threshold 0.55, band 0.10 → borderline
    judge = MagicMock(judge=MagicMock(return_value="weak"))
    captions_fn = lambda sa_: ["cap-a", "cap-b"]
    result = evaluate_coverage(
        [sa], threshold=0.55, judge=judge, judge_band=0.10,
        text_fn=lambda sa_: "text", captions_fn=captions_fn,
    )
    assert [w.segment.segment_id for w in result] == ["edge"]
    judge.judge.assert_called_once()


def test_evaluate_coverage_with_judge_strong_borderline_skipped():
    sa = _FakeSA(_FakeSegment("edge"), [0.52])
    judge = MagicMock(judge=MagicMock(return_value="strong"))
    result = evaluate_coverage(
        [sa], threshold=0.55, judge=judge, judge_band=0.10,
        text_fn=lambda sa_: "text", captions_fn=lambda sa_: ["c"],
    )
    assert result == []


def test_evaluate_coverage_with_judge_strong_weak_bypasses_judge():
    """Scores well below threshold-band don't consult the judge."""
    sa = _FakeSA(_FakeSegment("clearly-weak"), [0.30])  # below 0.55-0.10=0.45
    judge = MagicMock()
    result = evaluate_coverage(
        [sa], threshold=0.55, judge=judge, judge_band=0.10,
        text_fn=lambda sa_: "text", captions_fn=lambda sa_: ["c"],
    )
    assert len(result) == 1
    judge.judge.assert_not_called()
```

- [ ] **Step 3: Run test to fail**

Run: `pytest tests/test_script_aware_rewrite.py -v -k judge`
Expected: FAIL — `CoverageJudge` missing, `evaluate_coverage` doesn't accept judge kwargs.

- [ ] **Step 4: Implement `CoverageJudge` and extend `evaluate_coverage`**

Append to `src/pipeline/script_aware_rewrite.py`:

```python
class CoverageJudge:
    """Calls Gemini Flash to decide strong/weak on a borderline segment.

    Conservative default: any answer that isn't exactly 'strong'
    (after lowercase + strip) is treated as 'weak'.
    """

    def __init__(self, llm_provider, prompt_path: str):
        self._llm = llm_provider
        self._prompt = Path(prompt_path).read_text()

    def judge(self, *, segment_text: str, captions: list[str]) -> str:
        prompt = self._prompt.format(
            segment_text=segment_text,
            captions="\n".join(f"- {c}" for c in captions) or "- (none)",
        )
        try:
            resp = self._llm.complete(prompt)
        except Exception:
            logger.warning("script-aware judge LLM call failed", exc_info=True)
            return "weak"
        answer = (resp.text or "").strip().lower()
        return "strong" if answer == "strong" else "weak"
```

And extend `evaluate_coverage` signature:

```python
def evaluate_coverage(
    segment_assets,
    threshold: float,
    *,
    judge: "CoverageJudge | None" = None,
    judge_band: float = 0.0,
    text_fn=None,
    captions_fn=None,
):
    """Phase A: threshold filter; Phase B: judge-band consultation.

    When ``judge`` is given, segment scores in ``[threshold - judge_band,
    threshold + judge_band]`` consult the judge. Scores strictly below
    ``threshold - judge_band`` bypass the judge (clearly weak). Scores
    above ``threshold + judge_band`` are always strong.

    ``text_fn(sa) -> str`` and ``captions_fn(sa) -> list[str]`` are required
    when ``judge`` is given (they tell the judge what to read).
    """
    weak: list = []
    for sa in segment_assets:
        score = _segment_max_score(sa)
        if judge is None:
            if score < threshold:
                weak.append(sa)
            continue
        low = threshold - judge_band
        high = threshold + judge_band
        if score < low:
            weak.append(sa)
        elif score > high:
            continue
        else:
            verdict = judge.judge(
                segment_text=text_fn(sa), captions=captions_fn(sa),
            )
            if verdict == "weak":
                weak.append(sa)
    weak.sort(key=_segment_max_score)
    return weak
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_script_aware_rewrite.py -v`
Expected: PASS all (~23 tests).

- [ ] **Step 6: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add src/pipeline/script_aware_rewrite.py prompts/script_aware_judge.md tests/test_script_aware_rewrite.py
git commit -m "feat(script-aware): CoverageJudge + Phase B judge-band evaluate_coverage

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 15: Wire Phase B judge into `run_script_aware_loop` + runner

**Files:**
- Modify: `src/pipeline/script_aware_rewrite.py`
- Modify: `src/ui/pipeline_runner.py`
- Modify: `tests/test_script_aware_rewrite.py`

- [ ] **Step 1: Write failing test**

Append to `tests/test_script_aware_rewrite.py`:

```python
def test_loop_passes_judge_when_enabled():
    """When judge is provided, evaluate_coverage is called with judge kwargs."""
    from src.pipeline.script_aware_rewrite import RewriterOutput
    sa = _make_sa("s1", "orig", [0.52], ["cap"])  # borderline
    judge = MagicMock(judge=MagicMock(return_value="weak"))
    rw = _make_rewriter([
        RewriterOutput(new_text="new", new_queries=["new-q"], cost_usd=0.001)
    ])
    selector = _make_selector(
        lambda s: _make_sa(s.segment_id, s.segment_text, [0.80], [])
    )

    result = run_script_aware_loop(
        processed=MagicMock(segments=[sa.segment]),
        pre_tts_selection=MagicMock(segment_assets=[sa]),
        rewriter=rw, selector=selector,
        threshold=0.55, max_rewrites=5,
        rewrite_enabled=True, rescore_kwargs={},
        judge=judge, judge_band=0.10,
    )
    judge.judge.assert_called_once()
    assert result.total_rewrites == 1
```

- [ ] **Step 2: Run test to fail**

Run: `pytest tests/test_script_aware_rewrite.py -v -k loop_passes_judge`
Expected: FAIL — `run_script_aware_loop` doesn't accept `judge`.

- [ ] **Step 3: Extend `run_script_aware_loop`**

In `src/pipeline/script_aware_rewrite.py`, extend the signature and swap the `evaluate_coverage` call to pass judge kwargs:

```python
def run_script_aware_loop(
    *,
    processed,
    pre_tts_selection,
    rewriter: "ScriptAwareRewriter | None",
    selector,
    threshold: float,
    max_rewrites: int,
    rewrite_enabled: bool,
    rescore_kwargs: dict,
    judge: "CoverageJudge | None" = None,
    judge_band: float = 0.0,
) -> ScriptAwareRewriteResult:
    ...  # existing header
    if not rewrite_enabled or rewriter is None:
        return ScriptAwareRewriteResult(decisions=[], total_rewrites=0, total_cost_usd=0.0)

    if judge is not None:
        weak = evaluate_coverage(
            pre_tts_selection.segment_assets, threshold,
            judge=judge, judge_band=judge_band,
            text_fn=lambda sa: sa.segment.segment_text,
            captions_fn=_top_k_captions,
        )
    else:
        weak = evaluate_coverage(pre_tts_selection.segment_assets, threshold)
    ...  # rest unchanged
```

- [ ] **Step 4: Wire into runner**

In `src/ui/pipeline_runner.py`, in `run_script_aware_rewrite`, construct a judge when enabled and pass it:

```python
        judge = None
        if settings.enable_script_aware_judge:
            from src.pipeline.llm_provider import GeminiProvider
            from src.pipeline.script_aware_rewrite import CoverageJudge
            provider = GeminiProvider(model=settings.script_aware_judge_model)
            judge = CoverageJudge(
                llm_provider=provider,
                prompt_path="prompts/script_aware_judge.md",
            )

        result = run_script_aware_loop(
            processed=processed,
            pre_tts_selection=pre_sel,
            rewriter=rewriter,
            selector=self.asset_selector,
            threshold=settings.script_aware_content_threshold,
            max_rewrites=settings.script_aware_max_rewrites,
            rewrite_enabled=True,
            rescore_kwargs=rescore_kwargs,
            judge=judge,
            judge_band=settings.script_aware_judge_band,
        )
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_script_aware_rewrite.py tests/pipeline/test_runner_script_aware.py -v`
Expected: PASS all.

- [ ] **Step 6: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add src/pipeline/script_aware_rewrite.py src/ui/pipeline_runner.py tests/test_script_aware_rewrite.py
git commit -m "feat(script-aware): Phase B judge wired into loop + runner

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 16: ADR-014 Outcomes fill + final polish

**Files:**
- Modify: `docs/adr/014-script-aware-assembly.md` (Outcomes table)
- Modify: `TODO.md` (mark item done)

- [ ] **Step 1: Fill ADR outcomes table**

After running full eval per Task 13, populate the Outcomes table with
baseline / run 1 / run 2 / avg / Δ rows for overall + semantic + action + beat
axes, modeled on ADR-013's table.

- [ ] **Step 2: Update TODO.md**

Find the Option D / script-aware entry (grep `TODO.md` for "Option D" or
"script"), mark it complete with a link to ADR-014.

- [ ] **Step 3: Full test sweep**

Run: `pytest -x`
Expected: PASS all (no pre-existing test broken, all new tests green).

- [ ] **Step 4: Commit**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/script-aware-assembly
git add docs/adr/014-script-aware-assembly.md TODO.md
git commit -m "docs(adr-014): Outcomes filled from 2026-04-XX eval; TODO closed

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

## Self-review summary

**Spec coverage check:**
- Settings (spec §Data model): Task 1 ✓
- Dataclasses: Task 2 ✓
- `evaluate_coverage` (Phase A + B): Tasks 3, 14 ✓
- Prompt files: Tasks 4, 14 ✓
- `ScriptAwareRewriter`: Task 5 ✓
- `run_script_aware_loop`: Tasks 6, 15 ✓
- CreativeBrief field: Task 7 ✓
- PipelineRunner integration + `_apply_flagged_review`: Task 8 ✓
- UI checkbox + `_save_step1_form` + `_build_brief`: Task 9 ✓
- Call-site wiring in generate flow: Task 10 ✓
- Regression (flag off byte-identical): Task 11 ✓
- ADR + ARCHITECTURE: Task 12 ✓
- Eval gate: Task 13 ✓
- Phase B judge: Tasks 14, 15 ✓
- Outcomes fill: Task 16 ✓

All spec requirements mapped to a task. No placeholders or "TBD" in executable steps.
