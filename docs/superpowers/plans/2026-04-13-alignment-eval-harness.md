# Alignment Eval Harness — Phase 0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a four-layer evaluation harness for voiceover↔video alignment and record a baseline measurement of the current pipeline against the Amazon UGC reference, before any architectural changes.

**Architecture:** A new `eval/alignment/` package with independent layers (retrieval recall, end-to-end vision grader, reference comparison) wired together by a CLI runner. Response caching keyed on input hashes so repeated harness runs during development are near-free. No source code under `src/` is modified in Phase 0 — this is purely additive measurement infrastructure.

**Tech Stack:** Python 3.11, pytest, pydantic, existing `EmbeddingService` + `Database` from the project, Anthropic SDK for the vision grader (new dep), ffmpeg (already available) for frame extraction from output videos, YAML for the labeled set.

**Spec:** `docs/superpowers/specs/2026-04-13-voiceover-video-alignment-design.md`

---

## File Structure

```
eval/
  alignment/
    __init__.py
    types.py                 # LabeledLine, RetrievalMetrics, LineGrade, AlignmentReport
    labeled_set.yaml         # 15 narration lines with acceptable_asset_ids
    amazon_ugc_brief.yaml    # brief used for baseline generation
    layer1_retrieval.py      # recall@K against labeled set
    layer2_grader.py         # vision-LLM grader over a finished ad
    layer4_reference.py      # reference comparison helper
    vision_client.py         # thin Anthropic vision-capable client with disk cache
    cache/                   # .gitignore'd response cache
    runner.py                # orchestrates layers, writes a report
scripts/
  eval_alignment.py          # CLI entrypoint (argparse)
tests/
  eval/
    __init__.py
    alignment/
      __init__.py
      test_types.py
      test_layer1_retrieval.py
      test_layer2_grader.py
      test_vision_client.py
      test_runner.py
reports/
  baseline-2026-04-13/       # baseline outputs (committed)
```

**Responsibilities:**
- `types.py` — dataclasses only, no logic, importable everywhere.
- `layer1_retrieval.py` — takes a labeled set + retrieval callable, returns `RetrievalMetrics`. No I/O beyond what the callable does.
- `layer2_grader.py` — takes an output mp4 + voiceover segments + `VisionClient`, returns `AlignmentReport`. Pure; `VisionClient` handles the network.
- `vision_client.py` — wraps Anthropic messages API with a disk cache. Only module that touches the network.
- `runner.py` — glues the above, knows nothing about argparse.
- `scripts/eval_alignment.py` — thin argparse wrapper around `runner.py`.

---

## Task 1: Scaffold eval package and dataclasses

**Files:**
- Create: `eval/__init__.py` (empty)
- Create: `eval/alignment/__init__.py` (empty)
- Create: `eval/alignment/types.py`
- Create: `tests/eval/__init__.py` (empty)
- Create: `tests/eval/alignment/__init__.py` (empty)
- Create: `tests/eval/alignment/test_types.py`
- Modify: `pyproject.toml` — add `anthropic = "^0.40.0"` under `[tool.poetry.dependencies]`
- Modify: `.gitignore` — add `eval/alignment/cache/`

- [ ] **Step 1: Write the failing test**

Create `tests/eval/alignment/test_types.py`:

```python
"""Tests for eval/alignment/types.py dataclasses."""
from eval.alignment.types import (
    AlignmentReport,
    LabeledLine,
    LineGrade,
    RetrievalMetrics,
)


class TestLabeledLine:
    def test_construction(self):
        line = LabeledLine(
            line_index=0,
            narration="Tired of scrolling endlessly?",
            acceptable_asset_ids=[42, 43, 44],
            notes="hook line, expect phone in hand",
        )
        assert line.line_index == 0
        assert line.acceptable_asset_ids == [42, 43, 44]
        assert line.notes == "hook line, expect phone in hand"


class TestRetrievalMetrics:
    def test_recall_at_k(self):
        m = RetrievalMetrics(
            recall_at_1=0.6,
            recall_at_5=0.8,
            recall_at_12=0.9,
            per_line_hits={0: 1, 1: 5, 2: 12},
            n_lines=3,
        )
        assert m.recall_at_12 == 0.9
        assert m.per_line_hits[1] == 5


class TestLineGrade:
    def test_grade_fields(self):
        grade = LineGrade(
            line_index=0,
            narration="Tired of scrolling?",
            on_screen_asset_id=42,
            timestamp_sec=1.5,
            semantic_score=80,
            action_score=70,
            beat_score=90,
            overall=80,
            reasoning="phone visible, action matches",
        )
        assert grade.overall == 80
        assert grade.semantic_score == 80


class TestAlignmentReport:
    def test_report_aggregation(self):
        grades = [
            LineGrade(
                line_index=i,
                narration=f"line {i}",
                on_screen_asset_id=i,
                timestamp_sec=float(i),
                semantic_score=80,
                action_score=70,
                beat_score=90,
                overall=80,
                reasoning="",
            )
            for i in range(3)
        ]
        report = AlignmentReport(
            per_line=grades,
            overall=80.0,
            semantic_avg=80.0,
            action_avg=70.0,
            beat_avg=90.0,
            worst_moments=[],
            variant_name="baseline",
            output_path="reports/baseline-2026-04-13/ad.mp4",
        )
        assert report.overall == 80.0
        assert len(report.per_line) == 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/eval/alignment/test_types.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'eval.alignment.types'`.

- [ ] **Step 3: Implement the dataclasses**

Create `eval/__init__.py` (empty).
Create `eval/alignment/__init__.py` (empty).
Create `tests/eval/__init__.py` (empty).
Create `tests/eval/alignment/__init__.py` (empty).

Create `eval/alignment/types.py`:

```python
"""Dataclasses used across the alignment eval harness."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LabeledLine:
    """A single narration line from the Amazon UGC brief with ground-truth clips."""
    line_index: int
    narration: str
    acceptable_asset_ids: list[int]
    notes: str = ""


@dataclass
class RetrievalMetrics:
    """Aggregate recall metrics over a labeled set."""
    recall_at_1: float
    recall_at_5: float
    recall_at_12: float
    per_line_hits: dict[int, int]  # line_index -> rank of first hit (0 if none in top-12)
    n_lines: int


@dataclass
class LineGrade:
    """Per-line grade from the Layer 2 vision grader."""
    line_index: int
    narration: str
    on_screen_asset_id: int | None
    timestamp_sec: float
    semantic_score: int  # 0..100
    action_score: int    # 0..100
    beat_score: int      # 0..100
    overall: int         # 0..100, weighted per rubric
    reasoning: str


@dataclass
class AlignmentReport:
    """Full alignment report from Layer 2 over a finished ad."""
    per_line: list[LineGrade]
    overall: float
    semantic_avg: float
    action_avg: float
    beat_avg: float
    worst_moments: list[tuple[float, str]]  # (timestamp_sec, reason)
    variant_name: str
    output_path: str
    metadata: dict = field(default_factory=dict)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/eval/alignment/test_types.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Add anthropic dependency and gitignore the cache**

Edit `pyproject.toml` — add under `[tool.poetry.dependencies]` in the dev/runtime list:

```toml
anthropic = "^0.40.0"
```

Run: `poetry lock --no-update && poetry install`
Expected: new anthropic package installed.

Edit `.gitignore` and append:

```
eval/alignment/cache/
```

Create the cache directory: `mkdir -p eval/alignment/cache`

- [ ] **Step 6: Commit**

```bash
git add eval/__init__.py eval/alignment/__init__.py eval/alignment/types.py \
        tests/eval/__init__.py tests/eval/alignment/__init__.py \
        tests/eval/alignment/test_types.py \
        pyproject.toml poetry.lock .gitignore
git commit -m "feat(eval): scaffold alignment eval harness dataclasses"
```

---

## Task 2: Author the Amazon UGC brief + labeled set

**Files:**
- Create: `eval/alignment/amazon_ugc_brief.yaml`
- Create: `eval/alignment/labeled_set.yaml`
- Create: `tests/eval/alignment/test_labeled_set_loads.py`

This task has a **manual component**: you must watch `assets/938_Amazon_UGC__A1_Video_MS_OP_Meta_9x16.mp4` and transcribe its narration into ~5 segments × ~3 lines, then open the Streamlit asset-search page and find 2–3 acceptable asset_ids per line. The YAML structures below are the target format. The asset_ids in the example are illustrative — replace them with real IDs from your database before committing.

- [ ] **Step 1: Transcribe the reference ad**

Open `assets/938_Amazon_UGC__A1_Video_MS_OP_Meta_9x16.mp4` in any player. Write a verbatim transcription of the narration, splitting into segments at natural pauses. Target 5 segments, ~3 short narration lines each, ~15 total lines.

- [ ] **Step 2: Create the brief YAML**

Create `eval/alignment/amazon_ugc_brief.yaml` in the shape the existing `BriefProcessor.CreativeBrief` accepts. Use the real transcription from Step 1 in `hook_text`, `body_text`, `cta_text`:

```yaml
# Creative brief used for alignment harness baseline.
# Mirrors CreativeBrief fields from src/pipeline/brief_processor.py
product_name: "Findies"
hook_text: "<paste hook transcription here>"
body_text: "<paste body transcription here>"
cta_text: "<paste CTA transcription here>"
voice_id: "<existing voice id used for Amazon UGC test>"
duration_target: 32
style_consistency: 0.3
platform: "meta"
```

- [ ] **Step 3: Find 2–3 acceptable asset_ids per narration line**

For each narration line from the transcription, query the library via the existing Streamlit asset-search page (`streamlit run src/ui/app.py` → Library Search). Search using your own judgment ("what clip should be on screen for *this line*"). Record 2–3 asset IDs that a human would accept.

- [ ] **Step 4: Create the labeled set YAML**

Create `eval/alignment/labeled_set.yaml`:

```yaml
# Ground-truth labels for retrieval recall measurement.
# Generated manually on 2026-04-13 against the Amazon UGC reference.
labeled_lines:
  - line_index: 0
    narration: "<verbatim line 0>"
    acceptable_asset_ids: [123, 456, 789]  # replace with real IDs
    notes: "hook; expects hand + phone"
  - line_index: 1
    narration: "<verbatim line 1>"
    acceptable_asset_ids: [234, 567]
    notes: ""
  # ... target: 15 lines total
```

- [ ] **Step 5: Write the loader test**

Create `tests/eval/alignment/test_labeled_set_loads.py`:

```python
"""Sanity check that the labeled set YAML loads and has the expected shape."""
from pathlib import Path

import yaml

from eval.alignment.types import LabeledLine

LABELED_SET_PATH = Path("eval/alignment/labeled_set.yaml")


def _load_labeled_set() -> list[LabeledLine]:
    data = yaml.safe_load(LABELED_SET_PATH.read_text())
    return [LabeledLine(**entry) for entry in data["labeled_lines"]]


def test_labeled_set_has_at_least_ten_lines():
    lines = _load_labeled_set()
    assert len(lines) >= 10, f"expected >=10 lines, got {len(lines)}"


def test_every_line_has_at_least_two_acceptable_assets():
    lines = _load_labeled_set()
    for line in lines:
        assert len(line.acceptable_asset_ids) >= 2, (
            f"line {line.line_index} has <2 acceptable assets"
        )


def test_line_indices_are_sequential():
    lines = _load_labeled_set()
    for i, line in enumerate(lines):
        assert line.line_index == i, (
            f"expected line_index {i}, got {line.line_index}"
        )
```

- [ ] **Step 6: Run the loader test**

Run: `pytest tests/eval/alignment/test_labeled_set_loads.py -v`
Expected: PASS once the YAML has ≥10 lines with ≥2 acceptable assets each.

If it fails because your labeled set only has 10 lines and you targeted 15, that is fine — 10 is the floor. If it fails because an `acceptable_asset_ids` list has 1 entry, add another by hand.

- [ ] **Step 7: Commit**

```bash
git add eval/alignment/amazon_ugc_brief.yaml \
        eval/alignment/labeled_set.yaml \
        tests/eval/alignment/test_labeled_set_loads.py
git commit -m "feat(eval): add Amazon UGC brief and hand-labeled alignment set"
```

---

## Task 3: Layer 1 — retrieval recall metrics

**Files:**
- Create: `eval/alignment/layer1_retrieval.py`
- Create: `tests/eval/alignment/test_layer1_retrieval.py`

`layer1_retrieval.py` takes a labeled set and a retrieval callable `(query_text) -> list[asset_id]` and computes recall@1, @5, @12. The callable is injected so tests don't need a live DB and so the runner can swap in variants later.

- [ ] **Step 1: Write the failing test**

Create `tests/eval/alignment/test_layer1_retrieval.py`:

```python
"""Tests for Layer 1 retrieval recall computation."""
from eval.alignment.layer1_retrieval import compute_retrieval_metrics
from eval.alignment.types import LabeledLine


def _fake_retrieval(fixture: dict[str, list[int]]):
    """Return a callable that looks up retrieval results from a fixture."""
    def _call(query: str) -> list[int]:
        return fixture.get(query, [])
    return _call


class TestComputeRetrievalMetrics:
    def test_perfect_recall(self):
        labeled = [
            LabeledLine(0, "phone in hand", [1, 2]),
            LabeledLine(1, "unboxing",       [3]),
        ]
        retrieval = _fake_retrieval({
            "phone in hand": [1, 99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89],
            "unboxing":      [3, 88, 87, 86, 85, 84, 83, 82, 81, 80, 79, 78],
        })
        m = compute_retrieval_metrics(labeled, retrieval, k_list=(1, 5, 12))
        assert m.recall_at_1 == 1.0
        assert m.recall_at_5 == 1.0
        assert m.recall_at_12 == 1.0
        assert m.n_lines == 2

    def test_partial_recall(self):
        labeled = [
            LabeledLine(0, "a", [1]),
            LabeledLine(1, "b", [2]),
            LabeledLine(2, "c", [3]),
        ]
        retrieval = _fake_retrieval({
            "a": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # hit at rank 1
            "b": [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0],   # hit at rank 5
            "c": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # miss
        })
        m = compute_retrieval_metrics(labeled, retrieval, k_list=(1, 5, 12))
        assert m.recall_at_1 == 1 / 3
        assert m.recall_at_5 == 2 / 3
        assert m.recall_at_12 == 2 / 3

    def test_per_line_hits_record_first_hit_rank(self):
        labeled = [
            LabeledLine(0, "a", [7, 8]),
            LabeledLine(1, "b", [9]),
        ]
        retrieval = _fake_retrieval({
            "a": [0, 0, 8, 7, 0, 0, 0, 0, 0, 0, 0, 0],   # 8 appears at rank 3
            "b": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # miss
        })
        m = compute_retrieval_metrics(labeled, retrieval, k_list=(1, 5, 12))
        assert m.per_line_hits[0] == 3   # first hit rank (1-indexed)
        assert m.per_line_hits[1] == 0   # 0 means miss
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/eval/alignment/test_layer1_retrieval.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'eval.alignment.layer1_retrieval'`.

- [ ] **Step 3: Implement `layer1_retrieval.py`**

Create `eval/alignment/layer1_retrieval.py`:

```python
"""Layer 1 — retrieval recall metrics against a hand-labeled set."""
from __future__ import annotations

from collections.abc import Callable

from eval.alignment.types import LabeledLine, RetrievalMetrics

RetrievalFn = Callable[[str], list[int]]


def _first_hit_rank(ranked: list[int], acceptable: set[int]) -> int:
    """Return 1-indexed rank of the first acceptable asset, or 0 if none found."""
    for rank, asset_id in enumerate(ranked, start=1):
        if asset_id in acceptable:
            return rank
    return 0


def compute_retrieval_metrics(
    labeled: list[LabeledLine],
    retrieval_fn: RetrievalFn,
    k_list: tuple[int, ...] = (1, 5, 12),
) -> RetrievalMetrics:
    """Compute recall@K for each K in k_list over the labeled set.

    Recall@K = fraction of labeled lines where at least one acceptable asset
    appears in the top-K results of retrieval_fn(line.narration).
    """
    if not labeled:
        raise ValueError("labeled set is empty")

    per_line_hits: dict[int, int] = {}
    hits_at: dict[int, int] = dict.fromkeys(k_list, 0)

    for line in labeled:
        ranked = retrieval_fn(line.narration)
        acceptable = set(line.acceptable_asset_ids)
        rank = _first_hit_rank(ranked, acceptable)
        per_line_hits[line.line_index] = rank
        for k in k_list:
            if 1 <= rank <= k:
                hits_at[k] += 1

    n = len(labeled)
    return RetrievalMetrics(
        recall_at_1=hits_at.get(1, 0) / n,
        recall_at_5=hits_at.get(5, 0) / n,
        recall_at_12=hits_at.get(12, 0) / n,
        per_line_hits=per_line_hits,
        n_lines=n,
    )


def make_live_retrieval_fn(database, embedding_service, limit: int = 12) -> RetrievalFn:
    """Build a RetrievalFn that hits the real database via SigLIP text search.

    Uses existing `Database.search_by_text` (see src/assets/database.py).
    """
    def _call(query: str) -> list[int]:
        results = database.search_by_text(
            text=query,
            embedding_service=embedding_service,
            limit=limit,
        )
        return [int(r.id) for r in results]
    return _call
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/eval/alignment/test_layer1_retrieval.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add eval/alignment/layer1_retrieval.py \
        tests/eval/alignment/test_layer1_retrieval.py
git commit -m "feat(eval): add Layer 1 retrieval recall metrics"
```

---

## Task 4: Vision client with disk cache

**Files:**
- Create: `eval/alignment/vision_client.py`
- Create: `tests/eval/alignment/test_vision_client.py`

`vision_client.py` is the only module that touches the Anthropic network. It exposes a `VisionClient` class with a single method `judge(system_prompt, user_text, image_paths) -> dict`. Responses are cached to `eval/alignment/cache/` keyed on a SHA256 hash of the full request, so re-running the harness during development is free after the first call.

- [ ] **Step 1: Write the failing test**

Create `tests/eval/alignment/test_vision_client.py`:

```python
"""Tests for the vision client with disk cache."""
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from eval.alignment.vision_client import VisionClient


@pytest.fixture
def tmp_cache(tmp_path) -> Path:
    d = tmp_path / "cache"
    d.mkdir()
    return d


@pytest.fixture
def fake_image(tmp_path) -> Path:
    p = tmp_path / "frame.jpg"
    p.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-bytes")
    return p


def _mock_anthropic_client(response_json: dict) -> MagicMock:
    """Build a mock that mimics anthropic.Anthropic().messages.create return value."""
    client = MagicMock()
    message = MagicMock()
    content_block = MagicMock()
    content_block.text = json.dumps(response_json)
    message.content = [content_block]
    message.usage = MagicMock(input_tokens=100, output_tokens=50)
    client.messages.create.return_value = message
    return client


class TestVisionClient:
    def test_cache_hit_skips_network(self, tmp_cache, fake_image):
        mock = _mock_anthropic_client({"score": 85})
        client = VisionClient(
            anthropic_client=mock,
            cache_dir=tmp_cache,
            model="claude-sonnet-4-6",
        )

        # First call: network hit.
        result1 = client.judge("sys", "user", [fake_image])
        assert result1 == {"score": 85}
        assert mock.messages.create.call_count == 1

        # Second identical call: cache hit, no new network call.
        result2 = client.judge("sys", "user", [fake_image])
        assert result2 == {"score": 85}
        assert mock.messages.create.call_count == 1

    def test_cache_miss_on_different_prompt(self, tmp_cache, fake_image):
        mock = _mock_anthropic_client({"score": 85})
        client = VisionClient(
            anthropic_client=mock,
            cache_dir=tmp_cache,
            model="claude-sonnet-4-6",
        )
        client.judge("sys-a", "user", [fake_image])
        client.judge("sys-b", "user", [fake_image])
        assert mock.messages.create.call_count == 2

    def test_parses_json_from_response(self, tmp_cache, fake_image):
        mock = _mock_anthropic_client({"nested": {"value": 42}})
        client = VisionClient(
            anthropic_client=mock,
            cache_dir=tmp_cache,
            model="claude-sonnet-4-6",
        )
        result = client.judge("sys", "user", [fake_image])
        assert result == {"nested": {"value": 42}}

    def test_raises_on_invalid_json(self, tmp_cache, fake_image):
        client_mock = _mock_anthropic_client({})
        # Override to return non-JSON text.
        client_mock.messages.create.return_value.content[0].text = "not json at all"
        client = VisionClient(
            anthropic_client=client_mock,
            cache_dir=tmp_cache,
            model="claude-sonnet-4-6",
        )
        with pytest.raises(ValueError, match="No JSON object"):
            client.judge("sys", "user", [fake_image])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/eval/alignment/test_vision_client.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'eval.alignment.vision_client'`.

- [ ] **Step 3: Implement `vision_client.py`**

Create `eval/alignment/vision_client.py`:

```python
"""Anthropic vision client with disk-cached JSON responses.

Reuses the lenient JSON parser from src/pipeline/llm_provider.py so responses
that wrap JSON in extra text are still parsed.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.pipeline.llm_provider import _parse_json_lenient

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_MAX_TOKENS = 2048


@dataclass
class VisionCost:
    input_tokens: int
    output_tokens: int
    usd: float


class VisionClient:
    """Claude vision wrapper with disk cache for reproducible eval runs."""

    # Anthropic Sonnet 4.6 pricing as of 2026-04; update if billing changes.
    INPUT_COST_PER_M = 3.0
    OUTPUT_COST_PER_M = 15.0

    def __init__(
        self,
        anthropic_client,
        cache_dir: Path,
        model: str = DEFAULT_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self._client = anthropic_client
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = model
        self._max_tokens = max_tokens
        self._last_cost: VisionCost | None = None

    @property
    def last_cost(self) -> VisionCost | None:
        return self._last_cost

    def judge(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: list[Path],
    ) -> dict[str, Any]:
        """Send a vision request and parse JSON. Caches by full-request hash."""
        cache_key = self._hash_request(system_prompt, user_text, image_paths)
        cache_file = self._cache_dir / f"{cache_key}.json"

        if cache_file.exists():
            logger.info("vision cache hit: %s", cache_key[:12])
            cached = json.loads(cache_file.read_text())
            self._last_cost = VisionCost(0, 0, 0.0)
            return cached["parsed"]

        content_blocks: list[dict] = [{"type": "text", "text": user_text}]
        for img_path in image_paths:
            img_bytes = Path(img_path).read_bytes()
            content_blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.b64encode(img_bytes).decode("ascii"),
                },
            })

        message = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": content_blocks}],
        )

        raw_text = message.content[0].text
        parsed = _parse_json_lenient(raw_text)

        usage = getattr(message, "usage", None)
        in_toks = getattr(usage, "input_tokens", 0) if usage else 0
        out_toks = getattr(usage, "output_tokens", 0) if usage else 0
        usd = (
            in_toks / 1_000_000 * self.INPUT_COST_PER_M
            + out_toks / 1_000_000 * self.OUTPUT_COST_PER_M
        )
        self._last_cost = VisionCost(in_toks, out_toks, usd)

        cache_file.write_text(json.dumps({
            "raw": raw_text,
            "parsed": parsed,
            "cost": {"input_tokens": in_toks, "output_tokens": out_toks, "usd": usd},
        }))
        return parsed

    def _hash_request(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: list[Path],
    ) -> str:
        h = hashlib.sha256()
        h.update(self._model.encode())
        h.update(b"\0")
        h.update(system_prompt.encode())
        h.update(b"\0")
        h.update(user_text.encode())
        h.update(b"\0")
        for p in image_paths:
            h.update(Path(p).read_bytes())
            h.update(b"\0")
        return h.hexdigest()
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/eval/alignment/test_vision_client.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add eval/alignment/vision_client.py \
        tests/eval/alignment/test_vision_client.py
git commit -m "feat(eval): add Anthropic vision client with disk cache"
```

---

## Task 5: Layer 2 — end-to-end vision grader

**Files:**
- Create: `eval/alignment/layer2_grader.py`
- Create: `tests/eval/alignment/test_layer2_grader.py`

The grader takes a finished ad (mp4 + voiceover segment timings + asset-id-on-screen timeline) and asks the `VisionClient` to score each narration line. For each line, it extracts one frame from the output mp4 at the line's midpoint via ffmpeg, sends the frame + narration + rubric to Claude, and parses the JSON response into a `LineGrade`.

The voiceover timeline (which narration line is active at each second, and which asset is on screen) is computed from the `SelectionResult` + `word_timestamps` produced by the existing pipeline. The grader does not run the pipeline itself — it takes those artifacts as inputs.

- [ ] **Step 1: Write the failing test**

Create `tests/eval/alignment/test_layer2_grader.py`:

```python
"""Tests for the Layer 2 vision grader."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from eval.alignment.layer2_grader import (
    LineOnScreen,
    grade_ad,
    _extract_frame,
)
from eval.alignment.types import AlignmentReport


@pytest.fixture
def sample_mp4(tmp_path) -> Path:
    """Produce a tiny 2-second red mp4 via ffmpeg lavfi."""
    import subprocess
    out = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=red:s=128x128:d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(out),
        ],
        check=True, capture_output=True,
    )
    return out


class TestExtractFrame:
    def test_writes_jpeg(self, sample_mp4, tmp_path):
        frame = _extract_frame(sample_mp4, timestamp_sec=1.0, out_dir=tmp_path)
        assert frame.exists()
        assert frame.suffix == ".jpg"
        assert frame.stat().st_size > 0


class TestGradeAd:
    def test_grades_each_line(self, sample_mp4, tmp_path):
        lines = [
            LineOnScreen(
                line_index=0,
                narration="hook line",
                timestamp_sec=0.5,
                on_screen_asset_id=42,
            ),
            LineOnScreen(
                line_index=1,
                narration="body line",
                timestamp_sec=1.5,
                on_screen_asset_id=43,
            ),
        ]

        fake_vision = MagicMock()
        fake_vision.judge.side_effect = [
            {
                "semantic_score": 80, "action_score": 70, "beat_score": 90,
                "overall": 80, "reasoning": "ok",
            },
            {
                "semantic_score": 40, "action_score": 30, "beat_score": 50,
                "overall": 40, "reasoning": "weak",
            },
        ]

        report = grade_ad(
            output_path=sample_mp4,
            lines=lines,
            vision_client=fake_vision,
            variant_name="baseline",
            frame_dir=tmp_path / "frames",
        )

        assert isinstance(report, AlignmentReport)
        assert len(report.per_line) == 2
        assert report.per_line[0].overall == 80
        assert report.per_line[1].overall == 40
        assert report.overall == pytest.approx(60.0)
        assert report.variant_name == "baseline"
        assert fake_vision.judge.call_count == 2

    def test_worst_moments_populated(self, sample_mp4, tmp_path):
        lines = [
            LineOnScreen(0, "a", 0.5, 1),
            LineOnScreen(1, "b", 1.0, 2),
            LineOnScreen(2, "c", 1.5, 3),
        ]
        fake_vision = MagicMock()
        fake_vision.judge.side_effect = [
            {"semantic_score": 90, "action_score": 90, "beat_score": 90,
             "overall": 90, "reasoning": "great"},
            {"semantic_score": 30, "action_score": 40, "beat_score": 50,
             "overall": 40, "reasoning": "mismatch"},
            {"semantic_score": 80, "action_score": 80, "beat_score": 80,
             "overall": 80, "reasoning": "fine"},
        ]
        report = grade_ad(
            output_path=sample_mp4,
            lines=lines,
            vision_client=fake_vision,
            variant_name="baseline",
            frame_dir=tmp_path / "frames",
        )
        # Line 1 is the worst (overall 40); it should appear in worst_moments.
        assert len(report.worst_moments) >= 1
        assert report.worst_moments[0][1]  # reason string not empty
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/eval/alignment/test_layer2_grader.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement `layer2_grader.py`**

Create `eval/alignment/layer2_grader.py`:

```python
"""Layer 2 — end-to-end vision grader over a finished ad video."""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from eval.alignment.types import AlignmentReport, LineGrade
from eval.alignment.vision_client import VisionClient

logger = logging.getLogger(__name__)


@dataclass
class LineOnScreen:
    """A narration line together with the asset_id that is on screen while it plays."""
    line_index: int
    narration: str
    timestamp_sec: float        # midpoint of the line in the output video
    on_screen_asset_id: int | None


GRADER_SYSTEM_PROMPT = """You are an impartial grader judging alignment between a
narration line and what is on screen at that moment in a finished ad.

Score each on 0..100:
- semantic_score: does the clip depict what the narration talks about?
- action_score: does the clip show the right action/motion?
- beat_score: does the clip feel timed to this line (vs arriving late or wrong)?
- overall: your weighted judgment (semantic 40%, action 30%, beat 20%, aesthetic 10%).

Penalize harshly when the subject is wrong or when a motion-critical line shows
a static frame. Be stingy with high scores — 90+ means "clearly the right clip,
I would ship this." 60 means "acceptable but not great." Below 50 is a failure.

Return STRICT JSON only, no prose outside it:
{
  "semantic_score": 0-100,
  "action_score":   0-100,
  "beat_score":     0-100,
  "overall":        0-100,
  "reasoning":      "one short sentence"
}
""".strip()


def _extract_frame(video_path: Path, timestamp_sec: float, out_dir: Path) -> Path:
    """Extract a single JPEG frame at timestamp_sec into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"frame_{timestamp_sec:.3f}.jpg"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{timestamp_sec:.3f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "3",
            str(out),
        ],
        check=True, capture_output=True,
    )
    return out


def _grade_line(
    line: LineOnScreen,
    frame_path: Path,
    vision_client: VisionClient,
) -> LineGrade:
    user_text = (
        f"Narration line: \"{line.narration}\"\n"
        f"Look at the attached frame. Score the alignment per the rubric."
    )
    parsed = vision_client.judge(
        system_prompt=GRADER_SYSTEM_PROMPT,
        user_text=user_text,
        image_paths=[frame_path],
    )
    return LineGrade(
        line_index=line.line_index,
        narration=line.narration,
        on_screen_asset_id=line.on_screen_asset_id,
        timestamp_sec=line.timestamp_sec,
        semantic_score=int(parsed["semantic_score"]),
        action_score=int(parsed["action_score"]),
        beat_score=int(parsed["beat_score"]),
        overall=int(parsed["overall"]),
        reasoning=str(parsed.get("reasoning", "")),
    )


def grade_ad(
    output_path: Path,
    lines: list[LineOnScreen],
    vision_client: VisionClient,
    variant_name: str,
    frame_dir: Path,
) -> AlignmentReport:
    """Grade a finished ad end-to-end against its narration timeline."""
    if not lines:
        raise ValueError("no narration lines provided")

    grades: list[LineGrade] = []
    for line in lines:
        frame = _extract_frame(output_path, line.timestamp_sec, frame_dir)
        grade = _grade_line(line, frame, vision_client)
        grades.append(grade)

    n = len(grades)
    semantic_avg = sum(g.semantic_score for g in grades) / n
    action_avg = sum(g.action_score for g in grades) / n
    beat_avg = sum(g.beat_score for g in grades) / n
    overall = sum(g.overall for g in grades) / n

    worst_moments: list[tuple[float, str]] = []
    for g in sorted(grades, key=lambda g: g.overall)[:3]:
        if g.overall < 60:
            worst_moments.append(
                (g.timestamp_sec, f"line {g.line_index}: {g.reasoning}")
            )

    return AlignmentReport(
        per_line=grades,
        overall=overall,
        semantic_avg=semantic_avg,
        action_avg=action_avg,
        beat_avg=beat_avg,
        worst_moments=worst_moments,
        variant_name=variant_name,
        output_path=str(output_path),
    )
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/eval/alignment/test_layer2_grader.py -v`
Expected: PASS (3 tests). Requires ffmpeg on PATH.

- [ ] **Step 5: Commit**

```bash
git add eval/alignment/layer2_grader.py \
        tests/eval/alignment/test_layer2_grader.py
git commit -m "feat(eval): add Layer 2 end-to-end vision grader"
```

---

## Task 6: Layer 4 — reference comparison helper

**Files:**
- Create: `eval/alignment/layer4_reference.py`
- Create: `tests/eval/alignment/test_layer4_reference.py`

Layer 4 is a thin helper that records a side-by-side comparison between a generated ad and `assets/938_Amazon_UGC__A1_Video_MS_OP_Meta_9x16.mp4`. It does NOT attempt an automated verdict on "same league" — that requires human eyes. The helper's job is to produce the artifacts a human needs: a side-by-side mp4 via ffmpeg hstack, and a markdown comparison stub the user fills in.

- [ ] **Step 1: Write the failing test**

Create `tests/eval/alignment/test_layer4_reference.py`:

```python
"""Tests for Layer 4 reference comparison helper."""
import subprocess
from pathlib import Path

import pytest

from eval.alignment.layer4_reference import build_reference_comparison


@pytest.fixture
def fake_ad(tmp_path) -> Path:
    out = tmp_path / "ad.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=blue:s=128x256:d=2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
        check=True, capture_output=True,
    )
    return out


@pytest.fixture
def fake_reference(tmp_path) -> Path:
    out = tmp_path / "reference.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=128x256:d=2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
        check=True, capture_output=True,
    )
    return out


def test_builds_side_by_side_and_markdown(fake_ad, fake_reference, tmp_path):
    out_dir = tmp_path / "comparison"
    result = build_reference_comparison(
        generated=fake_ad,
        reference=fake_reference,
        out_dir=out_dir,
        variant_name="baseline",
    )
    assert result["side_by_side"].exists()
    assert result["side_by_side"].suffix == ".mp4"
    assert result["markdown"].exists()
    content = result["markdown"].read_text()
    assert "baseline" in content
    assert "Same league?" in content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/eval/alignment/test_layer4_reference.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement `layer4_reference.py`**

Create `eval/alignment/layer4_reference.py`:

```python
"""Layer 4 — reference comparison against Amazon UGC reference."""
from __future__ import annotations

import subprocess
from pathlib import Path


def build_reference_comparison(
    generated: Path,
    reference: Path,
    out_dir: Path,
    variant_name: str,
) -> dict[str, Path]:
    """Produce a side-by-side mp4 and a markdown stub for human judgment."""
    out_dir.mkdir(parents=True, exist_ok=True)
    side_by_side = out_dir / f"{variant_name}_vs_reference.mp4"

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(generated),
            "-i", str(reference),
            "-filter_complex",
            "[0:v]scale=540:960,setsar=1[a];"
            "[1:v]scale=540:960,setsar=1[b];"
            "[a][b]hstack=inputs=2[v]",
            "-map", "[v]",
            "-map", "0:a?",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(side_by_side),
        ],
        check=True, capture_output=True,
    )

    markdown = out_dir / f"{variant_name}_vs_reference.md"
    markdown.write_text(
        f"# Reference comparison — {variant_name}\n\n"
        f"- Generated: `{generated}`\n"
        f"- Reference: `{reference}`\n"
        f"- Side-by-side: `{side_by_side.name}`\n\n"
        "## Human review\n\n"
        "- Same league? ( ) yes / ( ) no\n"
        "- Semantic alignment (A > B / tie / B > A):\n"
        "- Motion/action (A > B / tie / B > A):\n"
        "- Beat/timing (A > B / tie / B > A):\n\n"
        "### Notes\n\n"
    )
    return {"side_by_side": side_by_side, "markdown": markdown}
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/eval/alignment/test_layer4_reference.py -v`
Expected: PASS. Requires ffmpeg.

- [ ] **Step 5: Commit**

```bash
git add eval/alignment/layer4_reference.py \
        tests/eval/alignment/test_layer4_reference.py
git commit -m "feat(eval): add Layer 4 reference comparison helper"
```

---

## Task 7: Runner + CLI

**Files:**
- Create: `eval/alignment/runner.py`
- Create: `scripts/eval_alignment.py`
- Create: `tests/eval/alignment/test_runner.py`

`runner.py` glues the layers into a single `run_baseline()` function that:
1. Loads the brief + labeled set.
2. Builds a live retrieval callable via `make_live_retrieval_fn`.
3. Runs Layer 1.
4. Runs the existing pipeline end-to-end to produce a baseline output mp4 (this uses current production code unchanged).
5. Extracts `LineOnScreen` timeline from the pipeline's `SelectionResult` + `word_timestamps`.
6. Runs Layer 2.
7. Runs Layer 4.
8. Writes a JSON+markdown report under `reports/<timestamp>/`.

`scripts/eval_alignment.py` is a ~30-line argparse wrapper.

The runner has one tricky part: turning the pipeline's per-segment asset list into `LineOnScreen` entries per narration *line*. Strategy: use `word_timestamps` (from existing `VoiceoverResult`) to find each sentence's midpoint, walk the segment's clip timeline, and pick whichever clip is on screen at that instant.

- [ ] **Step 1: Write the failing test for timeline extraction**

Create `tests/eval/alignment/test_runner.py`:

```python
"""Tests for the runner's timeline extraction helpers."""
from eval.alignment.runner import (
    build_line_on_screen_timeline,
    _split_narration_into_lines,
)
from eval.alignment.layer2_grader import LineOnScreen


class TestSplitNarrationIntoLines:
    def test_splits_on_sentence_endings(self):
        text = "Tired of scrolling? Findies helps. Try it today."
        lines = _split_narration_into_lines(text)
        assert len(lines) == 3
        assert lines[0].startswith("Tired")
        assert lines[1].startswith("Findies")
        assert lines[2].startswith("Try")

    def test_handles_no_terminal_punctuation(self):
        text = "one line only"
        lines = _split_narration_into_lines(text)
        assert lines == ["one line only"]


class TestBuildLineOnScreenTimeline:
    def test_maps_lines_to_on_screen_clip(self):
        # Segment has two clips on screen consecutively: asset 1 from 0..2s, asset 2 from 2..4s.
        # Narration: "Hi there. Bye now." => line 0 mid ~0.5s, line 1 mid ~3.0s.
        segment_clip_intervals = [
            (0.0, 2.0, 1),   # (start_sec, end_sec, asset_id)
            (2.0, 4.0, 2),
        ]
        narration = "Hi there. Bye now."
        segment_start_sec = 0.0
        segment_end_sec = 4.0

        lines = build_line_on_screen_timeline(
            narration=narration,
            segment_start_sec=segment_start_sec,
            segment_end_sec=segment_end_sec,
            clip_intervals=segment_clip_intervals,
            starting_line_index=0,
        )
        assert len(lines) == 2
        assert isinstance(lines[0], LineOnScreen)
        assert lines[0].on_screen_asset_id == 1
        assert lines[1].on_screen_asset_id == 2
        assert 0 < lines[0].timestamp_sec < 2
        assert 2 < lines[1].timestamp_sec < 4

    def test_assigns_sequential_indices(self):
        clip_intervals = [(0.0, 6.0, 99)]
        lines = build_line_on_screen_timeline(
            narration="A. B. C.",
            segment_start_sec=0.0,
            segment_end_sec=6.0,
            clip_intervals=clip_intervals,
            starting_line_index=10,
        )
        assert [l.line_index for l in lines] == [10, 11, 12]
        assert all(l.on_screen_asset_id == 99 for l in lines)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/eval/alignment/test_runner.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement `runner.py`**

Create `eval/alignment/runner.py`:

```python
"""Harness runner for Phase 0 — glues layers 1, 2, and 4 into a single baseline run."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yaml

from eval.alignment.layer1_retrieval import (
    compute_retrieval_metrics,
    make_live_retrieval_fn,
)
from eval.alignment.layer2_grader import LineOnScreen, grade_ad
from eval.alignment.layer4_reference import build_reference_comparison
from eval.alignment.types import LabeledLine
from eval.alignment.vision_client import VisionClient

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_narration_into_lines(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
    return parts or [text.strip()]


def build_line_on_screen_timeline(
    narration: str,
    segment_start_sec: float,
    segment_end_sec: float,
    clip_intervals: list[tuple[float, float, int]],
    starting_line_index: int,
) -> list[LineOnScreen]:
    """Split narration into sentences and map each sentence's midpoint to a clip.

    clip_intervals: sorted (start_sec, end_sec, asset_id) tuples covering the
    full segment [segment_start_sec, segment_end_sec].
    """
    lines = _split_narration_into_lines(narration)
    if not lines:
        return []

    seg_duration = segment_end_sec - segment_start_sec
    if seg_duration <= 0:
        raise ValueError("segment_end_sec must be > segment_start_sec")

    # Distribute lines evenly across the segment by character length so longer
    # lines occupy more time.
    total_chars = sum(len(l) for l in lines) or 1
    cursor = segment_start_sec
    out: list[LineOnScreen] = []
    for i, line_text in enumerate(lines):
        frac = len(line_text) / total_chars
        line_dur = seg_duration * frac
        midpoint = cursor + line_dur / 2
        cursor += line_dur

        on_screen: int | None = None
        for start, end, asset_id in clip_intervals:
            if start <= midpoint < end:
                on_screen = asset_id
                break
        if on_screen is None and clip_intervals:
            on_screen = clip_intervals[-1][2]

        out.append(LineOnScreen(
            line_index=starting_line_index + i,
            narration=line_text,
            timestamp_sec=midpoint,
            on_screen_asset_id=on_screen,
        ))
    return out


def _load_labeled_set(path: Path) -> list[LabeledLine]:
    data = yaml.safe_load(path.read_text())
    return [LabeledLine(**entry) for entry in data["labeled_lines"]]


def run_baseline(
    brief_path: Path,
    labeled_set_path: Path,
    reference_path: Path,
    out_dir: Path,
    *,
    database,
    embedding_service,
    pipeline_runner,
    vision_client: VisionClient,
) -> dict:
    """Execute Phase 0 baseline: Layer 1 + generate ad + Layer 2 + Layer 4.

    `pipeline_runner` is a callable that takes the brief dict and returns a
    dict with keys:
      - output_path: Path to the generated mp4
      - segment_timelines: list of dicts, one per segment, each with
        narration_text, start_sec, end_sec, clip_intervals.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().isoformat(timespec="seconds")

    # --- Layer 1 ---
    labeled = _load_labeled_set(labeled_set_path)
    retrieval_fn = make_live_retrieval_fn(database, embedding_service, limit=12)
    retrieval_metrics = compute_retrieval_metrics(labeled, retrieval_fn)
    logger.info("Layer 1: recall@1=%.2f recall@5=%.2f recall@12=%.2f",
                retrieval_metrics.recall_at_1,
                retrieval_metrics.recall_at_5,
                retrieval_metrics.recall_at_12)

    # --- Generate baseline ad via current pipeline ---
    brief_dict = yaml.safe_load(Path(brief_path).read_text())
    pipeline_result = pipeline_runner(brief_dict)
    output_path = Path(pipeline_result["output_path"])

    # --- Build LineOnScreen timeline from pipeline artifacts ---
    timeline: list[LineOnScreen] = []
    cursor_line_idx = 0
    for seg in pipeline_result["segment_timelines"]:
        seg_lines = build_line_on_screen_timeline(
            narration=seg["narration_text"],
            segment_start_sec=seg["start_sec"],
            segment_end_sec=seg["end_sec"],
            clip_intervals=seg["clip_intervals"],
            starting_line_index=cursor_line_idx,
        )
        timeline.extend(seg_lines)
        cursor_line_idx += len(seg_lines)

    # --- Layer 2 ---
    alignment_report = grade_ad(
        output_path=output_path,
        lines=timeline,
        vision_client=vision_client,
        variant_name="baseline",
        frame_dir=out_dir / "frames",
    )
    logger.info("Layer 2: overall=%.1f semantic=%.1f action=%.1f beat=%.1f",
                alignment_report.overall,
                alignment_report.semantic_avg,
                alignment_report.action_avg,
                alignment_report.beat_avg)

    # --- Layer 4 ---
    comparison = build_reference_comparison(
        generated=output_path,
        reference=reference_path,
        out_dir=out_dir / "reference_comparison",
        variant_name="baseline",
    )

    # --- Write report ---
    report_json = {
        "timestamp": timestamp,
        "variant": "baseline",
        "retrieval_metrics": asdict(retrieval_metrics),
        "alignment_report": {
            **asdict(alignment_report),
            "per_line": [asdict(g) for g in alignment_report.per_line],
        },
        "reference_comparison": {
            "side_by_side": str(comparison["side_by_side"]),
            "markdown": str(comparison["markdown"]),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report_json, indent=2))

    (out_dir / "report.md").write_text(
        f"# Baseline alignment report\n\n"
        f"Timestamp: {timestamp}\n\n"
        f"## Layer 1 — retrieval recall\n\n"
        f"- recall@1: {retrieval_metrics.recall_at_1:.2f}\n"
        f"- recall@5: {retrieval_metrics.recall_at_5:.2f}\n"
        f"- recall@12: {retrieval_metrics.recall_at_12:.2f}\n"
        f"- n_lines: {retrieval_metrics.n_lines}\n\n"
        f"## Layer 2 — vision grader\n\n"
        f"- overall: {alignment_report.overall:.1f}\n"
        f"- semantic: {alignment_report.semantic_avg:.1f}\n"
        f"- action: {alignment_report.action_avg:.1f}\n"
        f"- beat: {alignment_report.beat_avg:.1f}\n\n"
        f"### Worst moments\n\n"
        + "\n".join(f"- {t:.1f}s — {r}" for t, r in alignment_report.worst_moments)
        + f"\n\n## Layer 4 — reference comparison\n\n"
        f"- side-by-side: `{comparison['side_by_side']}`\n"
        f"- human markdown: `{comparison['markdown']}`\n"
    )
    return report_json
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/eval/alignment/test_runner.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Add the CLI script**

Create `scripts/eval_alignment.py`:

```python
"""CLI entrypoint for the alignment eval harness."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import anthropic

from eval.alignment.runner import run_baseline
from eval.alignment.vision_client import VisionClient

DEFAULT_BRIEF = Path("eval/alignment/amazon_ugc_brief.yaml")
DEFAULT_LABELED = Path("eval/alignment/labeled_set.yaml")
DEFAULT_REFERENCE = Path("assets/938_Amazon_UGC__A1_Video_MS_OP_Meta_9x16.mp4")
DEFAULT_OUT = Path("reports/baseline-2026-04-13")
DEFAULT_CACHE = Path("eval/alignment/cache")


def _build_pipeline_runner():
    """Return a callable that invokes the current production pipeline.

    This wrapper adapts the existing pipeline (src/pipeline/stage1.py +
    stage2.py) to the dict-in/dict-out contract the runner expects.
    See run_baseline() docstring for the contract.
    """
    from src.pipeline.brief_processor import CreativeBrief
    from src.ui.pipeline_runner import prepare_and_render  # existing production path

    def _run(brief_dict: dict) -> dict:
        brief = CreativeBrief(**brief_dict)
        result = prepare_and_render(brief)   # returns a structure with selection + output path
        segment_timelines = []
        for seg, seg_assets in zip(result.processed_brief.segments, result.selection.segment_assets):
            clip_intervals = []
            cursor = seg.start_sec  # per segment_mapper output
            for clip, dur in zip(seg_assets.assets, seg_assets.clip_durations):
                clip_intervals.append((cursor, cursor + dur, int(clip.id)))
                cursor += dur
            segment_timelines.append({
                "narration_text": seg.segment_text,
                "start_sec":      seg.start_sec,
                "end_sec":        seg.start_sec + seg.duration_sec,
                "clip_intervals": clip_intervals,
            })
        return {
            "output_path": result.output_path,
            "segment_timelines": segment_timelines,
        }
    return _run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run alignment eval harness.")
    parser.add_argument("--brief", type=Path, default=DEFAULT_BRIEF)
    parser.add_argument("--labeled", type=Path, default=DEFAULT_LABELED)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    from src.assets.database import Database
    from src.assets.embeddings import EmbeddingService

    database = Database()
    embedding_service = EmbeddingService()

    anthropic_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    vision_client = VisionClient(
        anthropic_client=anthropic_client,
        cache_dir=args.cache,
    )

    pipeline_runner = _build_pipeline_runner()

    run_baseline(
        brief_path=args.brief,
        labeled_set_path=args.labeled,
        reference_path=args.reference,
        out_dir=args.out,
        database=database,
        embedding_service=embedding_service,
        pipeline_runner=pipeline_runner,
        vision_client=vision_client,
    )


if __name__ == "__main__":
    main()
```

**Note on `_build_pipeline_runner`:** The exact attribute names (`result.output_path`, `result.selection.segment_assets`, `seg.start_sec`, `seg_assets.clip_durations`) must be verified against the current `src/ui/pipeline_runner.py` and `src/pipeline/brief_processor.py` when implementing this step. If any attribute names differ, adapt the wrapper — do NOT change the runner contract. If `clip_durations` is not already exposed, derive it from `clip_trim_specs` when present or from `ffprobe` on each clip file.

- [ ] **Step 6: Commit**

```bash
git add eval/alignment/runner.py \
        scripts/eval_alignment.py \
        tests/eval/alignment/test_runner.py
git commit -m "feat(eval): add harness runner and CLI"
```

---

## Task 8: Run the baseline and commit the numbers

**Files:**
- Create: `reports/baseline-2026-04-13/report.json` (produced by the run)
- Create: `reports/baseline-2026-04-13/report.md` (produced by the run)
- Create: `reports/baseline-2026-04-13/reference_comparison/baseline_vs_reference.md` (produced)
- Create: `reports/baseline-2026-04-13/reference_comparison/baseline_vs_reference.mp4` (produced; commit with git-lfs or exclude)

The point of Task 8 is not writing code — it is executing the harness end-to-end against real infrastructure and committing the results. If something breaks, fix it and re-run.

- [ ] **Step 1: Verify environment**

```bash
echo $ANTHROPIC_API_KEY | head -c 10   # should print first 10 chars of key
poetry run python -c "import anthropic; print(anthropic.__version__)"
poetry run python -c "from src.assets.database import Database; Database()"
```

Expected: API key is set, anthropic imports, database connects.

- [ ] **Step 2: Run the full harness**

```bash
poetry run python scripts/eval_alignment.py \
    --brief eval/alignment/amazon_ugc_brief.yaml \
    --labeled eval/alignment/labeled_set.yaml \
    --reference assets/938_Amazon_UGC__A1_Video_MS_OP_Meta_9x16.mp4 \
    --out reports/baseline-2026-04-13
```

Expected output (on stdout): log lines from the pipeline, then:

```
Layer 1: recall@1=<x.xx> recall@5=<x.xx> recall@12=<x.xx>
Layer 2: overall=<xx.x> semantic=<xx.x> action=<xx.x> beat=<xx.x>
```

And files appear under `reports/baseline-2026-04-13/`.

- [ ] **Step 3: Inspect the report**

```bash
cat reports/baseline-2026-04-13/report.md
```

Review the recall numbers and Layer 2 overall. Note specifically:
- Is `recall@12` ≥ 0.8? If yes, Phase 1 is viable. If < 0.7, flag SigLIP ceiling risk in the Phase 1 plan.
- Which narration lines have the worst Layer 2 overall? Which failure mode dominates?

- [ ] **Step 4: Open the side-by-side and fill the human markdown**

Open `reports/baseline-2026-04-13/reference_comparison/baseline_vs_reference.mp4` in any player and fill in the ratings in `baseline_vs_reference.md` by hand. This is the Layer 4 output.

- [ ] **Step 5: Commit the baseline**

```bash
# Commit the JSON and markdown reports. Side-by-side mp4 is optional — if it's
# >5MB, add to .gitignore instead and mention the local path in the commit message.
git add reports/baseline-2026-04-13/report.json \
        reports/baseline-2026-04-13/report.md \
        reports/baseline-2026-04-13/reference_comparison/baseline_vs_reference.md
git commit -m "eval: record baseline alignment measurement for Amazon UGC brief

Layer 1 recall@1=<x>, recall@12=<x>.
Layer 2 overall=<x>, semantic=<x>, action=<x>, beat=<x>.
Layer 4 human comparison filled in for reference."
```

- [ ] **Step 6: Summarize findings in the Phase 1 prep note**

Append a short section to `docs/superpowers/specs/2026-04-13-voiceover-video-alignment-design.md` under a new heading `## Baseline measurement (2026-04-13)`:

```markdown
## Baseline measurement (2026-04-13)

- Layer 1: recall@1=<x>, recall@5=<x>, recall@12=<x>
- Layer 2: overall=<x>, semantic=<x>, action=<x>, beat=<x>
- Worst moments: <short list>
- Reference comparison (human): <same league? yes/no, which dimensions worse>

Implications for Phase 1:
- <SigLIP recall verdict — is retrieval the bottleneck?>
- <Judge rubric tuning required? e.g., grader was too lenient / too strict>
- <Adjustments to Phase 1 plan thresholds>
```

Commit:

```bash
git add docs/superpowers/specs/2026-04-13-voiceover-video-alignment-design.md
git commit -m "docs: record Phase 0 baseline measurement in alignment spec"
```

Phase 0 is complete when this commit lands. Phase 1 planning can begin.

---

## Self-review notes

Spec coverage check:
- Layer 1 (retrieval recall) — Tasks 2+3 ✓
- Layer 2 (vision grader) — Tasks 4+5 ✓
- Layer 3 (human A/B UI) — **deferred per spec** (Phase 2); not in this plan ✓
- Layer 4 (reference comparison) — Task 6 ✓
- Labeled set (15 lines) — Task 2 ✓
- Baseline run + numbers — Task 8 ✓
- No changes under `src/` — confirmed ✓
- Cut-rhythm untouched — confirmed ✓

Type consistency check: `LineOnScreen`, `LineGrade`, `AlignmentReport`, `LabeledLine`, `RetrievalMetrics` names match across all tasks.

Known risks inherited from spec:
- If the `_build_pipeline_runner` wrapper's attribute names don't match the current `pipeline_runner.py`, Task 7 Step 5 requires adaptation. Call this out during execution if it happens — do not change the runner contract.
- Anthropic SDK major versions change API shape; pin to `^0.40.0` at time of writing and verify `messages.create` signature on first run.
