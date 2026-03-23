# Stage2Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Stage2Pipeline that orchestrates BriefProcessor → AssetSelector → Stage1Pipeline into a single `render(CreativeBrief)` call, plus CLI commands for `generate` and `assets stats`.

**Architecture:** Stage2Pipeline uses composition — it owns BriefProcessor, AssetSelector, and Stage1Pipeline. The `render()` method processes the brief via LLM, selects matching clips from the asset DB, trims them to fit segment durations, builds a RenderBrief, and delegates to Stage1Pipeline for the ffmpeg rendering. A new `Stage2RenderResult` wraps the output with cost tracking and asset traceability.

**Tech Stack:** Python dataclasses, ffmpeg (clip trimming), OpenAI API (brief processing cost tracking), existing pipeline components.

**Spec:** `docs/superpowers/specs/2026-03-23-stage2-pipeline-design.md`

---

### Task 1: BriefProcessor Changes — CreativeBrief fields + processing cost

Add new optional fields to `CreativeBrief` and cost tracking to `ProcessedBrief` / `_call_llm()`.

**Files:**
- Modify: `src/pipeline/brief_processor.py:23-34` (CreativeBrief), `91-101` (ProcessedBrief), `140-158` (_call_llm), `160-186` (process)
- Modify: `tests/test_brief_processor.py`

**Context:**
- `CreativeBrief` is at line 23, has `__post_init__` validation at line 35
- `ProcessedBrief` is at line 91, has `estimated_duration` property
- `_call_llm` at line 140 currently returns `dict` — must change to `tuple[dict, float]`
- `process()` at line 160 calls `self._call_llm(messages)` and uses the return value as `raw`
- The OpenAI `response` object has `response.usage.prompt_tokens` and `response.usage.completion_tokens`
- Existing tests in `tests/test_brief_processor.py` mock `_call_llm` return as `dict` — these must be updated to return `tuple[dict, float]`

- [ ] **Step 1: Write failing tests for new CreativeBrief fields**

```python
# In tests/test_brief_processor.py — add to TestCreativeBriefValidation class

def test_transition_defaults_to_none(self):
    brief = CreativeBrief(
        hook_text="h", body_text="b", cta_text="c",
        creative_direction="d",
    )
    assert brief.transition is None

def test_transition_duration_defaults(self):
    brief = CreativeBrief(
        hook_text="h", body_text="b", cta_text="c",
        creative_direction="d",
    )
    assert brief.transition_duration == 0.5

def test_voice_id_defaults(self):
    brief = CreativeBrief(
        hook_text="h", body_text="b", cta_text="c",
        creative_direction="d",
    )
    assert brief.voice_id == "default"

def test_caption_style_defaults(self):
    brief = CreativeBrief(
        hook_text="h", body_text="b", cta_text="c",
        creative_direction="d",
    )
    assert brief.caption_style == "bold_white"

def test_output_path_defaults(self):
    brief = CreativeBrief(
        hook_text="h", body_text="b", cta_text="c",
        creative_direction="d",
    )
    assert brief.output_path == Path("output/final.mp4")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py::TestCreativeBriefValidation::test_transition_defaults_to_none -v`
Expected: FAIL with `TypeError` (unexpected keyword argument or missing field)

- [ ] **Step 3: Add new fields to CreativeBrief**

In `src/pipeline/brief_processor.py`, add after line 33 (`style_reference_path`):

```python
    transition: str | None = None
    transition_duration: float = 0.5
    voice_id: str = "default"
    caption_style: str = "bold_white"
    output_path: Path = Path("output/final.mp4")
```

- [ ] **Step 4: Run CreativeBrief tests to verify they pass**

Run: `pytest tests/test_brief_processor.py::TestCreativeBriefValidation -v`
Expected: All PASS

- [ ] **Step 5: Write failing tests for ProcessedBrief.processing_cost and _call_llm cost return**

```python
# Add new test class in tests/test_brief_processor.py

class TestProcessingCost:
    def test_processing_cost_defaults_to_zero(self):
        processed = ProcessedBrief(
            full_script="test",
            segments=[],
            platform_specs=PlatformSpecs.for_platform("meta"),
            style_config=StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None),
        )
        assert processed.processing_cost == 0.0

    def test_call_llm_returns_tuple_with_cost(self):
        """_call_llm should return (parsed_dict, cost_usd)."""
        processor = BriefProcessor()
        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 100
        mock_usage.completion_tokens = 50
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({"test": "data"})
        mock_response.usage = mock_usage

        with patch.object(processor, '_get_client') as mock_client:
            mock_client.return_value.chat.completions.create.return_value = mock_response
            result = processor._call_llm([{"role": "user", "content": "test"}])

        assert isinstance(result, tuple)
        assert len(result) == 2
        data, cost = result
        assert data == {"test": "data"}
        # Cost: (100 * 0.15 + 50 * 0.60) / 1_000_000 = 0.000045
        assert abs(cost - 0.000045) < 1e-9

    def test_process_populates_processing_cost(self):
        """process() should set processing_cost on the returned ProcessedBrief."""
        processor = BriefProcessor()
        mock_response_data = {
            "full_script": "Test script.",
            "segments": [
                {
                    "segment_text": "Test hook",
                    "segment_type": "hook",
                    "target_duration": 3.0,
                    "visual_search_queries": ["query1", "query2"],
                    "visual_style_hint": "bright",
                },
                {
                    "segment_text": "Test body",
                    "segment_type": "body",
                    "target_duration": 27.0,
                    "visual_search_queries": ["query3", "query4"],
                    "visual_style_hint": "warm",
                },
            ],
        }
        with patch.object(processor, '_call_llm', return_value=(mock_response_data, 0.001)):
            brief = CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d",
            )
            result = processor.process(brief)

        assert result.processing_cost == 0.001
```

- [ ] **Step 6: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py::TestProcessingCost -v`
Expected: FAIL — `processing_cost` not a field, `_call_llm` returns dict not tuple

- [ ] **Step 7: Add processing_cost to ProcessedBrief**

In `src/pipeline/brief_processor.py`, add to `ProcessedBrief` after `style_config` (line 97):

```python
    processing_cost: float = 0.0
```

- [ ] **Step 8: Change _call_llm to return tuple[dict, float]**

Replace `_call_llm` method (lines 140-158) with:

```python
    def _call_llm(self, messages: list[dict]) -> tuple[dict, float]:
        """Call LLM and return (parsed JSON response, cost in USD)."""
        try:
            response = self._get_client().chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
            )
        except APIError as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e

        if not response.choices:
            raise ValueError("LLM returned empty choices list (possibly content filtered)")

        content = response.choices[0].message.content
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse LLM response as JSON: {e}\nRaw: {content}")

        cost = 0.0
        if response.usage:
            cost = (
                response.usage.prompt_tokens * 0.15
                + response.usage.completion_tokens * 0.60
            ) / 1_000_000

        return data, cost
```

- [ ] **Step 9: Update process() to unpack _call_llm return and set processing_cost**

Replace line 174 (`raw = self._call_llm(messages)`) with:

```python
        raw, cost = self._call_llm(messages)
```

And in the return statement (lines 177-186), add `processing_cost=cost`:

```python
        return ProcessedBrief(
            full_script=full_script,
            segments=segments,
            platform_specs=PlatformSpecs.for_platform(brief.platform),
            style_config=StyleConfig(
                consistency=brief.style_consistency,
                anchor_mode=brief.style_anchor_mode,
                reference_path=brief.style_reference_path,
            ),
            processing_cost=cost,
        )
```

- [ ] **Step 10: Fix existing tests that mock _call_llm**

Existing tests mock `_call_llm` returning a `dict`. They must now return `(dict, float)`.

Search for all `_call_llm` mocks in `tests/test_brief_processor.py` and change:
- `return_value={...}` → `return_value=({...}, 0.0)`

Any test that does `processor._call_llm = MagicMock(return_value={...})` or
`patch.object(processor, '_call_llm', return_value={...})` needs the same change.

- [ ] **Step 11: Run all brief_processor tests**

Run: `pytest tests/test_brief_processor.py -v`
Expected: All PASS (existing + new)

- [ ] **Step 12: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor.py
git commit -m "feat(brief-processor): add CreativeBrief rendering fields and processing cost tracking"
```

---

### Task 2: Database Methods — count_source_videos and list_tags_with_counts

Add two new query methods to `AssetDatabase` for the `assets stats` CLI command.

**Files:**
- Modify: `src/assets/database.py:376-388` (after existing `count()` and `list_tags()`)
- Modify: `tests/test_database.py` (or create section if needed)

**Context:**
- `AssetDatabase` uses `psycopg2` connection pool with `self._conn()` context manager
- Existing pattern: `count()` at line 376, `list_tags()` at line 383
- Table `source_videos` stores original videos, `assets` stores scene clips
- `assets.tags` is a PostgreSQL `text[]` array column

- [ ] **Step 1: Write failing tests**

Check if `tests/test_database.py` exists first — if it uses a real DB, these tests might need to be integration tests. If it uses mocks, follow that pattern. Either way:

```python
# Add to the database test file

def test_count_source_videos(self):
    """count_source_videos returns number of rows in source_videos table."""
    # If mocked: mock cursor.fetchone to return (5,)
    # If integration: insert 3 source_videos, assert count == 3
    count = self.db.count_source_videos()
    assert isinstance(count, int)
    assert count >= 0

def test_list_tags_with_counts(self):
    """list_tags_with_counts returns (tag, count) tuples sorted by count desc."""
    result = self.db.list_tags_with_counts()
    assert isinstance(result, list)
    if result:
        assert isinstance(result[0], tuple)
        assert len(result[0]) == 2
        tag, count = result[0]
        assert isinstance(tag, str)
        assert isinstance(count, int)
        # Verify descending order
        counts = [c for _, c in result]
        assert counts == sorted(counts, reverse=True)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_database.py -k "count_source_videos or list_tags_with_counts" -v`
Expected: FAIL with `AttributeError: 'AssetDatabase' object has no attribute 'count_source_videos'`

- [ ] **Step 3: Implement the two methods**

Add after `list_tags()` (line 388) in `src/assets/database.py`:

```python
    def count_source_videos(self) -> int:
        """Return total number of source videos."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM source_videos;")
            return cur.fetchone()[0]

    def list_tags_with_counts(self) -> list[tuple[str, int]]:
        """Return all tags with their usage counts, sorted by count descending."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT tag, COUNT(*) as cnt "
                "FROM (SELECT unnest(tags) AS tag FROM assets) t "
                "GROUP BY tag ORDER BY cnt DESC;"
            )
            return [(row[0], row[1]) for row in cur.fetchall()]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_database.py -k "count_source_videos or list_tags_with_counts" -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/assets/database.py tests/test_database.py
git commit -m "feat(db): add count_source_videos and list_tags_with_counts methods"
```

---

### Task 3: Stage2Pipeline Dataclasses and Constructor

Create `src/pipeline/stage2.py` with `SelectedAssetInfo`, `SegmentBreakdown`, `Stage2RenderResult` dataclasses and `Stage2Pipeline.__init__`.

**Files:**
- Create: `src/pipeline/stage2.py`
- Create: `tests/test_stage2.py`

**Context:**
- Follow the pattern of `stage1.py`: imports at top, dataclasses, then class
- `SegmentType` is imported from `src.pipeline.brief_processor`
- `AssetDatabase` constructor takes `database_url: str`
- `EmbeddingService()` takes no required args
- `BriefProcessor()` takes optional `model: str`
- `AssetSelector()` takes optional hyperparams (defaults are fine)
- `Stage1Pipeline()` takes optional composer/voiceover/captions/audio_mixer
- `settings` is imported from `src.config`

- [ ] **Step 1: Write failing tests for dataclasses and constructor**

```python
# tests/test_stage2.py
"""Tests for Stage2Pipeline and related dataclasses."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.stage2 import (
    SegmentBreakdown,
    SelectedAssetInfo,
    Stage2Pipeline,
    Stage2RenderResult,
)


class TestSelectedAssetInfo:
    def test_fields(self):
        info = SelectedAssetInfo(
            asset_id="abc-123",
            source_video_id="def-456",
            filename="clip_001.mp4",
        )
        assert info.asset_id == "abc-123"
        assert info.source_video_id == "def-456"
        assert info.filename == "clip_001.mp4"


class TestSegmentBreakdown:
    def test_fields(self):
        bd = SegmentBreakdown(
            segment_type="hook",
            duration=3.2,
            asset_count=1,
            avg_content_score=0.82,
            avg_style_score=0.75,
        )
        assert bd.segment_type == "hook"
        assert bd.duration == 3.2
        assert bd.asset_count == 1


class TestStage2RenderResult:
    def test_fields(self):
        result = Stage2RenderResult(
            output_path=Path("output/test.mp4"),
            duration=29.8,
            render_time_seconds=45.0,
            brief_processing_cost=0.002,
            voiceover_cost=0.018,
            total_cost=0.020,
            selected_assets=[
                SelectedAssetInfo("a", "b", "c.mp4"),
            ],
            style_coherence_score=0.74,
            segment_breakdown=[
                SegmentBreakdown("hook", 3.2, 1, 0.82, 0.75),
            ],
        )
        assert result.total_cost == 0.020
        assert len(result.selected_assets) == 1
        assert len(result.segment_breakdown) == 1


class TestStage2PipelineInit:
    def test_injected_deps(self):
        mock_db = MagicMock()
        mock_emb = MagicMock()
        mock_bp = MagicMock()
        mock_as = MagicMock()

        pipeline = Stage2Pipeline(
            database=mock_db,
            embedding_service=mock_emb,
            brief_processor=mock_bp,
            asset_selector=mock_as,
        )
        assert pipeline.database is mock_db
        assert pipeline.embedding_service is mock_emb
        assert pipeline.brief_processor is mock_bp
        assert pipeline.asset_selector is mock_as
        # stage1 is always created internally
        assert pipeline.stage1 is not None

    @patch("src.pipeline.stage2.AssetDatabase")
    @patch("src.pipeline.stage2.EmbeddingService")
    @patch("src.pipeline.stage2.BriefProcessor")
    @patch("src.pipeline.stage2.AssetSelector")
    def test_default_deps_created(self, mock_as_cls, mock_bp_cls, mock_emb_cls, mock_db_cls):
        pipeline = Stage2Pipeline()
        mock_db_cls.assert_called_once()
        mock_emb_cls.assert_called_once()
        mock_bp_cls.assert_called_once()
        mock_as_cls.assert_called_once()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stage2.py::TestSelectedAssetInfo -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.pipeline.stage2'`

- [ ] **Step 3: Create src/pipeline/stage2.py with dataclasses and constructor**

```python
"""Stage2Pipeline: full creative pipeline orchestrator.

Takes a CreativeBrief, processes it through BriefProcessor → AssetSelector → Stage1Pipeline,
and returns a Stage2RenderResult with cost tracking and asset traceability.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from src.assets.database import AssetDatabase
from src.assets.embeddings import EmbeddingService
from src.config import settings
from src.pipeline.asset_selector import AssetSelector
from src.pipeline.brief_processor import BriefProcessor, SegmentType
from src.pipeline.stage1 import Stage1Pipeline

logger = logging.getLogger(__name__)


@dataclass
class SelectedAssetInfo:
    """Traceability info for a single selected asset."""
    asset_id: str
    source_video_id: str
    filename: str


@dataclass
class SegmentBreakdown:
    """Per-segment summary in the render result."""
    segment_type: SegmentType
    duration: float
    asset_count: int
    avg_content_score: float
    avg_style_score: float


@dataclass
class Stage2RenderResult:
    """Output of Stage2Pipeline.render()."""
    output_path: Path
    duration: float
    render_time_seconds: float

    brief_processing_cost: float
    voiceover_cost: float
    total_cost: float

    selected_assets: list[SelectedAssetInfo]
    style_coherence_score: float

    segment_breakdown: list[SegmentBreakdown]


class Stage2Pipeline:
    """Full creative pipeline: CreativeBrief → finished video."""

    def __init__(
        self,
        database: AssetDatabase | None = None,
        embedding_service: EmbeddingService | None = None,
        brief_processor: BriefProcessor | None = None,
        asset_selector: AssetSelector | None = None,
    ) -> None:
        self.database = database or AssetDatabase(settings.database_url)
        self.embedding_service = embedding_service or EmbeddingService()
        self.brief_processor = brief_processor or BriefProcessor()
        self.asset_selector = asset_selector or AssetSelector()
        self.stage1 = Stage1Pipeline()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stage2.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/stage2.py tests/test_stage2.py
git commit -m "feat(stage2): add dataclasses and constructor with dependency injection"
```

---

### Task 4: _prepare_clips — Clip Trimming Logic

Implement `_prepare_clips()` that trims clips when segments are overfilled.

**Files:**
- Modify: `src/pipeline/stage2.py`
- Modify: `tests/test_stage2.py`

**Context:**
- `SegmentAssets.assets` is `list[AssetRecord]` — each has `file_path: str` and `duration_seconds: float | None`
- `SegmentAssets.needs_trimming` is `True` when `total_duration > segment.target_duration`
- `SegmentAssets.segment` is a `ScriptSegment` with `target_duration: float`
- Trim uses `ffmpeg -i input.mp4 -t {duration} -c copy output.mp4` (stream copy, no re-encode)
- Temp files go in `self._temp_dir` (created by caller, cleaned up later)
- Import `subprocess`, `tempfile` at top of stage2.py

- [ ] **Step 1: Write failing tests**

```python
# Add to tests/test_stage2.py
import tempfile
import uuid
from unittest.mock import patch, MagicMock

from src.pipeline.asset_selector import SegmentAssets
from src.pipeline.brief_processor import ScriptSegment


def _make_segment(seg_type="body", target_duration=10.0):
    return ScriptSegment(
        segment_text="test",
        segment_type=seg_type,
        target_duration=target_duration,
        visual_search_queries=["q1", "q2"],
        visual_style_hint="bright",
    )


def _make_asset_record(filename="clip.mp4", duration=5.0, file_path="/assets/scenes/clip.mp4"):
    """Create a minimal AssetRecord-like mock."""
    asset = MagicMock()
    asset.id = uuid.uuid4()
    asset.source_video_id = uuid.uuid4()
    asset.filename = filename
    asset.file_path = file_path
    asset.duration_seconds = duration
    return asset


class TestPrepareClips:
    def test_no_trimming_needed(self):
        """When total_duration <= target, clips pass through unchanged."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        asset = _make_asset_record("a.mp4", 5.0, "/scenes/a.mp4")
        sa = SegmentAssets(
            segment=_make_segment(target_duration=10.0),
            assets=[asset],
            total_duration=5.0,
            needs_trimming=False,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            clips = pipeline._prepare_clips([sa], Path(tmp))
        assert len(clips) == 1
        assert clips[0] == Path("/scenes/a.mp4")

    @patch("src.pipeline.stage2.subprocess.run")
    def test_trim_last_clip(self, mock_run):
        """When needs_trimming, last clip is trimmed to fit."""
        mock_run.return_value = MagicMock(returncode=0)
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        a1 = _make_asset_record("a.mp4", 5.0, "/scenes/a.mp4")
        a2 = _make_asset_record("b.mp4", 8.0, "/scenes/b.mp4")
        sa = SegmentAssets(
            segment=_make_segment(target_duration=10.0),
            assets=[a1, a2],
            total_duration=13.0,
            needs_trimming=True,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            clips = pipeline._prepare_clips([sa], Path(tmp))
        assert len(clips) == 2
        assert clips[0] == Path("/scenes/a.mp4")  # untrimmed
        # Second clip should be trimmed (8.0 - 3.0 overshoot = 5.0s)
        assert clips[1] != Path("/scenes/b.mp4")  # new path
        # Verify ffmpeg called with -t 5.0
        call_args = mock_run.call_args[0][0]
        assert "-t" in call_args
        t_idx = call_args.index("-t")
        assert call_args[t_idx + 1] == "5.000"

    @patch("src.pipeline.stage2.subprocess.run")
    def test_drop_last_clip_if_overshoot_exceeds(self, mock_run):
        """If overshoot >= last clip duration, drop it and trim the new last."""
        mock_run.return_value = MagicMock(returncode=0)
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        a1 = _make_asset_record("a.mp4", 8.0, "/scenes/a.mp4")
        a2 = _make_asset_record("b.mp4", 2.0, "/scenes/b.mp4")
        # total=10, target=5 → overshoot=5 >= b.mp4 (2s) → drop b, overshoot=3, trim a to 5s
        sa = SegmentAssets(
            segment=_make_segment(target_duration=5.0),
            assets=[a1, a2],
            total_duration=10.0,
            needs_trimming=True,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            clips = pipeline._prepare_clips([sa], Path(tmp))
        # b.mp4 dropped, a.mp4 trimmed to 5.0s
        assert len(clips) == 1
        call_args = mock_run.call_args[0][0]
        t_idx = call_args.index("-t")
        assert call_args[t_idx + 1] == "5.000"

    def test_missing_clip_raises_file_not_found(self):
        """FileNotFoundError raised when clip file doesn't exist on disk."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        asset = _make_asset_record("missing.mp4", 5.0, "/nonexistent/missing.mp4")
        sa = SegmentAssets(
            segment=_make_segment(target_duration=10.0),
            assets=[asset],
            total_duration=5.0,
            needs_trimming=False,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(FileNotFoundError, match="Clip missing"):
                pipeline._prepare_clips([sa], Path(tmp))

    @patch("src.pipeline.stage2.subprocess.run")
    def test_ffmpeg_trim_failure_raises(self, mock_run):
        """RuntimeError raised when ffmpeg trim returns non-zero exit code."""
        mock_run.return_value = MagicMock(returncode=1, stderr="ffmpeg error details")
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        asset = _make_asset_record("a.mp4", 8.0, "/scenes/a.mp4")
        sa = SegmentAssets(
            segment=_make_segment(target_duration=5.0),
            assets=[asset],
            total_duration=8.0,
            needs_trimming=True,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(RuntimeError, match="ffmpeg trim failed"):
                pipeline._prepare_clips([sa], Path(tmp))

    def test_multiple_segments_ordered(self):
        """Clips from multiple segments are flattened in order."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        a1 = _make_asset_record("hook.mp4", 3.0, "/scenes/hook.mp4")
        a2 = _make_asset_record("body.mp4", 5.0, "/scenes/body.mp4")
        a3 = _make_asset_record("cta.mp4", 4.0, "/scenes/cta.mp4")
        segments = [
            SegmentAssets(segment=_make_segment("hook", 3.0), assets=[a1],
                         total_duration=3.0, needs_trimming=False,
                         avg_content_score=0.8, avg_style_score=0.7),
            SegmentAssets(segment=_make_segment("body", 5.0), assets=[a2],
                         total_duration=5.0, needs_trimming=False,
                         avg_content_score=0.8, avg_style_score=0.7),
            SegmentAssets(segment=_make_segment("cta", 4.0), assets=[a3],
                         total_duration=4.0, needs_trimming=False,
                         avg_content_score=0.8, avg_style_score=0.7),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            clips = pipeline._prepare_clips(segments, Path(tmp))
        assert [c.name for c in clips] == ["hook.mp4", "body.mp4", "cta.mp4"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stage2.py::TestPrepareClips -v`
Expected: FAIL with `AttributeError: 'Stage2Pipeline' object has no attribute '_prepare_clips'`

- [ ] **Step 3: Implement _prepare_clips**

Add to `Stage2Pipeline` class in `src/pipeline/stage2.py`:

```python
import subprocess

    def _prepare_clips(
        self,
        segment_assets_list: list[SegmentAssets],
        temp_dir: Path,
    ) -> list[Path]:
        """Collect and trim clips for all segments, return flat list in order."""
        all_clips: list[Path] = []

        for seg_idx, sa in enumerate(segment_assets_list):
            if not sa.needs_trimming:
                for asset in sa.assets:
                    clip_path = Path(asset.file_path)
                    if not clip_path.exists():
                        raise FileNotFoundError(
                            f"Clip missing: {clip_path} (asset {asset.id})"
                        )
                    all_clips.append(clip_path)
                continue

            # Trimming needed — work with a mutable copy of assets
            assets = list(sa.assets)
            overshoot = sa.total_duration - sa.segment.target_duration

            # Drop clips from end while overshoot >= last clip duration
            while len(assets) > 1 and overshoot >= (assets[-1].duration_seconds or 0.0):
                overshoot -= assets[-1].duration_seconds or 0.0
                assets.pop()

            # Add untrimmed clips
            for asset in assets[:-1]:
                clip_path = Path(asset.file_path)
                if not clip_path.exists():
                    raise FileNotFoundError(
                        f"Clip missing: {clip_path} (asset {asset.id})"
                    )
                all_clips.append(clip_path)

            # Trim the last clip
            last = assets[-1]
            last_path = Path(last.file_path)
            if not last_path.exists():
                raise FileNotFoundError(
                    f"Clip missing: {last_path} (asset {last.id})"
                )

            if overshoot > 0:
                trimmed_dur = (last.duration_seconds or 0.0) - overshoot
                trimmed_path = temp_dir / f"seg{seg_idx}_trimmed_{last.filename}"
                result = subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", str(last_path),
                        "-t", f"{trimmed_dur:.3f}",
                        "-c", "copy",
                        str(trimmed_path),
                    ],
                    capture_output=True, text=True,
                )
                if result.returncode != 0:
                    raise RuntimeError(
                        f"ffmpeg trim failed for {last_path}: {result.stderr}"
                    )
                all_clips.append(trimmed_path)
            else:
                all_clips.append(last_path)

        return all_clips
```

Also add the import at top: `import subprocess`

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stage2.py::TestPrepareClips -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/stage2.py tests/test_stage2.py
git commit -m "feat(stage2): add _prepare_clips with clip trimming logic"
```

---

### Task 5: _build_render_brief and _build_result

Implement the two bridge methods that convert between Stage2 and Stage1 types.

**Files:**
- Modify: `src/pipeline/stage2.py`
- Modify: `tests/test_stage2.py`

**Context:**
- `RenderBrief` at `stage1.py:20-29`: takes `script_text`, `clip_paths`, `voice_id`, `caption_style`, `resolution`, `transition`, `output_path`, `sfx_paths`, `keep_clip_audio`
- `STYLE_MAP` in `cli.py:74-79` maps string names to `CaptionStyle` presets — reuse this in stage2
- `TransitionType` at `src/ffmpeg/transitions.py` is a `str, Enum`. Use `TransitionType(value)` for lookup.
- `TransitionEffect` takes `name: TransitionType` and `duration: float`
- `RenderResult` has: `output_path`, `duration`, `voiceover_cost`, `render_time_seconds`

- [ ] **Step 1: Write failing tests**

```python
# Add to tests/test_stage2.py
from src.pipeline.brief_processor import (
    CreativeBrief,
    PlatformSpecs,
    ProcessedBrief,
    StyleConfig,
)
from src.pipeline.asset_selector import SelectionResult
from src.pipeline.stage1 import RenderResult


def _make_processed_brief(cost=0.001):
    return ProcessedBrief(
        full_script="Test voiceover script.",
        segments=[_make_segment("hook", 3.0), _make_segment("body", 7.0)],
        platform_specs=PlatformSpecs.for_platform("meta"),
        style_config=StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None),
        processing_cost=cost,
    )


class TestBuildRenderBrief:
    def test_basic_construction(self):
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        processed = _make_processed_brief()
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        clips = [Path("/scenes/a.mp4"), Path("/scenes/b.mp4")]

        rb = pipeline._build_render_brief(processed, clips, brief)
        assert rb.script_text == "Test voiceover script."
        assert rb.clip_paths == clips
        assert rb.voice_id == "default"
        assert rb.resolution == (1080, 1920)
        assert rb.transition is None
        assert rb.output_path == Path("output/final.mp4")

    def test_with_transition(self):
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        processed = _make_processed_brief()
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d", transition="dissolve",
            transition_duration=0.8,
        )
        clips = [Path("/scenes/a.mp4")]

        rb = pipeline._build_render_brief(processed, clips, brief)
        assert rb.transition is not None
        assert rb.transition.name.value == "dissolve"
        assert rb.transition.duration == 0.8

    def test_invalid_transition_raises(self):
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        processed = _make_processed_brief()
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d", transition="nonexistent_transition",
        )
        with pytest.raises(ValueError):
            pipeline._build_render_brief(processed, [Path("a.mp4")], brief)


class TestBuildResult:
    def test_assembles_correctly(self):
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        render_result = RenderResult(
            output_path=Path("output/test.mp4"),
            duration=29.8,
            voiceover_cost=0.018,
            render_time_seconds=40.0,
        )
        processed = _make_processed_brief(cost=0.002)

        a1 = _make_asset_record("hook.mp4", 3.0)
        a2 = _make_asset_record("body.mp4", 7.0)
        sa1 = SegmentAssets(
            segment=_make_segment("hook", 3.0), assets=[a1],
            total_duration=3.0, needs_trimming=False,
            avg_content_score=0.82, avg_style_score=0.75,
        )
        sa2 = SegmentAssets(
            segment=_make_segment("body", 7.0), assets=[a2],
            total_duration=7.0, needs_trimming=False,
            avg_content_score=0.78, avg_style_score=0.71,
        )
        selection = SelectionResult(
            segment_assets=[sa1, sa2],
            style_anchor_asset_id=a1.id,
            style_coherence_score=0.74,
            anchor_mode="first_clip",
        )

        result = pipeline._build_result(render_result, processed, selection, elapsed=45.0)

        assert result.output_path == Path("output/test.mp4")
        assert result.duration == 29.8
        assert result.render_time_seconds == 45.0
        assert result.brief_processing_cost == 0.002
        assert result.voiceover_cost == 0.018
        assert abs(result.total_cost - 0.020) < 1e-9
        assert result.style_coherence_score == 0.74
        assert len(result.selected_assets) == 2
        assert result.selected_assets[0].filename == "hook.mp4"
        assert len(result.segment_breakdown) == 2
        assert result.segment_breakdown[0].segment_type == "hook"
        assert result.segment_breakdown[1].segment_type == "body"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stage2.py::TestBuildRenderBrief -v`
Expected: FAIL with `AttributeError`

- [ ] **Step 3: Implement _build_render_brief and _build_result**

Add imports at top of `src/pipeline/stage2.py`:

```python
from src.captions.ass_generator import CaptionStyle
from src.ffmpeg.transitions import TransitionEffect, TransitionType
from src.pipeline.asset_selector import AssetSelector, SegmentAssets, SelectionResult
from src.pipeline.brief_processor import (
    BriefProcessor,
    CreativeBrief,
    ProcessedBrief,
    SegmentType,
)
from src.pipeline.stage1 import RenderBrief, RenderResult, Stage1Pipeline
```

Also add the caption style map inside `stage2.py` (NOT imported from `cli.py` — that
would create a circular import since `cli.py` imports from `stage2.py` at runtime):

```python
CAPTION_PRESETS: dict[str, CaptionStyle] = {
    "bold_white": CaptionStyle.BOLD_WHITE,
    "yellow_highlight": CaptionStyle.YELLOW_HIGHLIGHT,
    "minimal_clean": CaptionStyle.MINIMAL_CLEAN,
    "word_highlight": CaptionStyle.WORD_HIGHLIGHT,
}
```

Add to `Stage2Pipeline`:

```python
    def _build_render_brief(
        self,
        processed: ProcessedBrief,
        clip_paths: list[Path],
        brief: CreativeBrief,
    ) -> RenderBrief:
        """Convert Stage2 types into a Stage1 RenderBrief."""
        transition = None
        if brief.transition:
            try:
                tt = TransitionType(brief.transition.lower())
            except ValueError:
                raise ValueError(
                    f"Unknown transition '{brief.transition}'. "
                    f"Use a valid ffmpeg xfade name (e.g. dissolve, fade)."
                )
            transition = TransitionEffect(name=tt, duration=brief.transition_duration)

        caption_style = CAPTION_PRESETS.get(brief.caption_style)
        if caption_style is None:
            raise ValueError(
                f"Unknown caption_style '{brief.caption_style}'. "
                f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
            )

        return RenderBrief(
            script_text=processed.full_script,
            clip_paths=clip_paths,
            voice_id=brief.voice_id,
            caption_style=caption_style,
            resolution=(processed.platform_specs.width, processed.platform_specs.height),
            transition=transition,
            output_path=brief.output_path,
        )

    def _build_result(
        self,
        render_result: RenderResult,
        processed: ProcessedBrief,
        selection: SelectionResult,
        elapsed: float,
    ) -> Stage2RenderResult:
        """Assemble Stage2RenderResult from component outputs."""
        selected_assets: list[SelectedAssetInfo] = []
        segment_breakdown: list[SegmentBreakdown] = []

        for sa in selection.segment_assets:
            for asset in sa.assets:
                selected_assets.append(SelectedAssetInfo(
                    asset_id=str(asset.id),
                    source_video_id=str(asset.source_video_id),
                    filename=asset.filename,
                ))
            segment_breakdown.append(SegmentBreakdown(
                segment_type=sa.segment.segment_type,
                duration=sa.total_duration,
                asset_count=len(sa.assets),
                avg_content_score=sa.avg_content_score,
                avg_style_score=sa.avg_style_score,
            ))

        return Stage2RenderResult(
            output_path=render_result.output_path,
            duration=render_result.duration,
            render_time_seconds=elapsed,
            brief_processing_cost=processed.processing_cost,
            voiceover_cost=render_result.voiceover_cost,
            total_cost=processed.processing_cost + render_result.voiceover_cost,
            selected_assets=selected_assets,
            style_coherence_score=selection.style_coherence_score,
            segment_breakdown=segment_breakdown,
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stage2.py::TestBuildRenderBrief tests/test_stage2.py::TestBuildResult -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/stage2.py tests/test_stage2.py
git commit -m "feat(stage2): add _build_render_brief and _build_result methods"
```

---

### Task 6: render() Method — Full Pipeline Orchestration

Implement the main `render()` method that chains all steps together.

**Files:**
- Modify: `src/pipeline/stage2.py`
- Modify: `tests/test_stage2.py`

**Context:**
- `render()` orchestrates: timer → DB check → brief_processor → asset_selector → _prepare_clips → _build_render_brief → stage1.render → _build_result
- Temp dir created at start, cleaned up on success, retained on failure
- `self.database.count()` returns int (number of assets)
- All deps are already on `self` from __init__

- [ ] **Step 1: Write failing tests**

```python
# Add to tests/test_stage2.py
import shutil


def _make_selection_result():
    """Create a minimal mocked SelectionResult."""
    a1 = _make_asset_record("hook.mp4", 3.0, "/scenes/hook.mp4")
    a2 = _make_asset_record("body.mp4", 7.0, "/scenes/body.mp4")
    sa1 = SegmentAssets(
        segment=_make_segment("hook", 3.0), assets=[a1],
        total_duration=3.0, needs_trimming=False,
        avg_content_score=0.82, avg_style_score=0.75,
    )
    sa2 = SegmentAssets(
        segment=_make_segment("body", 7.0), assets=[a2],
        total_duration=7.0, needs_trimming=False,
        avg_content_score=0.78, avg_style_score=0.71,
    )
    return SelectionResult(
        segment_assets=[sa1, sa2],
        style_anchor_asset_id=a1.id,
        style_coherence_score=0.74,
        anchor_mode="first_clip",
    )


class TestRender:
    def _make_pipeline(self):
        mock_db = MagicMock()
        mock_db.count.return_value = 10  # non-empty

        mock_bp = MagicMock()
        mock_bp.process.return_value = _make_processed_brief()

        mock_as = MagicMock()
        mock_as.select.return_value = _make_selection_result()

        pipeline = Stage2Pipeline(
            database=mock_db,
            embedding_service=MagicMock(),
            brief_processor=mock_bp,
            asset_selector=mock_as,
        )
        # Mock stage1.render
        pipeline.stage1 = MagicMock()
        pipeline.stage1.render.return_value = RenderResult(
            output_path=Path("output/test.mp4"),
            duration=29.8,
            voiceover_cost=0.018,
            render_time_seconds=40.0,
        )
        # Mock _prepare_clips to avoid ffmpeg
        pipeline._prepare_clips = MagicMock(
            return_value=[Path("/scenes/hook.mp4"), Path("/scenes/body.mp4")]
        )
        return pipeline

    def test_happy_path(self):
        pipeline = self._make_pipeline()
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        result = pipeline.render(brief)

        assert isinstance(result, Stage2RenderResult)
        assert result.output_path == Path("output/test.mp4")
        assert result.duration == 29.8
        assert result.brief_processing_cost == 0.001
        assert result.voiceover_cost == 0.018
        assert abs(result.total_cost - 0.019) < 1e-9
        assert result.style_coherence_score == 0.74
        assert len(result.selected_assets) == 2
        assert len(result.segment_breakdown) == 2

    def test_empty_database_raises(self):
        pipeline = self._make_pipeline()
        pipeline.database.count.return_value = 0
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        with pytest.raises(ValueError, match="No assets in database"):
            pipeline.render(brief)
        # BriefProcessor should NOT have been called
        pipeline.brief_processor.process.assert_not_called()

    @patch("src.pipeline.stage2.shutil.rmtree")
    @patch("src.pipeline.stage2.tempfile.mkdtemp", return_value="/tmp/stage2_test")
    def test_temp_cleanup_on_success(self, mock_mkdtemp, mock_rmtree):
        pipeline = self._make_pipeline()
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        pipeline.render(brief)
        mock_rmtree.assert_called_once_with(Path("/tmp/stage2_test"), ignore_errors=True)

    @patch("src.pipeline.stage2.shutil.rmtree")
    @patch("src.pipeline.stage2.tempfile.mkdtemp", return_value="/tmp/stage2_test")
    def test_temp_retained_on_failure(self, mock_mkdtemp, mock_rmtree):
        pipeline = self._make_pipeline()
        pipeline.stage1.render.side_effect = RuntimeError("render failed")
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        with pytest.raises(RuntimeError, match="render failed"):
            pipeline.render(brief)
        mock_rmtree.assert_not_called()

    def test_calls_pipeline_steps_in_order(self):
        pipeline = self._make_pipeline()
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        pipeline.render(brief)

        pipeline.database.count.assert_called_once()
        pipeline.brief_processor.process.assert_called_once_with(brief)
        pipeline.asset_selector.select.assert_called_once()
        pipeline._prepare_clips.assert_called_once()
        pipeline.stage1.render.assert_called_once()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stage2.py::TestRender -v`
Expected: FAIL with `AttributeError: 'Stage2Pipeline' object has no attribute 'render'`

- [ ] **Step 3: Implement render()**

Add imports: `import shutil`, `import tempfile`, `import time`

Add to `Stage2Pipeline`:

```python
    def render(self, brief: CreativeBrief) -> Stage2RenderResult:
        """Execute the full Stage 2 pipeline: brief → assets → render."""
        start = time.monotonic()

        if self.database.count() == 0:
            raise ValueError("No assets in database. Run 'ingest' first.")

        logger.info("Processing brief...")
        processed = self.brief_processor.process(brief)

        logger.info("Selecting assets...")
        selection = self.asset_selector.select(
            processed.segments,
            processed.style_config,
            self.database,
            self.embedding_service,
        )

        temp_dir = Path(tempfile.mkdtemp(prefix="stage2_"))
        try:
            logger.info("Preparing clips...")
            clip_paths = self._prepare_clips(selection.segment_assets, temp_dir)

            logger.info("Building render brief...")
            render_brief = self._build_render_brief(processed, clip_paths, brief)

            logger.info("Rendering via Stage1...")
            render_result = self.stage1.render(render_brief)

            elapsed = time.monotonic() - start
            result = self._build_result(render_result, processed, selection, elapsed)

            # Cleanup temp on success
            shutil.rmtree(temp_dir, ignore_errors=True)

            return result
        except Exception:
            logger.warning("Stage2 failed — temp files retained at %s", temp_dir)
            raise
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stage2.py::TestRender -v`
Expected: All PASS

- [ ] **Step 5: Run all stage2 tests**

Run: `pytest tests/test_stage2.py -v`
Expected: All PASS

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/stage2.py tests/test_stage2.py
git commit -m "feat(stage2): add render() method with full pipeline orchestration"
```

---

### Task 7: CLI Commands — generate and assets stats

Add the `generate` and `assets stats` subcommands to the CLI.

**Files:**
- Modify: `src/cli.py:141-229` (build_parser), `237-323` (cmd_render area), `408-425` (main dispatch)
- Modify: `tests/test_stage2.py` (CLI tests)

**Context:**
- CLI uses `argparse` with subparsers. Current commands: `render`, `test-ffmpeg`
- `cmd_render` at line 237 shows the pattern: validate args, build brief, run pipeline, print summary
- The `assets stats` command is a sub-subcommand: `assets` → `stats`. Use argparse nested subparsers.
- `AssetIngestor` needs `(database, embedding_service, assets_dir)` — embedding service is lazy-loaded
- `get_storage_stats()` returns dict with `originals_count`, `scenes_count`, etc.

- [ ] **Step 1: Write failing tests for CLI**

```python
# Add to tests/test_stage2.py
from unittest.mock import call
from src.cli import build_parser


class TestCLIGenerate:
    def test_parser_accepts_generate(self):
        parser = build_parser()
        args = parser.parse_args([
            "generate",
            "--hook", "Stop scrolling!",
            "--body", "Our app saves you 2 hours",
            "--cta", "Download now",
            "--direction", "energetic",
        ])
        assert args.command == "generate"
        assert args.hook == "Stop scrolling!"
        assert args.body == "Our app saves you 2 hours"
        assert args.cta == "Download now"
        assert args.direction == "energetic"
        assert args.platform == "meta"  # default
        assert args.style_consistency == 0.4  # default
        assert args.duration == 30  # default

    def test_parser_accepts_all_options(self):
        parser = build_parser()
        args = parser.parse_args([
            "generate",
            "--hook", "h", "--body", "b", "--cta", "c",
            "--direction", "d",
            "--platform", "tiktok",
            "--style-consistency", "0.7",
            "--anchor-mode", "average",
            "--transition", "dissolve",
            "--transition-duration", "0.8",
            "--duration", "15",
            "--caption-style", "minimal_clean",
            "--voice-id", "test_voice",
            "--output", "out/ad.mp4",
        ])
        assert args.platform == "tiktok"
        assert args.style_consistency == 0.7
        assert args.anchor_mode == "average"
        assert args.transition == "dissolve"
        assert args.transition_duration == 0.8
        assert args.duration == 15
        assert args.caption_style == "minimal_clean"
        assert args.voice_id == "test_voice"
        assert args.output == "out/ad.mp4"


class TestCLIAssetsStats:
    def test_parser_accepts_assets_stats(self):
        parser = build_parser()
        args = parser.parse_args(["assets", "stats"])
        assert args.command == "assets"
        assert args.assets_command == "stats"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stage2.py::TestCLIGenerate -v`
Expected: FAIL with `error: argument COMMAND: invalid choice: 'generate'`

- [ ] **Step 3: Add generate subcommand to parser**

In `src/cli.py`, add after the `test-ffmpeg` subparser (after line 227):

```python
    # -- generate subcommand -------------------------------------------------
    gen_parser = subparsers.add_parser(
        "generate",
        help="Generate a video ad from a creative brief.",
    )
    gen_parser.add_argument("--hook", required=True, help="Hook text.")
    gen_parser.add_argument("--body", required=True, help="Body text.")
    gen_parser.add_argument("--cta", required=True, help="Call-to-action text.")
    gen_parser.add_argument("--direction", required=True, help="Creative direction.")
    gen_parser.add_argument("--platform", default="meta", help="Target platform (default: %(default)s).")
    gen_parser.add_argument("--style-consistency", type=float, default=0.4, help="Style consistency 0.0-1.0 (default: %(default)s).")
    gen_parser.add_argument("--anchor-mode", default="first_clip", help="Style anchor mode (default: %(default)s).")
    gen_parser.add_argument("--transition", default=None, help="Transition effect name.")
    gen_parser.add_argument("--transition-duration", type=float, default=0.5, help="Transition duration (default: %(default)s).")
    gen_parser.add_argument("--duration", type=int, default=30, help="Target duration in seconds (default: %(default)s).")
    gen_parser.add_argument("--caption-style", default="bold_white", help="Caption style preset (default: %(default)s).")
    gen_parser.add_argument("--voice-id", default="default", help="ElevenLabs voice ID (default: %(default)s).")
    gen_parser.add_argument("--output", default="output/generated_ad.mp4", help="Output path (default: %(default)s).")

    # -- assets subcommand ---------------------------------------------------
    assets_parser = subparsers.add_parser("assets", help="Asset library management.")
    assets_sub = assets_parser.add_subparsers(dest="assets_command", metavar="SUBCOMMAND")
    assets_sub.required = True
    assets_sub.add_parser("stats", help="Show asset library statistics.")
```

- [ ] **Step 4: Add cmd_generate handler**

```python
def cmd_generate(args: argparse.Namespace) -> None:
    """Build CreativeBrief, run Stage2Pipeline, print summary."""
    from src.pipeline.brief_processor import CreativeBrief
    from src.pipeline.stage2 import Stage2Pipeline

    brief = CreativeBrief(
        hook_text=args.hook,
        body_text=args.body,
        cta_text=args.cta,
        creative_direction=args.direction,
        platform=args.platform,
        duration_target=args.duration,
        style_consistency=args.style_consistency,
        style_anchor_mode=args.anchor_mode,
        transition=args.transition,
        transition_duration=args.transition_duration,
        voice_id=args.voice_id,
        caption_style=args.caption_style,
        output_path=Path(args.output),
    )

    try:
        pipeline = Stage2Pipeline()
        result = pipeline.render(brief)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Count unique source videos
    source_ids = {a.source_video_id for a in result.selected_assets}

    # Coherence label
    score = result.style_coherence_score
    if score >= 0.8:
        label = "excellent"
    elif score >= 0.7:
        label = "good"
    elif score >= 0.5:
        label = "mixed"
    else:
        label = "inconsistent"

    print(f"\n=== Generated Ad ===")
    print(f"Output: {result.output_path}")
    print(f"Duration: {result.duration:.1f}s")
    print(f"Assets used: {len(result.selected_assets)} (from {len(source_ids)} source videos)")
    print(f"Style coherence: {score:.2f} ({label})")
    print(f"\nSegment breakdown:")
    for bd in result.segment_breakdown:
        print(f"  {bd.segment_type:<5} — {bd.duration:.1f}s, {bd.asset_count} clip{'s' if bd.asset_count != 1 else ''}, content={bd.avg_content_score:.2f}, style={bd.avg_style_score:.2f}")
    print(f"\nCosts:")
    print(f"  Brief processing: ${result.brief_processing_cost:.3f}")
    print(f"  Voiceover: ${result.voiceover_cost:.3f}")
    print(f"  Total: ${result.total_cost:.3f}")
    print(f"\nRender time: {result.render_time_seconds:.1f}s")
```

- [ ] **Step 5: Add cmd_assets_stats handler**

```python
def cmd_assets_stats() -> None:
    """Show asset library statistics."""
    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    embedding_service = EmbeddingService()
    ingestor = AssetIngestor(database, embedding_service, settings.assets_dir)

    stats = ingestor.get_storage_stats()
    source_count = database.count_source_videos()
    scene_count = database.count()
    tag_counts = database.list_tags_with_counts()

    avg_scenes = scene_count / max(source_count, 1)
    total_gb = stats["total_size_gb"]
    orig_gb = stats["originals_size_gb"]
    scenes_gb = stats["scenes_size_gb"]

    def _fmt_size(gb: float) -> str:
        if gb >= 1.0:
            return f"{gb:.1f} GB"
        return f"{gb * 1024:.0f} MB"

    print(f"\n=== Asset Library Stats ===")
    print(f"Source videos: {source_count}")
    print(f"Scene clips: {scene_count}")
    print(f"Avg scenes per source: {avg_scenes:.1f}")
    print(f"Storage: {_fmt_size(total_gb)} (originals: {_fmt_size(orig_gb)}, scenes: {_fmt_size(scenes_gb)})")
    if tag_counts:
        top_5 = tag_counts[:5]
        tags_str = ", ".join(f"{tag} ({count})" for tag, count in top_5)
        print(f"Top tags: {tags_str}")
    else:
        print("Top tags: (none)")
```

- [ ] **Step 6: Update main() dispatch**

In the `main()` function (line 413), add the new command handlers:

```python
def main() -> None:
    """Parse arguments and dispatch to the appropriate command handler."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "render":
        cmd_render(args)
    elif args.command == "test-ffmpeg":
        cmd_test_ffmpeg()
    elif args.command == "generate":
        cmd_generate(args)
    elif args.command == "assets":
        if args.assets_command == "stats":
            cmd_assets_stats()
```

- [ ] **Step 7: Run CLI tests**

Run: `pytest tests/test_stage2.py::TestCLIGenerate tests/test_stage2.py::TestCLIAssetsStats -v`
Expected: All PASS

- [ ] **Step 8: Run all tests**

Run: `pytest tests/test_stage2.py tests/test_brief_processor.py -v`
Expected: All PASS

- [ ] **Step 9: Commit**

```bash
git add src/cli.py tests/test_stage2.py
git commit -m "feat(cli): add generate and assets stats commands"
```

---

### Task 8: Pipeline Exports and Final Integration

Update `__init__.py` exports and run all tests.

**Files:**
- Modify: `src/pipeline/__init__.py`
- Modify: `tests/test_stage2.py`

**Context:**
- Current exports are at `src/pipeline/__init__.py:1-29`
- Need to add: `Stage2Pipeline`, `Stage2RenderResult`, `SegmentBreakdown`, `SelectedAssetInfo`

- [ ] **Step 1: Write failing test for exports**

```python
# Add to tests/test_stage2.py

class TestPipelineExports:
    def test_stage2_exports(self):
        from src.pipeline import (
            Stage2Pipeline,
            Stage2RenderResult,
            SegmentBreakdown,
            SelectedAssetInfo,
        )
        assert Stage2Pipeline is not None
        assert Stage2RenderResult is not None
        assert SegmentBreakdown is not None
        assert SelectedAssetInfo is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_stage2.py::TestPipelineExports -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Update __init__.py**

Replace `src/pipeline/__init__.py` contents:

```python
from src.pipeline.asset_selector import (
    AssetSelector,
    SegmentAssets,
    SelectionResult,
)
from src.pipeline.brief_processor import (
    BriefProcessor,
    CreativeBrief,
    PlatformSpecs,
    ProcessedBrief,
    ScriptSegment,
    StyleConfig,
)
from src.pipeline.stage1 import RenderBrief, RenderResult, Stage1Pipeline
from src.pipeline.stage2 import (
    SegmentBreakdown,
    SelectedAssetInfo,
    Stage2Pipeline,
    Stage2RenderResult,
)

__all__ = [
    "AssetSelector",
    "BriefProcessor",
    "CreativeBrief",
    "PlatformSpecs",
    "ProcessedBrief",
    "RenderBrief",
    "RenderResult",
    "ScriptSegment",
    "SegmentAssets",
    "SegmentBreakdown",
    "SelectedAssetInfo",
    "SelectionResult",
    "Stage1Pipeline",
    "Stage2Pipeline",
    "Stage2RenderResult",
    "StyleConfig",
]
```

- [ ] **Step 4: Run all tests in the project**

Run: `pytest tests/ -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/__init__.py tests/test_stage2.py
git commit -m "feat(stage2): add pipeline exports for Stage2Pipeline, Stage2RenderResult, SegmentBreakdown, SelectedAssetInfo"
```
