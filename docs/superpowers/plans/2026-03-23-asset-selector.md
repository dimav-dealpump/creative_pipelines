# AssetSelector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an AssetSelector that matches video clips from the asset database to script segments using content, style, duration, and variety scoring.

**Architecture:** Single class `AssetSelector` with tunable hyperparameters. Uses `EmbeddingService.embed_text()` to encode visual queries, `AssetDatabase.search_by_content()` to fetch candidates, then scores/ranks candidates with a composite formula. Fills each segment's target duration with ordered clips.

**Tech Stack:** Python dataclasses, NumPy (vector math), existing `AssetDatabase` + `EmbeddingService`

**Spec:** `docs/superpowers/specs/2026-03-23-asset-selector-design.md`

---

## File Structure

- **Create:** `src/pipeline/asset_selector.py` — dataclasses (`SegmentAssets`, `SelectionResult`) + `AssetSelector` class
- **Create:** `tests/test_asset_selector.py` — all tests (mocked DB + embedding service)
- **Modify:** `src/pipeline/__init__.py` — add exports for new classes

---

### Task 1: Dataclasses and constructor

**Files:**
- Create: `src/pipeline/asset_selector.py`
- Create: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing tests for dataclasses and constructor**

```python
"""Tests for AssetSelector and related dataclasses."""
import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.pipeline.asset_selector import (
    AssetSelector,
    SegmentAssets,
    SelectionResult,
)
from src.pipeline.brief_processor import ScriptSegment


def _make_segment(**overrides) -> ScriptSegment:
    defaults = dict(
        segment_text="Test segment",
        segment_type="body",
        target_duration=10.0,
        visual_search_queries=["person walking in park", "outdoor scene"],
        visual_style_hint="warm tones",
    )
    defaults.update(overrides)
    return ScriptSegment(**defaults)


def _make_asset_record(**overrides):
    """Create a mock AssetRecord with required fields."""
    from src.assets.database import AssetRecord

    defaults = dict(
        file_path="/assets/clip.mp4",
        filename="clip.mp4",
        id=uuid.uuid4(),
        duration_seconds=3.0,
        content_embedding=np.random.randn(1152).astype(np.float32),
        style_embedding=np.random.randn(149).astype(np.float32),
    )
    defaults.update(overrides)
    # L2-normalize embeddings
    for key in ("content_embedding", "style_embedding"):
        if defaults[key] is not None:
            vec = defaults[key]
            norm = np.linalg.norm(vec)
            if norm > 0:
                defaults[key] = vec / norm
    return AssetRecord(**defaults)


class TestSegmentAssets:
    def test_fields_populated(self):
        segment = _make_segment()
        asset = _make_asset_record()
        sa = SegmentAssets(
            segment=segment,
            assets=[asset],
            total_duration=3.0,
            needs_trimming=False,
            avg_content_score=0.8,
            avg_style_score=0.7,
        )
        assert sa.segment is segment
        assert sa.assets == [asset]
        assert sa.total_duration == 3.0
        assert sa.needs_trimming is False
        assert sa.avg_content_score == 0.8
        assert sa.avg_style_score == 0.7


class TestSelectionResult:
    def test_fields_populated(self):
        anchor_id = uuid.uuid4()
        result = SelectionResult(
            segment_assets=[],
            style_anchor_asset_id=anchor_id,
            style_coherence_score=0.85,
            anchor_mode="first_clip",
        )
        assert result.style_anchor_asset_id == anchor_id
        assert result.style_coherence_score == 0.85
        assert result.anchor_mode == "first_clip"

    def test_none_anchor_reference_clip(self):
        ref = Path("/ref/style.mp4")
        result = SelectionResult(
            segment_assets=[],
            style_anchor_asset_id=None,
            style_coherence_score=0.0,
            anchor_mode="reference_clip",
            reference_path=ref,
        )
        assert result.style_anchor_asset_id is None
        assert result.reference_path == ref

    def test_none_anchor_average(self):
        result = SelectionResult(
            segment_assets=[],
            style_anchor_asset_id=None,
            style_coherence_score=0.0,
            anchor_mode="average",
        )
        assert result.style_anchor_asset_id is None
        assert result.reference_path is None


class TestAssetSelectorInit:
    def test_default_hyperparameters(self):
        selector = AssetSelector()
        assert selector.candidates_per_query == 10
        assert selector.content_style_budget == 0.8
        assert selector.duration_weight == 0.1
        assert selector.variety_weight == 0.1

    def test_custom_hyperparameters(self):
        selector = AssetSelector(
            candidates_per_query=20,
            content_style_budget=0.9,
            duration_weight=0.05,
            variety_weight=0.05,
        )
        assert selector.candidates_per_query == 20
        assert selector.content_style_budget == 0.9
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_asset_selector.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.pipeline.asset_selector'`

- [ ] **Step 3: Write minimal implementation**

```python
"""AssetSelector: matches video clips to script segments via embedding similarity."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import numpy as np

from src.assets.database import AssetDatabase, AssetRecord
from src.assets.embeddings import EmbeddingService
from src.pipeline.brief_processor import ScriptSegment, StyleConfig

logger = logging.getLogger(__name__)


@dataclass
class SegmentAssets:
    """Selected assets for one script segment."""
    segment: ScriptSegment
    assets: list[AssetRecord]
    total_duration: float
    needs_trimming: bool
    avg_content_score: float
    avg_style_score: float


@dataclass
class SelectionResult:
    """Output of AssetSelector.select()."""
    segment_assets: list[SegmentAssets]
    style_anchor_asset_id: UUID | None
    style_coherence_score: float
    anchor_mode: str  # "first_clip", "reference_clip", or "average"
    reference_path: Path | None = None  # set for reference_clip mode


class AssetSelector:
    """Matches video clips from the asset database to script segments."""

    def __init__(
        self,
        candidates_per_query: int = 10,
        content_style_budget: float = 0.8,
        duration_weight: float = 0.1,
        variety_weight: float = 0.1,
    ) -> None:
        self.candidates_per_query = candidates_per_query
        self.content_style_budget = content_style_budget
        self.duration_weight = duration_weight
        self.variety_weight = variety_weight
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_asset_selector.py -v`
Expected: 6 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "feat(asset-selector): add dataclasses and constructor with hyperparameters"
```

---

### Task 2: Candidate scoring

**Files:**
- Modify: `src/pipeline/asset_selector.py`
- Modify: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing tests for `_score_candidate`**

Add to `tests/test_asset_selector.py`:

```python
class TestScoreCandidate:
    def _make_selector(self, **kwargs):
        return AssetSelector(**kwargs)

    def test_content_only_no_style_anchor(self):
        """With no style anchor, score is purely content + duration."""
        selector = self._make_selector()
        # Create asset with known content embedding
        content_emb = np.zeros(1152, dtype=np.float32)
        content_emb[0] = 1.0  # unit vector along dim 0
        asset = _make_asset_record(
            content_embedding=content_emb,
            duration_seconds=10.0,
        )

        # Query embedding aligned with asset
        query_emb = np.zeros(1152, dtype=np.float32)
        query_emb[0] = 1.0

        score = selector._score_candidate(
            asset=asset,
            query_embeddings=[query_emb],
            style_anchor=None,
            style_consistency=0.4,
            segment_target_duration=10.0,
            selected_asset_ids=set(),
        )
        # content_weight = 0.6 * 0.8 = 0.48, content_score = 1.0
        # style_weight = 0.4 * 0.8 = 0.32, style_score = 0.0 (no anchor)
        # duration_fit = 1.0 (exact match), duration_weight = 0.1
        # variety = 0.0, variety_weight = 0.1
        # total = 0.48 * 1.0 + 0.32 * 0.0 + 0.1 * 1.0 + 0.1 * 0.0 = 0.58
        assert abs(score - 0.58) < 0.01

    def test_style_consistency_shifts_ranking(self):
        """Higher style_consistency should favor style-close candidates."""
        selector = self._make_selector()

        # Asset A: high content, low style
        content_a = np.zeros(1152, dtype=np.float32)
        content_a[0] = 1.0
        style_a = np.zeros(149, dtype=np.float32)
        style_a[1] = 1.0  # orthogonal to anchor
        asset_a = _make_asset_record(
            content_embedding=content_a, style_embedding=style_a,
            duration_seconds=5.0,
        )

        # Asset B: low content, high style
        content_b = np.zeros(1152, dtype=np.float32)
        content_b[1] = 1.0  # orthogonal to query
        style_b = np.zeros(149, dtype=np.float32)
        style_b[0] = 1.0  # aligned with anchor
        asset_b = _make_asset_record(
            content_embedding=content_b, style_embedding=style_b,
            duration_seconds=5.0,
        )

        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        style_anchor = np.zeros(149, dtype=np.float32)
        style_anchor[0] = 1.0

        # Low style consistency — content wins
        score_a_low = selector._score_candidate(
            asset_a, [query], style_anchor, style_consistency=0.2,
            segment_target_duration=5.0, selected_asset_ids=set(),
        )
        score_b_low = selector._score_candidate(
            asset_b, [query], style_anchor, style_consistency=0.2,
            segment_target_duration=5.0, selected_asset_ids=set(),
        )
        assert score_a_low > score_b_low

        # High style consistency — style wins
        score_a_high = selector._score_candidate(
            asset_a, [query], style_anchor, style_consistency=0.8,
            segment_target_duration=5.0, selected_asset_ids=set(),
        )
        score_b_high = selector._score_candidate(
            asset_b, [query], style_anchor, style_consistency=0.8,
            segment_target_duration=5.0, selected_asset_ids=set(),
        )
        assert score_b_high > score_a_high

    def test_duration_fit(self):
        """Closer duration to target scores higher."""
        selector = self._make_selector()
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0

        asset_close = _make_asset_record(duration_seconds=9.0)
        # Override content to match query
        asset_close.content_embedding = query.copy()
        asset_far = _make_asset_record(duration_seconds=2.0)
        asset_far.content_embedding = query.copy()

        score_close = selector._score_candidate(
            asset_close, [query], None, 0.0, 10.0, set(),
        )
        score_far = selector._score_candidate(
            asset_far, [query], None, 0.0, 10.0, set(),
        )
        assert score_close > score_far

    def test_variety_penalty(self):
        """Already-selected assets get penalized."""
        selector = self._make_selector()
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        asset_id = uuid.uuid4()
        asset = _make_asset_record(id=asset_id, duration_seconds=5.0)
        asset.content_embedding = query.copy()

        score_fresh = selector._score_candidate(
            asset, [query], None, 0.0, 5.0, set(),
        )
        score_reused = selector._score_candidate(
            asset, [query], None, 0.0, 5.0, {asset_id},
        )
        assert score_fresh > score_reused

    def test_zero_style_consistency(self):
        """style_consistency=0 means zero style weight."""
        selector = self._make_selector()
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        style_anchor = np.zeros(149, dtype=np.float32)
        style_anchor[0] = 1.0

        # Asset with perfect style but no content match
        asset = _make_asset_record(duration_seconds=5.0)
        asset.content_embedding = np.zeros(1152, dtype=np.float32)
        asset.content_embedding[1] = 1.0  # orthogonal to query
        asset.style_embedding = style_anchor.copy()

        score = selector._score_candidate(
            asset, [query], style_anchor, style_consistency=0.0,
            segment_target_duration=5.0, selected_asset_ids=set(),
        )
        # content_weight = 1.0 * 0.8 = 0.8, content_score = 0.0
        # style_weight = 0.0 * 0.8 = 0.0
        # duration_fit = 1.0, weight = 0.1
        # total = 0.0 + 0.0 + 0.1 + 0.0 = 0.1
        assert abs(score - 0.1) < 0.01

    def test_full_style_consistency(self):
        """style_consistency=1.0 means zero content weight."""
        selector = self._make_selector()
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        style_anchor = np.zeros(149, dtype=np.float32)
        style_anchor[0] = 1.0

        # Asset with perfect content but no style match
        asset = _make_asset_record(duration_seconds=5.0)
        asset.content_embedding = query.copy()
        asset.style_embedding = np.zeros(149, dtype=np.float32)
        asset.style_embedding[1] = 1.0  # orthogonal to anchor

        score = selector._score_candidate(
            asset, [query], style_anchor, style_consistency=1.0,
            segment_target_duration=5.0, selected_asset_ids=set(),
        )
        # content_weight = 0.0 * 0.8 = 0.0
        # style_weight = 1.0 * 0.8 = 0.8, style_score = 0.0
        # duration_fit = 1.0, weight = 0.1
        # total = 0.0 + 0.0 + 0.1 + 0.0 = 0.1
        assert abs(score - 0.1) < 0.01
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_asset_selector.py::TestScoreCandidate -v`
Expected: FAIL — `AttributeError: 'AssetSelector' object has no attribute '_score_candidate'`

- [ ] **Step 3: Write `_score_candidate` implementation**

Add to `AssetSelector` class in `src/pipeline/asset_selector.py`:

```python
    def _score_candidate(
        self,
        asset: AssetRecord,
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        style_consistency: float,
        segment_target_duration: float,
        selected_asset_ids: set[UUID],
    ) -> float:
        """Score a candidate asset with composite formula."""
        content_weight = (1 - style_consistency) * self.content_style_budget
        style_weight = style_consistency * self.content_style_budget

        content_score = max(
            float(np.dot(q, asset.content_embedding)) for q in query_embeddings
        )

        if style_anchor is not None and asset.style_embedding is not None:
            style_score = float(np.dot(style_anchor, asset.style_embedding))
        else:
            style_score = 0.0

        dur = asset.duration_seconds or 0.0
        if segment_target_duration > 0:
            duration_fit = max(
                0.0, 1.0 - abs(dur - segment_target_duration) / segment_target_duration
            )
        else:
            duration_fit = 0.0

        variety_score = -0.3 if asset.id in selected_asset_ids else 0.0

        return (
            content_weight * content_score
            + style_weight * style_score
            + self.duration_weight * duration_fit
            + self.variety_weight * variety_score
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_asset_selector.py -v`
Expected: 12 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "feat(asset-selector): add composite candidate scoring"
```

---

### Task 3: Per-segment selection and duration filling

**Files:**
- Modify: `src/pipeline/asset_selector.py`
- Modify: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing tests for `_select_for_segment` and duration filling**

Add to `tests/test_asset_selector.py`:

```python
from unittest.mock import MagicMock, patch


def _mock_db_returning(assets: list):
    """Create a mock AssetDatabase that returns given assets for search_by_content."""
    db = MagicMock()
    db.search_by_content.return_value = assets
    return db


def _mock_embedding_service():
    """Create a mock EmbeddingService that returns unit vectors."""
    svc = MagicMock()
    vec = np.zeros(1152, dtype=np.float32)
    vec[0] = 1.0
    svc.embed_text.return_value = vec
    return svc


class TestSelectForSegment:
    def test_single_asset_covers_duration(self):
        """One asset longer than target — selected, needs_trimming=True."""
        selector = AssetSelector()
        segment = _make_segment(target_duration=3.0)
        asset = _make_asset_record(duration_seconds=5.0, filename="long.mp4")
        # Align content embedding with what embed_text returns
        asset.content_embedding = np.zeros(1152, dtype=np.float32)
        asset.content_embedding[0] = 1.0

        db = _mock_db_returning([asset])
        svc = _mock_embedding_service()

        sa = selector._select_for_segment(
            segment=segment,
            database=db,
            embedding_service=svc,
            style_anchor=None,
            style_consistency=0.4,
            selected_asset_ids=set(),
            candidates_per_query=10,
        )
        assert len(sa.assets) == 1
        assert sa.needs_trimming is True
        assert sa.total_duration == 5.0

    def test_multiple_short_assets_fill_duration(self):
        """Multiple short clips fill the target duration."""
        selector = AssetSelector()
        segment = _make_segment(target_duration=10.0)

        content_emb = np.zeros(1152, dtype=np.float32)
        content_emb[0] = 1.0

        assets = []
        for i in range(5):
            a = _make_asset_record(
                id=uuid.uuid4(),
                duration_seconds=3.0,
                filename=f"clip_{i}.mp4",
            )
            a.content_embedding = content_emb.copy()
            assets.append(a)

        db = _mock_db_returning(assets)
        svc = _mock_embedding_service()

        sa = selector._select_for_segment(
            segment=segment,
            database=db,
            embedding_service=svc,
            style_anchor=None,
            style_consistency=0.0,
            selected_asset_ids=set(),
            candidates_per_query=10,
        )
        # Need 4 clips (4*3=12 >= 10)
        assert len(sa.assets) >= 3
        assert sa.total_duration >= 10.0

    def test_no_candidates_raises(self):
        """Empty DB results raises ValueError."""
        selector = AssetSelector()
        segment = _make_segment()
        db = _mock_db_returning([])
        svc = _mock_embedding_service()

        with pytest.raises(ValueError, match="No assets found"):
            selector._select_for_segment(
                segment=segment,
                database=db,
                embedding_service=svc,
                style_anchor=None,
                style_consistency=0.0,
                selected_asset_ids=set(),
                candidates_per_query=10,
            )

    def test_assets_missing_embeddings_skipped(self, caplog):
        """Assets without content_embedding are skipped with warning."""
        import logging

        selector = AssetSelector()
        segment = _make_segment(target_duration=3.0)

        good_asset = _make_asset_record(duration_seconds=3.0, filename="good.mp4")
        good_asset.content_embedding = np.zeros(1152, dtype=np.float32)
        good_asset.content_embedding[0] = 1.0

        bad_asset = _make_asset_record(
            id=uuid.uuid4(), duration_seconds=3.0,
            filename="bad.mp4", content_embedding=None,
        )

        db = _mock_db_returning([bad_asset, good_asset])
        svc = _mock_embedding_service()

        with caplog.at_level(logging.WARNING):
            sa = selector._select_for_segment(
                segment=segment,
                database=db,
                embedding_service=svc,
                style_anchor=None,
                style_consistency=0.0,
                selected_asset_ids=set(),
                candidates_per_query=10,
            )

        assert len(sa.assets) == 1
        assert sa.assets[0].filename == "good.mp4"
        assert "missing" in caplog.text.lower() or "skipping" in caplog.text.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_asset_selector.py::TestSelectForSegment -v`
Expected: FAIL — `AttributeError: 'AssetSelector' object has no attribute '_select_for_segment'`

- [ ] **Step 3: Write `_select_for_segment` implementation**

Add to `AssetSelector` class in `src/pipeline/asset_selector.py`:

```python
    def _select_for_segment(
        self,
        segment: ScriptSegment,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        style_anchor: np.ndarray | None,
        style_consistency: float,
        selected_asset_ids: set[UUID],
        candidates_per_query: int,
    ) -> SegmentAssets:
        """Select assets for a single segment, filling target duration."""
        # Embed queries and fetch candidates
        query_embeddings = [
            embedding_service.embed_text(q) for q in segment.visual_search_queries
        ]
        candidates: dict[UUID, AssetRecord] = {}
        for q_emb in query_embeddings:
            results = database.search_by_content(
                embedding=q_emb, limit=candidates_per_query * 3
            )
            for asset in results:
                if asset.id is not None and asset.id not in candidates:
                    candidates[asset.id] = asset

        # Filter out assets missing embeddings
        valid: list[AssetRecord] = []
        for asset in candidates.values():
            if asset.content_embedding is None:
                logger.warning("Skipping asset %s: missing content_embedding", asset.id)
                continue
            valid.append(asset)

        if not valid:
            raise ValueError(
                f"No assets found for segment '{segment.segment_text[:50]}'"
            )

        # Score candidates
        scored = [
            (
                self._score_candidate(
                    asset=a,
                    query_embeddings=query_embeddings,
                    style_anchor=style_anchor,
                    style_consistency=style_consistency,
                    segment_target_duration=segment.target_duration,
                    selected_asset_ids=selected_asset_ids,
                ),
                a,
            )
            for a in valid
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        # Fill duration
        picked: list[tuple[float, AssetRecord]] = []
        total_dur = 0.0
        used_in_segment: set[UUID] = set()
        for score, asset in scored:
            if asset.id in used_in_segment:
                continue
            picked.append((score, asset))
            used_in_segment.add(asset.id)
            total_dur += asset.duration_seconds or 0.0
            if total_dur >= segment.target_duration:
                break

        assets = [a for _, a in picked]
        content_scores = []
        style_scores = []
        for score, asset in picked:
            cs = max(float(np.dot(q, asset.content_embedding)) for q in query_embeddings)
            content_scores.append(cs)
            if style_anchor is not None and asset.style_embedding is not None:
                style_scores.append(float(np.dot(style_anchor, asset.style_embedding)))
            else:
                style_scores.append(0.0)

        return SegmentAssets(
            segment=segment,
            assets=assets,
            total_duration=total_dur,
            needs_trimming=total_dur > segment.target_duration,
            avg_content_score=sum(content_scores) / len(content_scores) if content_scores else 0.0,
            avg_style_score=sum(style_scores) / len(style_scores) if style_scores else 0.0,
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_asset_selector.py -v`
Expected: 16 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "feat(asset-selector): add per-segment selection with duration filling"
```

---

### Task 4: Style coherence score

**Files:**
- Modify: `src/pipeline/asset_selector.py`
- Modify: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing tests for `_compute_coherence`**

Add to `tests/test_asset_selector.py`:

```python
class TestStyleCoherence:
    def test_single_asset_returns_one(self):
        selector = AssetSelector()
        style = np.zeros(149, dtype=np.float32)
        style[0] = 1.0
        asset = _make_asset_record(style_embedding=style)
        assert selector._compute_coherence([asset]) == 1.0

    def test_identical_embeddings_return_one(self):
        selector = AssetSelector()
        style = np.zeros(149, dtype=np.float32)
        style[0] = 1.0
        assets = [_make_asset_record(style_embedding=style.copy()) for _ in range(3)]
        score = selector._compute_coherence(assets)
        assert abs(score - 1.0) < 0.01

    def test_mixed_embeddings(self):
        selector = AssetSelector()
        s1 = np.zeros(149, dtype=np.float32)
        s1[0] = 1.0
        s2 = np.zeros(149, dtype=np.float32)
        s2[1] = 1.0  # orthogonal to s1

        a1 = _make_asset_record(style_embedding=s1)
        a2 = _make_asset_record(style_embedding=s2)
        score = selector._compute_coherence([a1, a2])
        # dot(s1, s2) = 0.0, only one pair
        assert abs(score - 0.0) < 0.01

    def test_empty_list_returns_one(self):
        selector = AssetSelector()
        assert selector._compute_coherence([]) == 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_asset_selector.py::TestStyleCoherence -v`
Expected: FAIL — `AttributeError: 'AssetSelector' object has no attribute '_compute_coherence'`

- [ ] **Step 3: Write `_compute_coherence` implementation**

Add to `AssetSelector` class in `src/pipeline/asset_selector.py`:

```python
    def _compute_coherence(self, assets: list[AssetRecord]) -> float:
        """Compute mean pairwise style similarity across all assets."""
        style_vecs = [
            a.style_embedding for a in assets
            if a.style_embedding is not None
        ]
        if len(style_vecs) <= 1:
            return 1.0

        similarities = []
        for i in range(len(style_vecs)):
            for j in range(i + 1, len(style_vecs)):
                similarities.append(float(np.dot(style_vecs[i], style_vecs[j])))

        return sum(similarities) / len(similarities) if similarities else 1.0
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_asset_selector.py -v`
Expected: 20 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "feat(asset-selector): add style coherence score computation"
```

---

### Task 5: The `select()` method with anchor modes

**Files:**
- Modify: `src/pipeline/asset_selector.py`
- Modify: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing tests for anchor modes and `select()`**

Add to `tests/test_asset_selector.py`:

```python
from pathlib import Path


def _setup_select_mocks(assets_by_segment=None, num_assets=3):
    """Set up DB and embedding service mocks for select() tests.

    Args:
        assets_by_segment: if provided, DB returns these assets (same for all calls).
                          if None, generates num_assets default assets.
    """
    if assets_by_segment is None:
        content_emb = np.zeros(1152, dtype=np.float32)
        content_emb[0] = 1.0
        style_emb = np.zeros(149, dtype=np.float32)
        style_emb[0] = 1.0
        assets_by_segment = []
        for i in range(num_assets):
            a = _make_asset_record(
                id=uuid.uuid4(),
                filename=f"clip_{i}.mp4",
                duration_seconds=5.0,
            )
            a.content_embedding = content_emb.copy()
            a.style_embedding = style_emb.copy()
            assets_by_segment.append(a)

    db = MagicMock()
    db.search_by_content.return_value = assets_by_segment

    svc = MagicMock()
    text_emb = np.zeros(1152, dtype=np.float32)
    text_emb[0] = 1.0
    svc.embed_text.return_value = text_emb

    return db, svc


class TestSelectFirstClipMode:
    def test_hook_asset_becomes_style_anchor(self):
        """first_clip mode: hook's top asset ID is the style anchor."""
        db, svc = _setup_select_mocks()
        selector = AssetSelector()
        segments = [
            _make_segment(segment_type="hook", target_duration=3.0),
            _make_segment(segment_type="body", target_duration=20.0),
            _make_segment(segment_type="cta", target_duration=5.0),
        ]
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)

        result = selector.select(segments, style_config, db, svc)

        assert result.style_anchor_asset_id is not None
        assert len(result.segment_assets) == 3
        # Anchor should be the first asset selected for hook
        hook_assets = result.segment_assets[0].assets
        assert result.style_anchor_asset_id == hook_assets[0].id


class TestSelectReferenceClipMode:
    def test_reference_clip_uses_provided_path(self):
        """reference_clip mode: computes style from reference path."""
        db, svc = _setup_select_mocks()
        ref_style = np.zeros(149, dtype=np.float32)
        ref_style[0] = 1.0
        svc.compute_style_vector.return_value = ref_style

        selector = AssetSelector()
        segments = [_make_segment(segment_type="hook", target_duration=3.0)]
        ref_path = Path("/ref/style.mp4")
        style_config = StyleConfig(consistency=0.5, anchor_mode="reference_clip", reference_path=ref_path)

        with patch("src.pipeline.asset_selector.Path.exists", return_value=True):
            result = selector.select(segments, style_config, db, svc)

        svc.compute_style_vector.assert_called_once_with(ref_path)
        assert result.style_anchor_asset_id is None

    def test_reference_clip_none_path_raises(self):
        selector = AssetSelector()
        segments = [_make_segment()]
        style_config = StyleConfig(consistency=0.5, anchor_mode="reference_clip", reference_path=None)
        db, svc = _setup_select_mocks()

        with pytest.raises(ValueError, match="reference_path"):
            selector.select(segments, style_config, db, svc)

    def test_reference_clip_missing_file_raises(self):
        selector = AssetSelector()
        segments = [_make_segment()]
        style_config = StyleConfig(
            consistency=0.5, anchor_mode="reference_clip",
            reference_path=Path("/nonexistent/file.mp4"),
        )
        db, svc = _setup_select_mocks()

        with pytest.raises(FileNotFoundError):
            selector.select(segments, style_config, db, svc)


class TestSelectAverageMode:
    def test_average_mode_reranks(self):
        """average mode: selects content-only, computes mean style, re-ranks."""
        db, svc = _setup_select_mocks()
        selector = AssetSelector()
        segments = [
            _make_segment(segment_type="hook", target_duration=3.0),
            _make_segment(segment_type="body", target_duration=5.0),
        ]
        style_config = StyleConfig(consistency=0.4, anchor_mode="average", reference_path=None)

        result = selector.select(segments, style_config, db, svc)

        assert result.style_anchor_asset_id is None
        assert len(result.segment_assets) == 2
        assert result.style_coherence_score >= 0.0


class TestSelectIntegration:
    def test_happy_path_three_segments(self):
        """Full select with hook/body/cta returns valid structure."""
        db, svc = _setup_select_mocks(num_assets=5)
        selector = AssetSelector()
        segments = [
            _make_segment(segment_type="hook", target_duration=3.0),
            _make_segment(segment_type="body", target_duration=20.0),
            _make_segment(segment_type="cta", target_duration=5.0),
        ]
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)

        result = selector.select(segments, style_config, db, svc)

        assert len(result.segment_assets) == 3
        assert result.style_coherence_score >= 0.0
        for sa in result.segment_assets:
            assert len(sa.assets) >= 1
            assert sa.total_duration > 0

    def test_empty_segments_raises(self):
        selector = AssetSelector()
        db, svc = _setup_select_mocks()
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)

        with pytest.raises(ValueError, match="segments"):
            selector.select([], style_config, db, svc)

    def test_candidates_per_query_override(self):
        """select() param overrides instance default."""
        db, svc = _setup_select_mocks()
        selector = AssetSelector(candidates_per_query=5)
        segments = [_make_segment(segment_type="hook", target_duration=3.0)]
        style_config = StyleConfig(consistency=0.0, anchor_mode="first_clip", reference_path=None)

        selector.select(segments, style_config, db, svc, candidates_per_query=20)

        # DB should have been called with limit=20*3=60
        call_kwargs = db.search_by_content.call_args
        assert call_kwargs.kwargs.get("limit", call_kwargs[1].get("limit")) == 60
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_asset_selector.py::TestSelectFirstClipMode tests/test_asset_selector.py::TestSelectReferenceClipMode tests/test_asset_selector.py::TestSelectAverageMode tests/test_asset_selector.py::TestSelectIntegration -v`
Expected: FAIL — `AttributeError: 'AssetSelector' object has no attribute 'select'`

- [ ] **Step 3: Write `select()` implementation**

Add to `AssetSelector` class in `src/pipeline/asset_selector.py`. Also add `from pathlib import Path` to the imports:

```python
    def select(
        self,
        segments: list[ScriptSegment],
        style_config: StyleConfig,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        candidates_per_query: int | None = None,
    ) -> SelectionResult:
        """Select assets for all segments based on style config and anchor mode."""
        if not segments:
            raise ValueError("segments list must not be empty")

        k = candidates_per_query if candidates_per_query is not None else self.candidates_per_query

        if style_config.anchor_mode == "reference_clip":
            return self._select_reference_clip(segments, style_config, database, embedding_service, k)
        elif style_config.anchor_mode == "first_clip":
            return self._select_first_clip(segments, style_config, database, embedding_service, k)
        elif style_config.anchor_mode == "average":
            return self._select_average(segments, style_config, database, embedding_service, k)
        else:
            raise ValueError(f"Unknown anchor_mode: {style_config.anchor_mode}")

    def _select_first_clip(
        self,
        segments: list[ScriptSegment],
        style_config: StyleConfig,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        k: int,
    ) -> SelectionResult:
        """first_clip mode: hook's top asset sets the style anchor."""
        # Find hook segment (or first segment)
        hook_idx = 0
        for i, seg in enumerate(segments):
            if seg.segment_type == "hook":
                hook_idx = i
                break

        selected_asset_ids: set[UUID] = set()
        segment_assets_list: list[SegmentAssets] = [None] * len(segments)  # type: ignore[list-item]

        # Select hook first (content-only)
        hook_sa = self._select_for_segment(
            segment=segments[hook_idx],
            database=database,
            embedding_service=embedding_service,
            style_anchor=None,
            style_consistency=style_config.consistency,
            selected_asset_ids=selected_asset_ids,
            candidates_per_query=k,
        )
        segment_assets_list[hook_idx] = hook_sa
        style_anchor = hook_sa.assets[0].style_embedding
        style_anchor_asset_id = hook_sa.assets[0].id
        for a in hook_sa.assets:
            if a.id:
                selected_asset_ids.add(a.id)

        # Select remaining segments with style anchor
        for i, seg in enumerate(segments):
            if i == hook_idx:
                continue
            sa = self._select_for_segment(
                segment=seg,
                database=database,
                embedding_service=embedding_service,
                style_anchor=style_anchor,
                style_consistency=style_config.consistency,
                selected_asset_ids=selected_asset_ids,
                candidates_per_query=k,
            )
            segment_assets_list[i] = sa
            for a in sa.assets:
                if a.id:
                    selected_asset_ids.add(a.id)

        all_assets = [a for sa in segment_assets_list for a in sa.assets]
        coherence = self._compute_coherence(all_assets)

        return SelectionResult(
            segment_assets=segment_assets_list,
            style_anchor_asset_id=style_anchor_asset_id,
            style_coherence_score=coherence,
            anchor_mode="first_clip",
        )

    def _select_reference_clip(
        self,
        segments: list[ScriptSegment],
        style_config: StyleConfig,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        k: int,
    ) -> SelectionResult:
        """reference_clip mode: style anchor from external reference file."""
        if style_config.reference_path is None:
            raise ValueError(
                "reference_clip mode requires reference_path, got None"
            )
        if not Path(style_config.reference_path).exists():
            raise FileNotFoundError(
                f"Reference clip not found: {style_config.reference_path}"
            )

        style_anchor = embedding_service.compute_style_vector(style_config.reference_path)

        selected_asset_ids: set[UUID] = set()
        segment_assets_list: list[SegmentAssets] = []

        for seg in segments:
            sa = self._select_for_segment(
                segment=seg,
                database=database,
                embedding_service=embedding_service,
                style_anchor=style_anchor,
                style_consistency=style_config.consistency,
                selected_asset_ids=selected_asset_ids,
                candidates_per_query=k,
            )
            segment_assets_list.append(sa)
            for a in sa.assets:
                if a.id:
                    selected_asset_ids.add(a.id)

        all_assets = [a for sa in segment_assets_list for a in sa.assets]
        coherence = self._compute_coherence(all_assets)

        return SelectionResult(
            segment_assets=segment_assets_list,
            style_anchor_asset_id=None,
            style_coherence_score=coherence,
            anchor_mode="reference_clip",
            reference_path=style_config.reference_path,
        )

    def _select_average(
        self,
        segments: list[ScriptSegment],
        style_config: StyleConfig,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        k: int,
    ) -> SelectionResult:
        """average mode: content-only first pass, compute mean style, re-rank cached candidates."""
        # First pass: fetch candidates and select content-only (larger pool)
        # Cache candidates per segment for re-ranking
        per_segment_candidates: list[tuple[ScriptSegment, list[np.ndarray], list[AssetRecord]]] = []
        first_pass_picks: list[AssetRecord] = []

        for seg in segments:
            query_embeddings = [
                embedding_service.embed_text(q) for q in seg.visual_search_queries
            ]
            candidates: dict[UUID, AssetRecord] = {}
            for q_emb in query_embeddings:
                results = database.search_by_content(
                    embedding=q_emb, limit=k * 5 * 3
                )
                for asset in results:
                    if asset.id is not None and asset.id not in candidates:
                        if asset.content_embedding is not None:
                            candidates[asset.id] = asset
                        else:
                            logger.warning("Skipping asset %s: missing content_embedding", asset.id)

            valid = list(candidates.values())
            if not valid:
                raise ValueError(f"No assets found for segment '{seg.segment_text[:50]}'")

            per_segment_candidates.append((seg, query_embeddings, valid))

            # Content-only pick for mean style computation
            scored = [
                (self._score_candidate(a, query_embeddings, None, style_config.consistency,
                                       seg.target_duration, set()), a)
                for a in valid
            ]
            scored.sort(key=lambda x: x[0], reverse=True)
            first_pass_picks.append(scored[0][1])

        # Compute mean style anchor from first-pass top picks
        style_vecs = [
            a.style_embedding for a in first_pass_picks
            if a.style_embedding is not None
        ]
        if style_vecs:
            mean_style = np.mean(style_vecs, axis=0).astype(np.float32)
            norm = np.linalg.norm(mean_style)
            if norm > 0:
                mean_style = mean_style / norm
        else:
            mean_style = None

        # Second pass: re-rank cached candidates with style anchor
        selected_asset_ids: set[UUID] = set()
        segment_assets_list: list[SegmentAssets] = []
        for seg, query_embeddings, valid in per_segment_candidates:
            scored = [
                (self._score_candidate(a, query_embeddings, mean_style,
                                       style_config.consistency, seg.target_duration,
                                       selected_asset_ids), a)
                for a in valid
            ]
            scored.sort(key=lambda x: x[0], reverse=True)

            # Fill duration
            picked: list[tuple[float, AssetRecord]] = []
            total_dur = 0.0
            used_in_segment: set[UUID] = set()
            for score, asset in scored:
                if asset.id in used_in_segment:
                    continue
                picked.append((score, asset))
                used_in_segment.add(asset.id)
                total_dur += asset.duration_seconds or 0.0
                if total_dur >= seg.target_duration:
                    break

            assets = [a for _, a in picked]
            content_scores = [
                max(float(np.dot(q, a.content_embedding)) for q in query_embeddings)
                for a in assets
            ]
            style_scores = [
                float(np.dot(mean_style, a.style_embedding))
                if mean_style is not None and a.style_embedding is not None else 0.0
                for a in assets
            ]

            segment_assets_list.append(SegmentAssets(
                segment=seg,
                assets=assets,
                total_duration=total_dur,
                needs_trimming=total_dur > seg.target_duration,
                avg_content_score=sum(content_scores) / len(content_scores) if content_scores else 0.0,
                avg_style_score=sum(style_scores) / len(style_scores) if style_scores else 0.0,
            ))
            for a in assets:
                if a.id:
                    selected_asset_ids.add(a.id)

        all_assets = [a for sa in segment_assets_list for a in sa.assets]
        coherence = self._compute_coherence(all_assets)

        return SelectionResult(
            segment_assets=segment_assets_list,
            style_anchor_asset_id=None,
            style_coherence_score=coherence,
            anchor_mode="average",
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_asset_selector.py -v`
Expected: 28 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "feat(asset-selector): add select() with first_clip, reference_clip, and average anchor modes"
```

---

### Task 6: Preview method

**Files:**
- Modify: `src/pipeline/asset_selector.py`
- Modify: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing tests for `preview()`**

Add to `tests/test_asset_selector.py`:

```python
class TestPreview:
    def _make_result(self, coherence=0.75, anchor_mode="first_clip",
                     anchor_id=None, reuse=False, reference_path=None):
        """Build a SelectionResult for preview testing."""
        style = np.zeros(149, dtype=np.float32)
        style[0] = 1.0
        shared_id = uuid.uuid4()

        seg1 = _make_segment(segment_type="hook", target_duration=3.0)
        a1 = _make_asset_record(
            id=shared_id if reuse else uuid.uuid4(),
            filename="hook_clip.mp4", duration_seconds=3.2,
            style_embedding=style,
        )
        sa1 = SegmentAssets(
            segment=seg1, assets=[a1], total_duration=3.2,
            needs_trimming=True, avg_content_score=0.82, avg_style_score=0.75,
        )

        seg2 = _make_segment(segment_type="body", target_duration=20.0)
        a2 = _make_asset_record(
            id=shared_id if reuse else uuid.uuid4(),
            filename="body_clip.mp4", duration_seconds=20.0,
            style_embedding=style,
        )
        sa2 = SegmentAssets(
            segment=seg2, assets=[a2], total_duration=20.0,
            needs_trimming=False, avg_content_score=0.79, avg_style_score=0.71,
        )

        return SelectionResult(
            segment_assets=[sa1, sa2],
            style_anchor_asset_id=anchor_id if anchor_id is not None else (a1.id if anchor_mode == "first_clip" else None),
            style_coherence_score=coherence,
            anchor_mode=anchor_mode,
            reference_path=reference_path,
        )

    def test_preview_includes_segments(self):
        selector = AssetSelector()
        result = self._make_result()
        text = selector.preview(result)
        assert "hook" in text.lower()
        assert "body" in text.lower()
        assert "hook_clip.mp4" in text
        assert "body_clip.mp4" in text

    def test_preview_coherence_labels(self):
        selector = AssetSelector()
        for score, label in [(0.85, "excellent"), (0.75, "good"), (0.6, "mixed"), (0.3, "inconsistent")]:
            result = self._make_result(coherence=score)
            text = selector.preview(result)
            assert label in text.lower()

    def test_preview_reuse_warning(self):
        selector = AssetSelector()
        result = self._make_result(reuse=True)
        text = selector.preview(result)
        assert "reuse" in text.lower() or "reused" in text.lower()

    def test_preview_needs_trimming(self):
        selector = AssetSelector()
        result = self._make_result()
        text = selector.preview(result)
        assert "trimming" in text.lower() or "trim" in text.lower()

    def test_preview_reference_clip_mode(self):
        selector = AssetSelector()
        ref = Path("/ref/style.mp4")
        result = self._make_result(anchor_mode="reference_clip", reference_path=ref)
        text = selector.preview(result)
        assert "reference_clip" in text
        assert str(ref) in text

    def test_preview_average_mode(self):
        selector = AssetSelector()
        result = self._make_result(anchor_mode="average")
        text = selector.preview(result)
        assert "average" in text
        assert "computed mean" in text.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_asset_selector.py::TestPreview -v`
Expected: FAIL — `AttributeError: 'AssetSelector' object has no attribute 'preview'`

- [ ] **Step 3: Write `preview()` implementation**

Add to `AssetSelector` class in `src/pipeline/asset_selector.py`:

```python
    def preview(self, result: SelectionResult) -> str:
        """Human-readable summary of selection results."""
        lines = ["=== Asset Selection Preview ===", ""]

        all_asset_ids: list[UUID] = []
        for i, sa in enumerate(result.segment_assets, 1):
            seg = sa.segment
            status = f"target: {seg.target_duration:.1f}s, filled: {sa.total_duration:.1f}s"
            if sa.needs_trimming:
                status += " (needs trimming)"
            lines.append(f"Segment {i} [{seg.segment_type}] — {status}")
            for j, asset in enumerate(sa.assets, 1):
                dur = asset.duration_seconds or 0.0
                lines.append(
                    f"  {j}. {asset.filename} ({dur:.1f}s) "
                    f"content={sa.avg_content_score:.2f} style={sa.avg_style_score:.2f}"
                )
                if asset.id:
                    all_asset_ids.append(asset.id)
            lines.append("")

        # Style anchor — differentiate by mode
        if result.anchor_mode == "first_clip":
            anchor_name = None
            for sa in result.segment_assets:
                for a in sa.assets:
                    if a.id == result.style_anchor_asset_id:
                        anchor_name = a.filename
                        break
                if anchor_name:
                    break
            lines.append(f"Style anchor: {anchor_name or str(result.style_anchor_asset_id)} (first_clip mode)")
        elif result.anchor_mode == "reference_clip":
            lines.append(f"Style anchor: {result.reference_path} (reference_clip mode)")
        elif result.anchor_mode == "average":
            n = sum(len(sa.assets) for sa in result.segment_assets)
            lines.append(f"Style anchor: computed mean of {n} assets (average mode)")

        # Coherence
        score = result.style_coherence_score
        if score >= 0.8:
            label = "excellent"
        elif score >= 0.7:
            label = "good"
        elif score >= 0.5:
            label = "mixed"
        else:
            label = "inconsistent"
        lines.append(f"Style coherence: {score:.2f} — {label}")

        # Reuse
        unique_ids = set(all_asset_ids)
        total = len(all_asset_ids)
        reused = total - len(unique_ids)
        reuse_note = f" ({reused} reused across segments)" if reused > 0 else ""
        lines.append(f"Total assets: {total}{reuse_note}")

        return "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_asset_selector.py -v`
Expected: 34 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "feat(asset-selector): add preview() for human-readable selection summary"
```

---

### Task 7: Exports and final integration

**Files:**
- Modify: `src/pipeline/__init__.py`
- Modify: `tests/test_asset_selector.py` (verify imports work from pipeline)

- [ ] **Step 1: Write failing test for pipeline imports**

Add to `tests/test_asset_selector.py`:

```python
class TestPipelineExports:
    def test_importable_from_pipeline(self):
        from src.pipeline import AssetSelector, SegmentAssets, SelectionResult
        assert AssetSelector is not None
        assert SegmentAssets is not None
        assert SelectionResult is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_asset_selector.py::TestPipelineExports -v`
Expected: FAIL — `ImportError: cannot import name 'AssetSelector' from 'src.pipeline'`

- [ ] **Step 3: Update `src/pipeline/__init__.py`**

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
    "SelectionResult",
    "Stage1Pipeline",
    "StyleConfig",
]
```

- [ ] **Step 4: Run ALL tests to verify everything passes**

Run: `pytest tests/test_asset_selector.py -v`
Expected: 35 PASSED

Also run existing tests to verify no regressions:
Run: `pytest tests/test_brief_processor.py -v`
Expected: All existing tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/__init__.py tests/test_asset_selector.py
git commit -m "feat(asset-selector): add pipeline exports for AssetSelector, SegmentAssets, SelectionResult"
```
