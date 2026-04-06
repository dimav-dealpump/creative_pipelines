# Optional Tag Filtering Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire user-provided tags through CLI → data models → asset selector as optional pre-filters with soft fallback.

**Architecture:** Add `tags` field to `CreativeBrief` and `StyleConfig` dataclasses. Extract candidate fetching in `AssetSelector` into a `_fetch_candidates()` helper that applies tag filters with soft fallback (retry unfiltered if < 3 candidates). Add `--tags` CLI argument.

**Tech Stack:** Python dataclasses, argparse, PostgreSQL array overlap (`&&`), pytest + unittest.mock

**Spec:** `docs/superpowers/specs/2026-03-25-tag-filtering-design.md`

---

### Task 1: Add `tags` field to data models

**Files:**
- Modify: `src/pipeline/brief_processor.py:22-38` (CreativeBrief dataclass)
- Modify: `src/pipeline/brief_processor.py:95-100` (StyleConfig dataclass)
- Modify: `src/pipeline/brief_processor.py:166-176` (BriefProcessor.process — StyleConfig construction)
- Test: `tests/test_brief_processor.py`

- [ ] **Step 1: Write failing tests for tags on CreativeBrief and StyleConfig**

Add to `tests/test_brief_processor.py`:

```python
class TestTagsField:
    def test_creative_brief_tags_default_empty(self):
        brief = CreativeBrief(hook_text="h", body_text="b", cta_text="c", creative_direction="d")
        assert brief.tags == []

    def test_creative_brief_tags_set(self):
        brief = CreativeBrief(hook_text="h", body_text="b", cta_text="c", creative_direction="d", tags=["fashion", "beauty"])
        assert brief.tags == ["fashion", "beauty"]

    def test_style_config_tags_default_empty(self):
        config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)
        assert config.tags == []

    def test_style_config_tags_set(self):
        config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None, tags=["fashion"])
        assert config.tags == ["fashion"]

    def test_process_passes_tags_to_style_config(self):
        """Tags from CreativeBrief are passed through to StyleConfig."""
        from unittest.mock import MagicMock
        provider = MagicMock()
        provider.call.return_value = (
            {
                "full_script": "Test script",
                "segments": [{
                    "segment_text": "Hook text",
                    "segment_type": "hook",
                    "target_duration": 5.0,
                    "visual_search_queries": ["person walking", "outdoor scene"],
                    "visual_style_hint": "warm tones",
                }],
            },
            0.01,
        )
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(hook_text="h", body_text="b", cta_text="c", creative_direction="d", duration_target=5, tags=["fashion", "beauty"])
        result = processor.process(brief)
        assert result.style_config.tags == ["fashion", "beauty"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py::TestTagsField -v`
Expected: FAIL — `TypeError: __init__() got an unexpected keyword argument 'tags'`

- [ ] **Step 3: Add `tags` field to CreativeBrief, StyleConfig, and wire in process()**

In `src/pipeline/brief_processor.py`:

Add to `CreativeBrief` (after `output_path` field, line ~38):
```python
    tags: list[str] = field(default_factory=list)
```

Note: `CreativeBrief` uses default values not `field()` for most fields. You need to add `from dataclasses import dataclass, field` import (check if `field` is already imported). Actually, looking at the imports on line 5: `from dataclasses import dataclass` — you need to add `field` to this import.

Update line 5:
```python
from dataclasses import dataclass, field
```

Add to `StyleConfig` (after `reference_path` field, line ~100):
```python
    tags: list[str] = field(default_factory=list)
```

In `BriefProcessor.process()`, update the `StyleConfig` construction (around line 170-174):
```python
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

Run: `pytest tests/test_brief_processor.py::TestTagsField -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Run full brief_processor test suite to check no regressions**

Run: `pytest tests/test_brief_processor.py -v`
Expected: All existing tests PASS

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor.py
git commit -m "feat: add tags field to CreativeBrief and StyleConfig"
```

---

### Task 2: Extract `_fetch_candidates()` helper and add tag filtering to AssetSelector

**Files:**
- Modify: `src/pipeline/asset_selector.py:1-16` (add MIN_TAG_CANDIDATES constant)
- Modify: `src/pipeline/asset_selector.py:124-174` (extract _fetch_candidates, update _select_for_segment)
- Modify: `src/pipeline/asset_selector.py:411-481` (_select_average to use _fetch_candidates)
- Test: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing tests for tag filtering**

Add to `tests/test_asset_selector.py`:

```python
from src.pipeline.asset_selector import MIN_TAG_CANDIDATES


class TestTagFiltering:
    def test_tags_passed_to_search(self):
        """When tags are provided, search_by_content is called with filters."""
        selector = AssetSelector()
        segment = _make_segment(target_duration=3.0)
        asset = _make_asset_record(duration_seconds=5.0)
        asset.content_embedding = np.zeros(1152, dtype=np.float32)
        asset.content_embedding[0] = 1.0

        db = MagicMock()
        db.search_by_content.return_value = [asset]
        svc = _mock_embedding_service()

        selector._select_for_segment(
            segment=segment, database=db, embedding_service=svc,
            style_anchor=None, style_consistency=0.0,
            selected_asset_ids=set(), candidates_per_query=10,
            tags=["fashion", "beauty"],
        )
        # First call should have filters with tags
        first_call = db.search_by_content.call_args_list[0]
        assert first_call.kwargs.get("filters") == {"tags": ["fashion", "beauty"]}

    def test_no_tags_no_filter(self):
        """When tags are empty, search_by_content is called without filters."""
        selector = AssetSelector()
        segment = _make_segment(target_duration=3.0)
        asset = _make_asset_record(duration_seconds=5.0)
        asset.content_embedding = np.zeros(1152, dtype=np.float32)
        asset.content_embedding[0] = 1.0

        db = MagicMock()
        db.search_by_content.return_value = [asset]
        svc = _mock_embedding_service()

        selector._select_for_segment(
            segment=segment, database=db, embedding_service=svc,
            style_anchor=None, style_consistency=0.0,
            selected_asset_ids=set(), candidates_per_query=10,
            tags=[],
        )
        first_call = db.search_by_content.call_args_list[0]
        assert first_call.kwargs.get("filters") is None

    def test_fallback_when_too_few_filtered_results(self, caplog):
        """When filtered search returns < MIN_TAG_CANDIDATES, falls back to unfiltered."""
        import logging
        selector = AssetSelector()
        segment = _make_segment(target_duration=3.0)

        good_asset = _make_asset_record(duration_seconds=5.0, filename="good.mp4")
        good_asset.content_embedding = np.zeros(1152, dtype=np.float32)
        good_asset.content_embedding[0] = 1.0

        db = MagicMock()
        # First calls (filtered) return empty, fallback calls return assets
        call_count = 0
        def side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if "filters" in kwargs and kwargs["filters"]:
                return []  # filtered returns nothing
            return [good_asset]  # unfiltered returns asset
        db.search_by_content.side_effect = side_effect
        svc = _mock_embedding_service()

        with caplog.at_level(logging.WARNING):
            sa = selector._select_for_segment(
                segment=segment, database=db, embedding_service=svc,
                style_anchor=None, style_consistency=0.0,
                selected_asset_ids=set(), candidates_per_query=10,
                tags=["nonexistent_tag"],
            )

        assert len(sa.assets) >= 1
        assert "tag filter" in caplog.text.lower() or "fallback" in caplog.text.lower() or "too few" in caplog.text.lower()

    def test_tags_work_in_select_first_clip_mode(self):
        """Tags flow through select() in first_clip mode."""
        db, svc = _setup_select_mocks(num_assets=5)
        selector = AssetSelector()
        segments = [
            _make_segment(segment_type="hook", target_duration=3.0),
            _make_segment(segment_type="body", target_duration=5.0),
        ]
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None, tags=["fashion"])
        result = selector.select(segments, style_config, db, svc)
        # Verify filters were passed (num_assets=5 > MIN_TAG_CANDIDATES so no fallback)
        for call in db.search_by_content.call_args_list:
            assert call.kwargs.get("filters") == {"tags": ["fashion"]}

    def test_tags_work_in_select_reference_clip_mode(self):
        """Tags flow through select() in reference_clip mode."""
        db, svc = _setup_select_mocks(num_assets=5)
        ref_style = np.zeros(149, dtype=np.float32)
        ref_style[0] = 1.0
        svc.compute_style_vector.return_value = ref_style
        selector = AssetSelector()
        segments = [_make_segment(segment_type="hook", target_duration=3.0)]
        ref_path = Path("/ref/style.mp4")
        style_config = StyleConfig(consistency=0.5, anchor_mode="reference_clip", reference_path=ref_path, tags=["fashion"])
        with patch("src.pipeline.asset_selector.Path.exists", return_value=True):
            result = selector.select(segments, style_config, db, svc)
        for call in db.search_by_content.call_args_list:
            assert call.kwargs.get("filters") == {"tags": ["fashion"]}

    def test_tags_work_in_select_average_mode(self):
        """Tags flow through select() in average mode."""
        db, svc = _setup_select_mocks(num_assets=5)
        selector = AssetSelector()
        segments = [
            _make_segment(segment_type="hook", target_duration=3.0),
            _make_segment(segment_type="body", target_duration=5.0),
        ]
        style_config = StyleConfig(consistency=0.4, anchor_mode="average", reference_path=None, tags=["beauty"])
        result = selector.select(segments, style_config, db, svc)
        for call in db.search_by_content.call_args_list:
            assert call.kwargs.get("filters") == {"tags": ["beauty"]}

    def test_tags_default_empty_backward_compatible(self):
        """StyleConfig without tags works (backward compatible)."""
        db, svc = _setup_select_mocks()
        selector = AssetSelector()
        segments = [_make_segment(segment_type="hook", target_duration=3.0)]
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)
        result = selector.select(segments, style_config, db, svc)
        assert len(result.segment_assets) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_asset_selector.py::TestTagFiltering -v`
Expected: FAIL — `ImportError: cannot import name 'MIN_TAG_CANDIDATES'` and `TypeError: _select_for_segment() got an unexpected keyword argument 'tags'`

- [ ] **Step 3: Implement tag filtering in AssetSelector**

In `src/pipeline/asset_selector.py`:

**Add constant after imports (around line 15):**
```python
MIN_TAG_CANDIDATES = 3
```

**Add `_fetch_candidates()` helper method** to `AssetSelector` class (add before `_select_for_segment`):
```python
    def _fetch_candidates(
        self,
        query_embeddings: list[np.ndarray],
        database: AssetDatabase,
        limit: int,
        tags: list[str] | None = None,
    ) -> dict[UUID, AssetRecord]:
        """Fetch candidate assets via content search, with optional tag filter + fallback."""
        filters = {"tags": tags} if tags else None
        candidates: dict[UUID, AssetRecord] = {}
        for q_emb in query_embeddings:
            results = database.search_by_content(
                embedding=q_emb, limit=limit, filters=filters,
            )
            for asset in results:
                if asset.id is not None and asset.id not in candidates:
                    candidates[asset.id] = asset

        # Soft fallback: if tags were used but too few candidates, retry without filter
        if tags and len(candidates) < MIN_TAG_CANDIDATES:
            logger.warning(
                "Tag filter %s returned only %d candidates (need %d), falling back to unfiltered search",
                tags, len(candidates), MIN_TAG_CANDIDATES,
            )
            candidates.clear()
            for q_emb in query_embeddings:
                results = database.search_by_content(embedding=q_emb, limit=limit)
                for asset in results:
                    if asset.id is not None and asset.id not in candidates:
                        candidates[asset.id] = asset

        return candidates
```

**Update `_select_for_segment()`** — add `tags` parameter and replace inline candidate fetching with `_fetch_candidates()`:

Change the signature (line ~124) to:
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
        tags: list[str] | None = None,
    ) -> SegmentAssets:
```

Replace the candidate fetching block (lines ~139-149):
```python
        query_embeddings = [
            embedding_service.embed_text(q) for q in segment.visual_search_queries
        ]
        candidates = self._fetch_candidates(
            query_embeddings=query_embeddings,
            database=database,
            limit=candidates_per_query * 3,
            tags=tags,
        )
```

**Important:** The existing `valid` list construction and warning log (lines ~151-157) must remain unchanged after this block. It iterates `candidates.values()`, filters out assets with `None` content_embedding, and logs warnings for skipped assets. The variable name `candidates` matches what `_fetch_candidates()` returns, so lines 151-157 continue to work as-is. Do NOT remove them.

**Update `_select_first_clip()`** — pass tags through to `_select_for_segment()`:

All calls to `_select_for_segment` in this method need `tags=style_config.tags or None`:
```python
        hook_sa = self._select_for_segment(
            segment=segments[hook_idx], database=database, embedding_service=embedding_service,
            style_anchor=None, style_consistency=style_config.consistency,
            selected_asset_ids=selected_asset_ids, candidates_per_query=k,
            tags=style_config.tags or None,
        )
```
And:
```python
            sa = self._select_for_segment(
                segment=seg, database=database, embedding_service=embedding_service,
                style_anchor=style_anchor, style_consistency=style_config.consistency,
                selected_asset_ids=selected_asset_ids, candidates_per_query=k,
                tags=style_config.tags or None,
            )
```

**Update `_select_reference_clip()`** — same pattern:
```python
            sa = self._select_for_segment(
                segment=seg, database=database, embedding_service=embedding_service,
                style_anchor=style_anchor, style_consistency=style_config.consistency,
                selected_asset_ids=selected_asset_ids, candidates_per_query=k,
                tags=style_config.tags or None,
            )
```

**Update `_select_average()`** — this method has its own inline `search_by_content` calls. Replace them with `_fetch_candidates()`:

Replace the candidate fetching loop (lines ~424-438):
```python
        for seg in segments:
            query_embeddings = [
                embedding_service.embed_text(q) for q in seg.visual_search_queries
            ]
            candidates = self._fetch_candidates(
                query_embeddings=query_embeddings,
                database=database,
                limit=k * 5,
                tags=style_config.tags or None,
            )
            valid = [a for a in candidates.values() if a.content_embedding is not None]
            if not valid:
                raise ValueError(f"No assets found for segment '{seg.segment_text[:50]}'")

            per_segment_candidates.append((seg, query_embeddings, valid))
```

- [ ] **Step 4: Run tag filtering tests to verify they pass**

Run: `pytest tests/test_asset_selector.py::TestTagFiltering -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Run full asset_selector test suite to check no regressions**

Run: `pytest tests/test_asset_selector.py -v`
Expected: All existing tests PASS

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "feat: add optional tag filtering with soft fallback to asset selector"
```

---

### Task 3: Add `--tags` CLI argument

**Files:**
- Modify: `src/cli.py:225-243` (generate parser arguments)
- Modify: `src/cli.py:467-491` (cmd_generate function)
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing test for --tags argument**

Add to `tests/test_cli.py`:

```python
class TestTagsParsing:
    def test_tags_parsed_from_comma_separated(self):
        parser = build_parser()
        args = parser.parse_args(["generate", "--brief", "test brief", "--tags", "fashion,beauty,lifestyle_outdoor"])
        assert args.tags == "fashion,beauty,lifestyle_outdoor"

    def test_tags_default_none(self):
        parser = build_parser()
        args = parser.parse_args(["generate", "--brief", "test brief"])
        assert args.tags is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli.py::TestTagsParsing -v`
Expected: FAIL — `error: unrecognized arguments: --tags`

- [ ] **Step 3: Add --tags argument and wire into CreativeBrief**

In `src/cli.py`, after line 243 (after `--output` argument):
```python
    gen_parser.add_argument("--tags", default=None, help="Comma-separated tags to filter assets (e.g. fashion,beauty).")
```

In `cmd_generate()` (around line 476), add tag parsing before `CreativeBrief` construction:
```python
    # Parse tags
    tag_list = []
    if args.tags:
        tag_list = [t.strip() for t in args.tags.split(",") if t.strip()]
```

Update the `CreativeBrief(...)` construction to include tags:
```python
    brief = CreativeBrief(
        brief_text=args.brief,
        hook_text=args.hook or "",
        body_text=args.body or "",
        cta_text=args.cta or "",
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
        tags=tag_list,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cli.py::TestTagsParsing -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Run full test suite**

Run: `pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add src/cli.py tests/test_cli.py
git commit -m "feat: add --tags CLI argument for optional asset tag filtering"
```

---

### Task 4: Add future work note about tag standardization

**Files:**
- Modify: `src/assets/ingest.py:25-42` (add comment near AUTO_TAG_DESCRIPTIONS)

- [ ] **Step 1: Add TODO comment**

In `src/assets/ingest.py`, above `AUTO_TAG_DESCRIPTIONS` (line 25-26), update the comment:

```python
# Predefined scene description tags for auto-tagging
# TODO: Standardize into a canonical tag registry (dict/enum) to prevent
# semantic duplicates (e.g. "fashion" vs "fashion_style" vs "clothing").
# See docs/superpowers/specs/2026-03-25-tag-filtering-design.md "Out of scope".
AUTO_TAG_DESCRIPTIONS = [
```

- [ ] **Step 2: Run full test suite to verify no regressions**

Run: `pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 3: Commit**

```bash
git add src/assets/ingest.py
git commit -m "chore: add TODO for tag standardization"
```
