# Multi-Clip Shot Fill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When a single clip can't fill a shot's duration in aligned mode, select additional clips from the same candidate pool until the shot is covered — eliminating freeze-frame gaps.

**Architecture:** Modify `_select_for_shot()` to return a list of `(asset, trim_spec, scores)` tuples instead of a single tuple. The fill loop picks clips from the already-scored candidate pool until `remaining < MIN_FILL_DURATION`. `_select_for_shot_plan()` unpacks the multi-clip results into the existing parallel arrays. No downstream changes needed — `stage2`, `composer`, and UI already iterate parallel lists.

**Tech Stack:** Python, numpy, pytest

**Spec:** `docs/superpowers/specs/2026-04-16-multi-clip-shot-fill-design.md`

---

### File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `src/pipeline/asset_selector.py` | Modify (lines 409-611) | Multi-clip fill logic in `_select_for_shot()` + unpacking in `_select_for_shot_plan()` |
| `tests/pipeline/test_asset_selector_per_shot.py` | Modify | New tests for multi-clip fill; existing tests stay green |

---

### Task 1: Test — clip shorter than shot triggers multi-clip fill

**Files:**
- Modify: `tests/pipeline/test_asset_selector_per_shot.py`

- [ ] **Step 1: Write the failing test**

Add at the end of `tests/pipeline/test_asset_selector_per_shot.py`:

```python
def test_multi_clip_fill_when_clip_shorter_than_shot():
    """When the best clip is shorter than the shot, additional clips fill the gap."""
    import uuid

    a1_id = uuid.uuid4()
    a2_id = uuid.uuid4()
    a3_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    # All clips are 2s — shot is 4s, so needs 2 clips
    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0  # best match
    a2_emb = np.zeros(1152, dtype=np.float32)
    a2_emb[0] = 0.8
    a2_emb[1] = 0.6
    a3_emb = np.zeros(1152, dtype=np.float32)
    a3_emb[2] = 1.0  # worst match

    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb, dur=2.0)
    asset_a2 = _fake_asset_with_embedding(a2_id, a2_emb, dur=2.0)
    asset_a3 = _fake_asset_with_embedding(a3_id, a3_emb, dur=2.0)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1, asset_a2, asset_a3]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb

    seg = ScriptSegment(
        segment_text="long narration here", segment_type="body", target_duration=4.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=4.0, narration_excerpt="long narration here", visual_queries=["product"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    # Should have 2 clips for the single 4s shot
    assert len(sa.assets) == 2, f"Expected 2 clips, got {len(sa.assets)}"
    assert len(sa.clip_trim_specs) == 2
    # Total trim duration should cover the shot
    total_trim = sum(t.duration_sec for t in sa.clip_trim_specs)
    assert abs(total_trim - 4.0) < 0.01, f"Expected ~4.0s total trim, got {total_trim}"
    # Each trim spec should be clamped to actual clip duration (2.0s)
    for spec in sa.clip_trim_specs:
        assert spec.duration_sec <= 2.0 + 0.01
    # shots list should repeat the same shot for both clips
    assert sa.shots is not None
    assert len(sa.shots) == 2
    assert sa.shots[0].index == sa.shots[1].index == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/pipeline/test_asset_selector_per_shot.py::test_multi_clip_fill_when_clip_shorter_than_shot -v`
Expected: FAIL — currently only 1 clip is selected (trim_spec has `duration_sec=4.0` exceeding clip's 2.0s)

- [ ] **Step 3: Commit failing test**

```bash
git add tests/pipeline/test_asset_selector_per_shot.py
git commit -m "test: add failing test for multi-clip shot fill"
```

---

### Task 2: Test — single clip sufficient (regression)

**Files:**
- Modify: `tests/pipeline/test_asset_selector_per_shot.py`

- [ ] **Step 1: Write the test**

Add at the end of the test file:

```python
def test_single_clip_sufficient_no_fill():
    """When clip duration >= shot duration, no fill clips are added (regression)."""
    import uuid

    a1_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0

    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb, dur=5.0)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb

    seg = ScriptSegment(
        segment_text="short narration", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=2.0, narration_excerpt="short narration", visual_queries=["product"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    assert len(sa.assets) == 1
    assert len(sa.clip_trim_specs) == 1
    assert sa.clip_trim_specs[0].duration_sec == pytest.approx(2.0, abs=0.01)
```

- [ ] **Step 2: Run test to verify it passes** (existing behavior handles this)

Run: `pytest tests/pipeline/test_asset_selector_per_shot.py::test_single_clip_sufficient_no_fill -v`
Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add tests/pipeline/test_asset_selector_per_shot.py
git commit -m "test: regression test for single-clip shots (no fill needed)"
```

---

### Task 3: Test — pool exhaustion logs warning

**Files:**
- Modify: `tests/pipeline/test_asset_selector_per_shot.py`

- [ ] **Step 1: Write the test**

Add at the end of the test file:

```python
def test_multi_clip_fill_pool_exhaustion_logs_warning(caplog):
    """When candidates are exhausted before shot is filled, log a warning."""
    import uuid
    import logging

    a1_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0

    # Only one 2s clip for a 5s shot
    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb, dur=2.0)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb

    seg = ScriptSegment(
        segment_text="very long narration", segment_type="body", target_duration=5.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=5.0, narration_excerpt="very long narration", visual_queries=["product"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    with caplog.at_level(logging.WARNING, logger="src.pipeline.asset_selector"):
        result = selector.select(
            segments=[seg], database=fake_db, embedding_service=fake_emb,
            style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
            shot_plan=plan,
        )

    sa = result.segment_assets[0]
    # Should pick the one clip available
    assert len(sa.assets) == 1
    assert sa.clip_trim_specs[0].duration_sec == pytest.approx(2.0, abs=0.01)
    # total_duration reflects actual coverage, not requested
    assert sa.total_duration == pytest.approx(2.0, abs=0.01)
    # Warning should mention the gap
    assert any("fill" in r.message.lower() or "gap" in r.message.lower() or "exhaust" in r.message.lower() for r in caplog.records)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/pipeline/test_asset_selector_per_shot.py::test_multi_clip_fill_pool_exhaustion_logs_warning -v`
Expected: FAIL — no warning emitted today, and `total_duration` is `5.0` (shot duration) not `2.0` (actual clip duration)

- [ ] **Step 3: Commit failing test**

```bash
git add tests/pipeline/test_asset_selector_per_shot.py
git commit -m "test: add failing test for pool exhaustion warning in shot fill"
```

---

### Task 4: Test — small residual absorbed (< MIN_FILL_DURATION)

**Files:**
- Modify: `tests/pipeline/test_asset_selector_per_shot.py`

- [ ] **Step 1: Write the test**

Add at the end of the test file:

```python
def test_multi_clip_fill_small_residual_absorbed():
    """Remaining duration < 0.3s after fills should not add another clip."""
    import uuid

    a1_id = uuid.uuid4()
    a2_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0
    a2_emb = np.zeros(1152, dtype=np.float32)
    a2_emb[0] = 0.8
    a2_emb[1] = 0.6

    # Shot is 3.0s, clip1=2.0s, clip2=2.0s → after clip1, remaining=1.0s → pick clip2
    # But let's make shot=2.2s, clip=2.0s → remaining 0.2s < 0.3s → should NOT pick another
    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb, dur=2.0)
    asset_a2 = _fake_asset_with_embedding(a2_id, a2_emb, dur=2.0)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1, asset_a2]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb

    seg = ScriptSegment(
        segment_text="narration", segment_type="hook", target_duration=2.2,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=2.2, narration_excerpt="narration", visual_queries=["product"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    # Should only pick 1 clip — the 0.2s residual is below MIN_FILL_DURATION
    assert len(sa.assets) == 1
    # trim_spec duration should be clamped to clip duration (2.0), not shot (2.2)
    assert sa.clip_trim_specs[0].duration_sec == pytest.approx(2.0, abs=0.01)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/pipeline/test_asset_selector_per_shot.py::test_multi_clip_fill_small_residual_absorbed -v`
Expected: FAIL — today the trim spec has `duration_sec=2.2` (shot duration) not `2.0` (clip duration)

- [ ] **Step 3: Commit failing test**

```bash
git add tests/pipeline/test_asset_selector_per_shot.py
git commit -m "test: add failing test for small residual absorption in shot fill"
```

---

### Task 5: Test — multi-shot segment with mixed fill needs

**Files:**
- Modify: `tests/pipeline/test_asset_selector_per_shot.py`

- [ ] **Step 1: Write the test**

Add at the end of the test file:

```python
def test_multi_shot_segment_mixed_fill():
    """Segment with 2 shots: shot 0 needs fill, shot 1 doesn't. Verify parallel arrays."""
    import uuid

    a1_id = uuid.uuid4()
    a2_id = uuid.uuid4()
    a3_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0
    a2_emb = np.zeros(1152, dtype=np.float32)
    a2_emb[0] = 0.8
    a2_emb[1] = 0.6
    a3_emb = np.zeros(1152, dtype=np.float32)
    a3_emb[0] = 0.7
    a3_emb[2] = 0.7

    # a1, a2 are 2s clips; a3 is 5s
    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb, dur=2.0)
    asset_a2 = _fake_asset_with_embedding(a2_id, a2_emb, dur=2.0)
    asset_a3 = _fake_asset_with_embedding(a3_id, a3_emb, dur=5.0)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1, asset_a2, asset_a3]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb

    seg = ScriptSegment(
        segment_text="two shot segment", segment_type="body", target_duration=6.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    # Shot 0: 4s (needs fill with 2s clips), Shot 1: 2s (single 5s clip is enough)
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=4.0, narration_excerpt="first part", visual_queries=["product"]),
        Shot(index=1, start_sec=4.0, end_sec=6.0, narration_excerpt="second part", visual_queries=["lifestyle"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    # Shot 0 should need 2 clips (2s each), Shot 1 should need 1 clip
    assert len(sa.assets) == 3, f"Expected 3 clips total, got {len(sa.assets)}"
    assert len(sa.clip_trim_specs) == 3
    assert len(sa.shots) == 3
    # First two clips belong to shot 0
    assert sa.shots[0].index == 0
    assert sa.shots[1].index == 0
    # Third clip belongs to shot 1
    assert sa.shots[2].index == 1
    # Total duration should cover both shots
    total = sum(t.duration_sec for t in sa.clip_trim_specs)
    assert abs(total - 6.0) < 0.01
    # Parallel arrays must be same length
    assert len(sa.per_asset_content_scores) == 3
    assert len(sa.per_asset_style_scores) == 3
    assert len(sa.alternatives) == 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/pipeline/test_asset_selector_per_shot.py::test_multi_shot_segment_mixed_fill -v`
Expected: FAIL — only 2 clips selected (1 per shot), not 3

- [ ] **Step 3: Commit failing test**

```bash
git add tests/pipeline/test_asset_selector_per_shot.py
git commit -m "test: add failing test for multi-shot segment with mixed fill needs"
```

---

### Task 6: Implement multi-clip fill in `_select_for_shot()`

**Files:**
- Modify: `src/pipeline/asset_selector.py:482-611`

The key change: `_select_for_shot()` returns a **list** of clip results instead of a single tuple. It uses the same scored candidate pool and picks clips until the shot duration is filled.

- [ ] **Step 1: Add MIN_FILL_DURATION constant**

At `src/pipeline/asset_selector.py:26` (after `MIN_TAG_CANDIDATES = 10`), add:

```python
MIN_FILL_DURATION = 0.3
```

- [ ] **Step 2: Define the return type dataclass**

At `src/pipeline/asset_selector.py:50` (after `TrimSpec`), add a lightweight container for per-clip results from `_select_for_shot`:

```python
@dataclass
class _ShotClipResult:
    """One clip selected for a shot (internal to AssetSelector)."""
    asset: AssetRecord
    content_score: float
    style_score: float
    anchor_ts: float | None
    trim_spec: TrimSpec
    judge_score: float | None
    alternatives: list[AssetRecord]
    alt_content_scores: list[float]
    alt_style_scores: list[float]
```

- [ ] **Step 3: Rewrite `_select_for_shot()` to return `list[_ShotClipResult]`**

Replace the method at lines 482-611 with:

```python
    def _select_for_shot(
        self,
        shot: Shot,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        style_anchor: np.ndarray | None,
        style_consistency: float,
        already_used: set[UUID],
        tags: list[str] | None = None,
    ) -> list[_ShotClipResult]:
        """Retrieve candidates for one shot and fill its duration with one or more clips.

        Returns a list of _ShotClipResult — one per clip needed to cover
        the shot duration. Primary clip gets alternatives and judge score;
        fill clips get empty alternatives and no judge score.

        On miss (no candidates at all): returns [].
        """
        query_embeddings = [embedding_service.embed_text(q) for q in shot.visual_queries]
        candidates = self._fetch_candidates(
            query_embeddings=query_embeddings, database=database,
            limit=self.top_k_per_query, tags=tags,
            segment_target_duration=shot.duration,
        )
        valid = [a for a in candidates.values() if a.content_embedding is not None]
        if not valid:
            return []

        candidate_ids = [a.id for a in valid if a.id is not None]
        keyframes_map = database.get_keyframes_for_assets(candidate_ids)

        scored = []
        for a in valid:
            if a.id in already_used:
                continue
            score, anchor_ts = self._score_candidate(
                asset=a, query_embeddings=query_embeddings, style_anchor=style_anchor,
                style_consistency=style_consistency,
                segment_target_duration=shot.duration,
                selected_asset_ids=already_used,
                keyframes=keyframes_map.get(a.id, []),
            )
            scored.append(((score, anchor_ts), a))

        if not scored:
            return []

        scored.sort(key=lambda x: x[0][0], reverse=True)

        def _build_alts(winner_id):
            alts = [a for (_s, a) in scored if a.id != winner_id and a.id not in picked_ids][:5]
            alt_cs, alt_ss = [], []
            for alt in alts:
                kfs = keyframes_map.get(alt.id, [])
                alt_cs.append(keyframe_content_score(query_embeddings, kfs, alt.content_embedding))
                alt_ss.append(keyframe_style_score(style_anchor, kfs, alt.style_embedding))
            return alts, alt_cs, alt_ss

        def _make_trim_spec(asset: AssetRecord, duration: float, anchor_ts: float | None) -> TrimSpec:
            clip_dur = asset.duration_seconds or 0.0
            anchor = anchor_ts if anchor_ts is not None else clip_dur / 2.0
            raw_start = anchor - duration / 2.0
            start = max(0.0, min(max(0.0, clip_dur - duration), raw_start))
            return TrimSpec(start_sec=start, duration_sec=duration, anchor_keyframe_ts=anchor_ts)

        # --- Determine primary clip (with optional vision-judge reranking) ---
        primary_idx = 0
        primary_judge_score: float | None = None

        if self._vision_judge is not None and len(scored) >= 2:
            from src.pipeline.keyframe_cache import extract_keyframe
            from src.pipeline.vision_judge import JudgeCandidate
            top_k = scored[: self.vision_judge_top_k]
            candidates_for_judge = []
            for (score_tuple, asset) in top_k:
                _score, anchor_ts_top = score_tuple
                kfs = keyframes_map.get(asset.id, [])
                if kfs and anchor_ts_top is not None:
                    ts = min(kfs, key=lambda k: abs(k.timestamp_sec - anchor_ts_top)).timestamp_sec
                elif kfs:
                    ts = kfs[0].timestamp_sec
                else:
                    ts = (asset.duration_seconds or 0.0) / 2.0
                kf_path = extract_keyframe(
                    asset_id=asset.id, video_path=Path(asset.file_path), timestamp_sec=ts,
                ) if asset.file_path else None
                candidates_for_judge.append(JudgeCandidate(
                    asset_id=str(asset.id),
                    keyframe_paths=[kf_path] if kf_path else [],
                ))
            try:
                verdicts = self._vision_judge.rank(
                    narration_excerpt=shot.narration_excerpt,
                    visual_queries=shot.visual_queries,
                    candidates=candidates_for_judge,
                )
            except Exception as _judge_exc:
                from google.genai.errors import ClientError as _ClientError, ServerError as _ServerError
                if not isinstance(_judge_exc, (_ServerError, _ClientError)):
                    raise
                from src.config import settings as _settings
                if _settings.vision_judge_on_error == "fail":
                    raise
                logger.warning(
                    "VisionJudge.rank failed (code=%s); falling back to scorer top-1",
                    getattr(_judge_exc, "code", "?"),
                )
                self._judge_fallback_count += 1
                verdicts = []
            for verdict in verdicts:
                idx = next(
                    (i for i, (sc, a) in enumerate(scored) if str(a.id) == verdict.asset_id),
                    None,
                )
                if idx is not None:
                    primary_idx = idx
                    primary_judge_score = verdict.score / 100.0
                    break

        # --- Fill loop: pick clips until shot duration is covered ---
        results: list[_ShotClipResult] = []
        picked_ids: set[UUID] = set()
        remaining = shot.duration

        # Primary clip first (judge-selected or scorer top-1)
        reordered = [scored[primary_idx]] + [s for i, s in enumerate(scored) if i != primary_idx]

        for rank, ((score_val, anchor_ts), asset) in enumerate(reordered):
            if remaining < MIN_FILL_DURATION:
                break
            if asset.id in picked_ids:
                continue

            clip_dur = asset.duration_seconds or 0.0
            usable = min(clip_dur, remaining)
            if usable < MIN_FILL_DURATION and rank > 0:
                continue

            is_primary = (rank == 0)

            trim_spec = _make_trim_spec(asset, usable, anchor_ts)
            alts, alt_cs, alt_ss = _build_alts(asset.id) if is_primary else ([], [], [])
            kfs = keyframes_map.get(asset.id, [])

            results.append(_ShotClipResult(
                asset=asset,
                content_score=keyframe_content_score(query_embeddings, kfs, asset.content_embedding),
                style_score=keyframe_style_score(style_anchor, kfs, asset.style_embedding),
                anchor_ts=anchor_ts,
                trim_spec=trim_spec,
                judge_score=primary_judge_score if is_primary else None,
                alternatives=alts,
                alt_content_scores=alt_cs,
                alt_style_scores=alt_ss,
            ))

            picked_ids.add(asset.id)
            remaining -= usable

        if remaining >= MIN_FILL_DURATION and results:
            logger.warning(
                "Shot '%s' has %.2fs unfilled after exhausting candidate pool (%d clips picked, %.2fs covered)",
                shot.narration_excerpt[:40],
                remaining,
                len(results),
                shot.duration - remaining,
            )

        return results
```

- [ ] **Step 4: Update `_select_for_shot_plan()` to unpack multi-clip results**

Replace lines 409-480 with:

```python
    def _select_for_shot_plan(
        self,
        segment: ScriptSegment,
        shots: list,  # list[Shot]
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        style_anchor: np.ndarray | None,
        style_consistency: float,
        selected_asset_ids: set[UUID],
        tags: list[str] | None = None,
    ) -> SegmentAssets:
        """Per-shot retrieval: one or more clips per shot, filling shot duration."""
        picked: list[AssetRecord] = []
        trim_specs: list[TrimSpec] = []
        used: set[UUID] = set(selected_asset_ids)
        per_content: list[float] = []
        per_style: list[float] = []
        per_judge: list[float] = []
        shots_for_picked: list = []  # list[Shot]
        alternatives_per_slot: list[list[AssetRecord]] = []
        alt_content_per_slot: list[list[float]] = []
        alt_style_per_slot: list[list[float]] = []

        for shot in shots:
            clip_results = self._select_for_shot(
                shot=shot, database=database, embedding_service=embedding_service,
                style_anchor=style_anchor, style_consistency=style_consistency,
                already_used=used, tags=tags,
            )
            for cr in clip_results:
                used.add(cr.asset.id)
                picked.append(cr.asset)
                per_content.append(cr.content_score)
                per_style.append(cr.style_score)
                if cr.judge_score is not None:
                    per_judge.append(cr.judge_score)
                shots_for_picked.append(shot)
                alternatives_per_slot.append(cr.alternatives)
                alt_content_per_slot.append(cr.alt_content_scores)
                alt_style_per_slot.append(cr.alt_style_scores)
                trim_specs.append(cr.trim_spec)

        if not picked:
            raise ZeroClipsError(
                segment_id=segment.segment_id,
                segment_text=segment.segment_text,
            )

        return SegmentAssets(
            segment=segment,
            assets=picked,
            total_duration=sum(t.duration_sec for t in trim_specs),
            needs_trimming=False,
            avg_content_score=sum(per_content) / len(per_content) if per_content else 0.0,
            avg_style_score=sum(per_style) / len(per_style) if per_style else 0.0,
            per_asset_content_scores=per_content,
            per_asset_style_scores=per_style,
            alternatives=alternatives_per_slot,
            per_alternative_content_scores=alt_content_per_slot,
            per_alternative_style_scores=alt_style_per_slot,
            clip_trim_specs=trim_specs,
            per_asset_judge_scores=per_judge,
            shots=shots_for_picked,
        )
```

- [ ] **Step 5: Run all new tests**

Run: `pytest tests/pipeline/test_asset_selector_per_shot.py -v`
Expected: ALL PASS (including the 4 new tests and 4 existing tests)

- [ ] **Step 6: Commit implementation**

```bash
git add src/pipeline/asset_selector.py
git commit -m "feat: multi-clip shot fill when single clip shorter than shot duration"
```

---

### Task 7: Run full test suite and fix regressions

**Files:**
- Possibly modify: `src/pipeline/asset_selector.py`, `tests/pipeline/test_asset_selector_per_shot.py`

- [ ] **Step 1: Run full test suite**

Run: `pytest tests/ -x -q --timeout=30`
Expected: All tests pass. If any fail, they'll be related to the changed return type of `_select_for_shot()`.

- [ ] **Step 2: Fix any regressions**

The most likely regression: any code that calls `_select_for_shot()` directly (it's a private method, so only `_select_for_shot_plan()` calls it — which we already updated). Grep to confirm:

Run: `grep -rn "_select_for_shot" src/ tests/`

If any other callers exist, update them to handle the new list return type.

- [ ] **Step 3: Commit fixes if any**

```bash
git add -u
git commit -m "fix: address regressions from multi-clip shot fill refactor"
```

---

### Task 8: Update ADR documentation

**Files:**
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Update the aligned-tier section in ARCHITECTURE.md**

Find the section describing the aligned tier's clip selection (around lines 323-365) and add a note about multi-clip shots:

Add after the existing shot-plan description:

```markdown
**Multi-clip shot fill:** When a single clip cannot cover a shot's duration,
`_select_for_shot()` picks additional clips from the same scored candidate pool
until the shot is filled. Each clip gets its own `TrimSpec` and appears as a
separate entry in `SegmentAssets` parallel arrays, with the originating `Shot`
repeated. The vision judge only runs on the primary (first) clip per shot.
Minimum fill threshold is 0.3s — below that, the residual is left for tpad.
```

- [ ] **Step 2: Commit docs**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs: document multi-clip shot fill in ARCHITECTURE.md"
```
