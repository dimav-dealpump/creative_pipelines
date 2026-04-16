# Aligned Mode Parallelization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce aligned-mode selection overhead from ~56s to ~12s by batching embeddings, parallelizing keyframe extraction, vision judge calls, and shot planning.

**Architecture:** Two-phase restructure of `_select_for_shot_plan()`: Phase A batches all I/O (embeddings, DB, keyframes, judge) upfront with parallelization; Phase B sequentially scores and picks clips using pre-fetched data. Shot planning parallelized independently.

**Tech Stack:** Python, numpy, concurrent.futures.ThreadPoolExecutor, torch (SigLIP)

**Spec:** `docs/superpowers/specs/2026-04-16-aligned-mode-parallelization-design.md`

---

### File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `src/assets/embeddings.py` | Modify | Add `embed_texts()` batch method |
| `src/pipeline/asset_selector.py` | Modify | Two-phase `_select_for_shot_plan()`, embedding cache |
| `src/pipeline/shot_planner.py` | Modify | Add `plan_brief_parallel()` |
| `src/ui/pipeline_runner.py` | Modify | Use `plan_brief_parallel()` |
| `tests/test_embeddings.py` | Modify | Test `embed_texts()` |
| `tests/pipeline/test_asset_selector_per_shot.py` | Modify | Regression tests for two-phase refactor |
| `tests/pipeline/test_shot_planner.py` | Modify | Test `plan_brief_parallel()` |

---

### Task 1: Add `embed_texts()` batch method

**Files:**
- Modify: `src/assets/embeddings.py:210-222`
- Test: `tests/test_embeddings.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_embeddings.py`:

```python
@requires_ml
def test_embed_texts_batch_matches_sequential():
    """embed_texts() batch output must match sequential embed_text() calls."""
    from src.assets.embeddings import EmbeddingService
    svc = EmbeddingService()
    texts = ["a red car", "sunset over ocean", "product close-up"]
    batch_results = svc.embed_texts(texts)
    sequential_results = [svc.embed_text(t) for t in texts]
    assert len(batch_results) == 3
    for b, s in zip(batch_results, sequential_results):
        assert b.shape == (1152,)
        assert np.allclose(b, s, atol=1e-5)


@requires_ml
def test_embed_texts_empty_list():
    """embed_texts([]) returns empty list."""
    from src.assets.embeddings import EmbeddingService
    svc = EmbeddingService()
    assert svc.embed_texts([]) == []


@requires_ml
def test_embed_texts_single_matches_embed_text():
    """embed_texts(['x']) matches embed_text('x')."""
    from src.assets.embeddings import EmbeddingService
    svc = EmbeddingService()
    batch = svc.embed_texts(["hello world"])
    single = svc.embed_text("hello world")
    assert np.allclose(batch[0], single, atol=1e-5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_embeddings.py::test_embed_texts_batch_matches_sequential -v`
Expected: FAIL with `AttributeError: 'EmbeddingService' object has no attribute 'embed_texts'`

- [ ] **Step 3: Implement `embed_texts()`**

Add after `embed_text()` method in `src/assets/embeddings.py` (after line 222):

```python
    def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        """Batch-embed multiple texts in a single forward pass.

        Returns list of normalized 1152d SigLIP 2 vectors, one per input text.
        """
        if not texts:
            return []
        import torch
        model, processor = _get_model_and_processor()
        inputs = processor(text=texts, return_tensors="pt", padding="max_length").to(
            model.device
        )
        with torch.no_grad():
            output = model.get_text_features(**inputs)
        features = self._extract_tensor(output)
        vecs = features.cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        vecs = vecs / norms
        return [vecs[i] for i in range(len(texts))]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_embeddings.py -k "embed_texts" -v`
Expected: PASS (all 3 new tests)

- [ ] **Step 5: Commit**

```bash
git add src/assets/embeddings.py tests/test_embeddings.py
git commit -m "feat: add embed_texts() batch method to EmbeddingService"
```

---

### Task 2: Add `plan_brief_parallel()` to ShotPlanner

**Files:**
- Modify: `src/pipeline/shot_planner.py:140-154`
- Test: `tests/pipeline/test_shot_planner.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/pipeline/test_shot_planner.py`:

```python
def test_plan_brief_parallel_same_result_as_sequential(monkeypatch):
    """plan_brief_parallel() returns same ShotPlan structure as plan_brief()."""
    from unittest.mock import MagicMock
    from src.pipeline.shot_planner import ShotPlanner, Shot, ShotPlan
    from src.pipeline.brief_processor import ScriptSegment

    fake_llm = MagicMock()
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")

    seg1 = ScriptSegment(
        segment_text="hook text", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    seg2 = ScriptSegment(
        segment_text="body text", segment_type="body", target_duration=3.0,
        visual_search_queries=["q"], visual_style_hint="",
    )

    fake_shot_1 = Shot(index=0, start_sec=0.0, end_sec=2.0, narration_excerpt="hook", visual_queries=["q1"])
    fake_shot_2 = Shot(index=0, start_sec=0.0, end_sec=3.0, narration_excerpt="body", visual_queries=["q2"])

    monkeypatch.setattr(planner, "plan_segment", lambda **kw: (
        [fake_shot_1] if kw["segment_duration"] == 2.0 else [fake_shot_2]
    ))

    pairs = [(seg1, [], 2.0), (seg2, [], 3.0)]
    result = planner.plan_brief_parallel(pairs, target_cut_seconds=1.5)

    assert isinstance(result, ShotPlan)
    assert seg1.segment_id in result.shots_by_segment
    assert seg2.segment_id in result.shots_by_segment
    assert result.shots_by_segment[seg1.segment_id] == [fake_shot_1]
    assert result.shots_by_segment[seg2.segment_id] == [fake_shot_2]


def test_plan_brief_parallel_accumulates_cost(monkeypatch):
    """plan_brief_parallel() accumulates cost from all segments."""
    from unittest.mock import MagicMock
    from src.pipeline.shot_planner import ShotPlanner, Shot
    from src.pipeline.brief_processor import ScriptSegment

    fake_llm = MagicMock()
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")

    seg = ScriptSegment(
        segment_text="text", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )

    call_count = 0
    def fake_plan(**kw):
        nonlocal call_count
        call_count += 1
        planner._total_cost_usd += 0.01
        return [Shot(index=0, start_sec=0.0, end_sec=2.0, narration_excerpt="x", visual_queries=["q"])]

    monkeypatch.setattr(planner, "plan_segment", fake_plan)

    pairs = [(seg, [], 2.0)]
    planner.plan_brief_parallel(pairs, target_cut_seconds=1.5)
    assert planner.total_cost_usd >= 0.01
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/pipeline/test_shot_planner.py -k "parallel" -v`
Expected: FAIL with `AttributeError: 'ShotPlanner' object has no attribute 'plan_brief_parallel'`

- [ ] **Step 3: Implement `plan_brief_parallel()`**

Add after `plan_brief()` in `src/pipeline/shot_planner.py` (after line 154):

```python
    def plan_brief_parallel(
        self,
        segments_with_timing,
        target_cut_seconds: float,
    ) -> ShotPlan:
        """Plan all segments in parallel. Same result as plan_brief() but concurrent."""
        from concurrent.futures import ThreadPoolExecutor

        plan = ShotPlan()
        entries = list(segments_with_timing)
        if not entries:
            return plan

        def _plan_one(item):
            seg, words, dur = item
            shots = self.plan_segment(
                segment_text=seg.segment_text,
                word_timestamps=words,
                target_cut_seconds=target_cut_seconds,
                segment_duration=dur,
            )
            return seg.segment_id, shots

        with ThreadPoolExecutor(max_workers=len(entries)) as pool:
            futures = [pool.submit(_plan_one, entry) for entry in entries]
            for future in futures:
                seg_id, shots = future.result()
                plan.shots_by_segment[seg_id] = shots

        return plan
```

- [ ] **Step 4: Check for `_total_cost_usd` attribute**

Read `shot_planner.py` to find the cost tracking attribute name. It may be `_total_cost_usd` or `total_cost_usd`. The `plan_segment()` method accumulates cost internally, and since `plan_brief_parallel` calls `plan_segment()` which mutates `self._total_cost_usd`, the cost will accumulate. However, with concurrent threads, this needs a lock. Check if the cost attribute exists:

Run: `grep -n "total_cost" src/pipeline/shot_planner.py`

If cost is tracked as a simple float with `+=`, add a threading lock:

```python
import threading

class ShotPlanner:
    def __init__(self, ...):
        ...
        self._cost_lock = threading.Lock()
```

And wrap cost accumulation in `plan_segment()`:
```python
with self._cost_lock:
    self._total_cost_usd += cost
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/pipeline/test_shot_planner.py -k "parallel" -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/shot_planner.py tests/pipeline/test_shot_planner.py
git commit -m "feat: add plan_brief_parallel() for concurrent segment planning"
```

---

### Task 3: Wire `plan_brief_parallel()` into PipelineRunner

**Files:**
- Modify: `src/ui/pipeline_runner.py:290`

- [ ] **Step 1: Update `plan_shots()` to use parallel method**

In `src/ui/pipeline_runner.py`, change line 290 from:

```python
        result = planner.plan_brief(pairs, target_cut_seconds=settings.shot_planner_target_seconds)
```

to:

```python
        result = planner.plan_brief_parallel(pairs, target_cut_seconds=settings.shot_planner_target_seconds)
```

- [ ] **Step 2: Run existing tests**

Run: `pytest tests/test_pipeline_runner.py -v -q`
Expected: PASS (all existing tests)

- [ ] **Step 3: Commit**

```bash
git add src/ui/pipeline_runner.py
git commit -m "feat: use plan_brief_parallel() in PipelineRunner"
```

---

### Task 4: Two-phase `_select_for_shot_plan()` — Phase A bulk I/O

This is the core refactor. Split `_select_for_shot_plan()` into bulk I/O preparation and sequential picking.

**Files:**
- Modify: `src/pipeline/asset_selector.py:425-488` and `490-686`

- [ ] **Step 1: Add helper `_prepare_shot_data()` for Phase A**

Add new method to `AssetSelector` class. This method:
1. Batch-embeds all shot queries
2. Fetches candidates per shot (using pre-computed embeddings)
3. Batch-fetches all keyframes in one DB call
4. Scores all candidates per shot
5. Parallel-extracts keyframes for vision judge
6. Parallel-fires vision judge calls

```python
    def _prepare_shot_data(
        self,
        shots: list,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        style_anchor: np.ndarray | None,
        style_consistency: float,
        already_used: set[UUID],
        tags: list[str] | None = None,
    ) -> dict:
        """Phase A: bulk I/O for all shots. Returns pre-fetched data for scoring."""
        from concurrent.futures import ThreadPoolExecutor

        # 1. Batch-embed all visual queries
        all_queries = []
        query_offsets = []  # (start, count) per shot
        for shot in shots:
            query_offsets.append((len(all_queries), len(shot.visual_queries)))
            all_queries.extend(shot.visual_queries)

        all_embeddings = embedding_service.embed_texts(all_queries) if all_queries else []

        embeddings_by_shot: dict[int, list[np.ndarray]] = {}
        for shot_idx, (offset, count) in enumerate(query_offsets):
            embeddings_by_shot[shot_idx] = all_embeddings[offset:offset + count]

        # 2. Fetch candidates per shot (sequential — DB connection pool)
        candidates_by_shot: dict[int, dict] = {}
        for shot_idx, shot in enumerate(shots):
            candidates_by_shot[shot_idx] = self._fetch_candidates(
                query_embeddings=embeddings_by_shot[shot_idx],
                database=database,
                limit=self.top_k_per_query,
                tags=tags,
                segment_target_duration=shot.duration,
            )

        # 3. Batch-fetch keyframes for ALL candidates across all shots
        all_candidate_ids = set()
        for cands in candidates_by_shot.values():
            for a in cands.values():
                if a.id is not None:
                    all_candidate_ids.add(a.id)
        all_keyframes_map = database.get_keyframes_for_assets(list(all_candidate_ids))

        # 4. Score all candidates per shot (CPU-only)
        scored_by_shot: dict[int, list[tuple[tuple[float, float | None], AssetRecord]]] = {}
        for shot_idx, shot in enumerate(shots):
            valid = [a for a in candidates_by_shot[shot_idx].values() if a.content_embedding is not None]
            scored = []
            for a in valid:
                if a.id in already_used:
                    continue
                score, anchor_ts = self._score_candidate(
                    asset=a,
                    query_embeddings=embeddings_by_shot[shot_idx],
                    style_anchor=style_anchor,
                    style_consistency=style_consistency,
                    segment_target_duration=shot.duration,
                    selected_asset_ids=already_used,
                    keyframes=all_keyframes_map.get(a.id, []),
                )
                scored.append(((score, anchor_ts), a))
            scored.sort(key=lambda x: x[0][0], reverse=True)
            scored_by_shot[shot_idx] = scored

        # 5 & 6. Parallel keyframe extraction + vision judge
        judge_results: dict[int, tuple[int, float | None]] = {}  # shot_idx -> (primary_idx, judge_score)

        if self._vision_judge is not None:
            from src.pipeline.keyframe_cache import extract_keyframe
            from src.pipeline.vision_judge import JudgeCandidate

            # 5. Collect all keyframe extraction requests
            kf_requests = []  # (shot_idx, candidate_rank, asset, timestamp)
            for shot_idx, shot in enumerate(shots):
                scored = scored_by_shot.get(shot_idx, [])
                top_k = scored[:self.vision_judge_top_k]
                for rank, ((score_val, anchor_ts), asset) in enumerate(top_k):
                    kfs = all_keyframes_map.get(asset.id, [])
                    if kfs and anchor_ts is not None:
                        ts = min(kfs, key=lambda k: abs(k.timestamp_sec - anchor_ts)).timestamp_sec
                    elif kfs:
                        ts = kfs[0].timestamp_sec
                    else:
                        ts = (asset.duration_seconds or 0.0) / 2.0
                    kf_requests.append((shot_idx, rank, asset, ts))

            # Parallel keyframe extraction
            def _extract_one(req):
                shot_idx, rank, asset, ts = req
                kf_path = extract_keyframe(
                    asset_id=asset.id, video_path=Path(asset.file_path), timestamp_sec=ts,
                ) if asset.file_path else None
                return shot_idx, rank, asset, kf_path

            with ThreadPoolExecutor(max_workers=8) as pool:
                kf_results = list(pool.map(_extract_one, kf_requests))

            # Group keyframe paths by shot
            kf_by_shot: dict[int, list[tuple[AssetRecord, Path | None]]] = {}
            for shot_idx, rank, asset, kf_path in kf_results:
                kf_by_shot.setdefault(shot_idx, []).append((asset, kf_path))

            # 6. Parallel vision judge calls
            def _judge_one(shot_idx):
                shot = shots[shot_idx]
                candidates_for_judge = []
                for asset, kf_path in kf_by_shot.get(shot_idx, []):
                    candidates_for_judge.append(JudgeCandidate(
                        asset_id=str(asset.id),
                        keyframe_paths=[kf_path] if kf_path else [],
                    ))
                if len(candidates_for_judge) < 2:
                    return shot_idx, 0, None
                try:
                    verdicts = self._vision_judge.rank(
                        narration_excerpt=shot.narration_excerpt,
                        visual_queries=shot.visual_queries,
                        candidates=candidates_for_judge,
                    )
                except Exception as exc:
                    from google.genai.errors import ClientError as _CE, ServerError as _SE
                    if not isinstance(exc, (_SE, _CE)):
                        raise
                    from src.config import settings as _s
                    if _s.vision_judge_on_error == "fail":
                        raise
                    logger.warning("VisionJudge.rank failed (code=%s); fallback", getattr(exc, "code", "?"))
                    self._judge_fallback_count += 1
                    return shot_idx, 0, None

                scored = scored_by_shot.get(shot_idx, [])
                for verdict in verdicts:
                    for idx, (sc, a) in enumerate(scored):
                        if str(a.id) == verdict.asset_id:
                            return shot_idx, idx, verdict.score / 100.0
                return shot_idx, 0, None

            shot_indices_for_judge = [
                i for i in range(len(shots))
                if len(scored_by_shot.get(i, [])) >= 2
            ]

            with ThreadPoolExecutor(max_workers=5) as pool:
                judge_futures = list(pool.map(_judge_one, shot_indices_for_judge))
            for shot_idx, primary_idx, judge_score in judge_futures:
                judge_results[shot_idx] = (primary_idx, judge_score)

        return {
            "embeddings_by_shot": embeddings_by_shot,
            "all_keyframes_map": all_keyframes_map,
            "scored_by_shot": scored_by_shot,
            "judge_results": judge_results,
        }
```

- [ ] **Step 2: Rewrite `_select_for_shot_plan()` to use Phase B only**

Replace the current `_select_for_shot_plan()` method (lines 425-488) with:

```python
    def _select_for_shot_plan(
        self,
        segment: ScriptSegment,
        shots: list,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        style_anchor: np.ndarray | None,
        style_consistency: float,
        selected_asset_ids: set[UUID],
        tags: list[str] | None = None,
    ) -> SegmentAssets:
        """Per-shot retrieval: two-phase bulk I/O then sequential picking."""
        # Phase A: bulk I/O
        data = self._prepare_shot_data(
            shots=shots, database=database, embedding_service=embedding_service,
            style_anchor=style_anchor, style_consistency=style_consistency,
            already_used=selected_asset_ids, tags=tags,
        )
        scored_by_shot = data["scored_by_shot"]
        judge_results = data["judge_results"]
        all_keyframes_map = data["all_keyframes_map"]
        embeddings_by_shot = data["embeddings_by_shot"]

        # Phase B: sequential picking
        picked: list[AssetRecord] = []
        trim_specs: list[TrimSpec] = []
        used: set[UUID] = set(selected_asset_ids)
        per_content: list[float] = []
        per_style: list[float] = []
        per_judge: list[float] = []
        shots_for_picked: list = []
        alternatives_per_slot: list[list[AssetRecord]] = []
        alt_content_per_slot: list[list[float]] = []
        alt_style_per_slot: list[list[float]] = []

        for shot_idx, shot in enumerate(shots):
            scored = scored_by_shot.get(shot_idx, [])
            if not scored:
                continue

            primary_idx, primary_judge_score = judge_results.get(shot_idx, (0, None))
            query_embeddings = embeddings_by_shot[shot_idx]

            # Re-filter scored against used (may have grown from prior shots' fills)
            primary_asset_id = scored[primary_idx][1].id if primary_idx < len(scored) else scored[0][1].id
            scored = [(sc, a) for (sc, a) in scored if a.id not in used]
            if not scored:
                continue
            primary_idx = next(
                (i for i, (_, a) in enumerate(scored) if a.id == primary_asset_id),
                0,
            )

            def _build_alts(picked_ids: set[UUID]):
                alts = [a for (_s, a) in scored if a.id not in picked_ids][:5]
                alt_cs, alt_ss = [], []
                for alt in alts:
                    kfs = all_keyframes_map.get(alt.id, [])
                    alt_cs.append(keyframe_content_score(query_embeddings, kfs, alt.content_embedding))
                    alt_ss.append(keyframe_style_score(style_anchor, kfs, alt.style_embedding))
                return alts, alt_cs, alt_ss

            def _make_trim_spec(asset, anchor_ts, usable):
                clip_dur = asset.duration_seconds or 0.0
                anchor = anchor_ts if anchor_ts is not None else clip_dur / 2.0
                raw_start = anchor - usable / 2.0
                start = max(0.0, min(max(0.0, clip_dur - usable), raw_start))
                return TrimSpec(start_sec=start, duration_sec=usable, anchor_keyframe_ts=anchor_ts)

            remaining = shot.duration
            picked_ids: set[UUID] = set()
            ordered_indices = [primary_idx] + [i for i in range(len(scored)) if i != primary_idx]

            for idx in ordered_indices:
                if remaining < MIN_FILL_DURATION or len(picked_ids) >= MAX_FILL_CLIPS:
                    break
                (score_val, anchor_ts), asset = scored[idx]
                clip_dur = asset.duration_seconds or 0.0
                usable = min(clip_dur, remaining)
                if usable < MIN_FILL_DURATION:
                    if idx != primary_idx:
                        continue
                    if not picked_ids:
                        break
                    break

                picked_ids.add(asset.id)
                is_primary = (idx == primary_idx)

                content_score = keyframe_content_score(
                    query_embeddings, all_keyframes_map.get(asset.id, []), asset.content_embedding
                )
                style_score = keyframe_style_score(
                    style_anchor, all_keyframes_map.get(asset.id, []), asset.style_embedding
                )
                trim_spec = _make_trim_spec(asset, anchor_ts, usable)

                used.add(asset.id)
                picked.append(asset)
                per_content.append(content_score)
                per_style.append(style_score)
                if is_primary and primary_judge_score is not None:
                    per_judge.append(primary_judge_score)
                shots_for_picked.append(shot)

                if is_primary:
                    alts, alt_cs, alt_ss = _build_alts(picked_ids)
                    alternatives_per_slot.append(alts)
                    alt_content_per_slot.append(alt_cs)
                    alt_style_per_slot.append(alt_ss)
                else:
                    alternatives_per_slot.append([])
                    alt_content_per_slot.append([])
                    alt_style_per_slot.append([])
                trim_specs.append(trim_spec)

                remaining -= usable

            if remaining >= MIN_FILL_DURATION:
                logger.warning("Shot %d has %.2fs unfilled gap (candidates exhausted)", shot.index, remaining)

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

- [ ] **Step 3: Remove `_select_for_shot()` method**

The `_select_for_shot()` method (lines 490-686) is no longer called — all its logic is now in `_prepare_shot_data()` (I/O) and the Phase B loop in `_select_for_shot_plan()` (scoring/picking). Delete the method entirely.

- [ ] **Step 4: Run all shot-plan tests**

Run: `pytest tests/pipeline/test_asset_selector_per_shot.py -v`
Expected: ALL 10 PASS (regression — same behavior, different internal structure)

- [ ] **Step 5: Run full test suite**

Run: `pytest tests/ -x -q`
Expected: ALL PASS

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/asset_selector.py
git commit -m "feat: two-phase bulk I/O in _select_for_shot_plan() with parallel keyframe+judge"
```

---

### Task 5: Cache embeddings to eliminate redundant post-selection computation

**Files:**
- Modify: `src/pipeline/asset_selector.py:408-412`

- [ ] **Step 1: Cache embeddings in `_select_all_shot_plan()`**

The current code at lines 408-412 re-embeds all segment queries:
```python
all_query_embeddings = []
for seg in segments:
    all_query_embeddings.append([
        embedding_service.embed_text(q) for q in seg.visual_search_queries
    ])
```

Replace with:
```python
all_query_embeddings = []
for seg in segments:
    all_query_embeddings.append([
        embedding_service.embed_text(q) for q in seg.visual_search_queries
    ])
```

Wait — the issue is that `_select_all_shot_plan` calls `_select_one()` which calls `_select_for_shot_plan()`, and the embeddings computed inside that method are not returned. We need to cache them.

Add a cache dict before the segment loop:

```python
        # Cache embeddings from shot-plan selection to avoid re-computation
        self._cached_query_embeddings: dict[str, list[np.ndarray]] = {}
```

At the end of `_prepare_shot_data()`, store the embeddings:
```python
        # Cache segment-level embeddings for SelectionResult
        # (segment queries are a subset of shot queries)
        return {
            "embeddings_by_shot": embeddings_by_shot,
            "all_keyframes_map": all_keyframes_map,
            "scored_by_shot": scored_by_shot,
            "judge_results": judge_results,
        }
```

Actually, the simplest approach: In `_select_all_shot_plan()`, replace lines 408-412 with:
```python
        all_query_embeddings = []
        for seg in segments:
            all_query_embeddings.append(
                embedding_service.embed_texts(seg.visual_search_queries)
            )
```

This uses the batch method which is fast (~150ms total vs ~940ms sequential). The embeddings are still computed but batched efficiently. The real win is already in Task 1 (batch embed inside `_prepare_shot_data`). This change just makes the post-selection embedding faster too.

- [ ] **Step 2: Run tests**

Run: `pytest tests/pipeline/test_asset_selector_per_shot.py -v`
Expected: ALL PASS

- [ ] **Step 3: Commit**

```bash
git add src/pipeline/asset_selector.py
git commit -m "feat: use batch embed_texts() for post-selection query embeddings"
```

---

### Task 6: Run full test suite and fix regressions

**Files:**
- Possibly modify: any file from above

- [ ] **Step 1: Run full test suite**

Run: `pytest tests/ -x -q`
Expected: ALL PASS

- [ ] **Step 2: Grep for any remaining calls to `_select_for_shot`**

Run: `grep -rn "_select_for_shot" src/ tests/`

Verify that `_select_for_shot()` is no longer referenced anywhere (it was deleted in Task 4). If any test mocks or references it, update them.

- [ ] **Step 3: Fix any regressions**

If tests reference `_select_for_shot`, they need to be updated to work with `_prepare_shot_data` or the restructured `_select_for_shot_plan`.

- [ ] **Step 4: Commit fixes if any**

```bash
git add -u
git commit -m "fix: address regressions from two-phase parallelization refactor"
```

---

### Task 7: Update documentation

**Files:**
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Update aligned-tier section**

Find the aligned-tier description in ARCHITECTURE.md (around line 356-365) and update:

```markdown
**Performance optimizations:**
- `EmbeddingService.embed_texts()` — batch SigLIP forward pass for all shot queries at once
- `ShotPlanner.plan_brief_parallel()` — concurrent Gemini calls across segments via ThreadPoolExecutor
- `_prepare_shot_data()` — Phase A bulk I/O: single keyframe DB fetch, parallel ffmpeg keyframe extraction (8 workers), parallel vision judge calls (5 workers)
- Phase B sequential scoring reuses all pre-fetched data with zero I/O
```

- [ ] **Step 2: Commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs: document aligned mode parallelization in ARCHITECTURE.md"
```
