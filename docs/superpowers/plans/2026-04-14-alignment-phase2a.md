# Alignment Phase 2a Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the aligned path safe for production by giving segments stable identity, plumbing style anchors through shot-plan retrieval, and making scene replacement work end-to-end.

**Architecture:** Three layered edits wired through the existing shot-plan dispatch. (1) Add `segment_id: str` to `ScriptSegment` and re-key `ShotPlan` by it. (2) Plumb `style_anchor` through `_select_all_shot_plan` → `_select_for_shot_plan` → `_select_for_shot`. (3) Return runner-up alternatives from `_select_for_shot`, store the originating `Shot` on `SegmentAssets`, and branch `replace_clip_in_selection` on that field to recompute trim specs correctly.

**Tech Stack:** Python 3.14, pytest + unittest.mock, pgvector, `google.genai` (VisionJudge, not exercised in this plan), existing codebase in `src/pipeline/` and `src/ui/`.

**Spec:** `docs/superpowers/specs/2026-04-14-alignment-phase2a-design.md`

**Worktree:** `/Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/alignment-eval-harness` on branch `feature/alignment-eval-harness`.

**Test runner:** `PYTHONPATH=. .venv/bin/python -m pytest tests/... -v` (host venv, Python 3.14 — do NOT run `poetry install`).

---

## File Structure

**Files modified:**
- `src/pipeline/brief_processor.py` — add `segment_id` to `ScriptSegment` (Task 1)
- `src/pipeline/shot_planner.py` — re-key `ShotPlan`, add validation (Tasks 2, 3)
- `src/pipeline/asset_selector.py` — add `shots` to `SegmentAssets`, plumb style anchor, return alternatives from `_select_for_shot`, populate them in `_select_for_shot_plan`, update `_select_all_shot_plan` (Tasks 2, 4, 5, 6)
- `src/ui/pipeline_runner.py` — branch `replace_clip_in_selection` on shot-plan provenance (Task 7)

**Files added:**
- `tests/ui/test_pipeline_runner_replace.py` — Task 7 unit tests

**Tests modified:**
- `tests/pipeline/test_shot_planner.py` — existing test updated for new key type, validation tests added (Tasks 2, 3)
- `tests/pipeline/test_asset_selector_per_shot.py` — style anchor plumbing, alternatives, shots field (Tasks 4, 5, 6)
- `tests/pipeline/test_aligned_v1_integration.py` — end-to-end assertions (Task 8)

---

## Task 1: Add segment_id to ScriptSegment (C3 foundation)

**Files:**
- Modify: `src/pipeline/brief_processor.py:178-186` (add field + import)
- Test: `tests/pipeline/test_brief_processor_segment_id.py` (new)

- [ ] **Step 1: Write the failing test**

Create `tests/pipeline/test_brief_processor_segment_id.py`:

```python
from src.pipeline.brief_processor import ScriptSegment


def test_segment_id_unique_across_segments():
    s1 = ScriptSegment(
        segment_text="hello",
        segment_type="hook",
        target_duration=2.0,
        visual_search_queries=["q1"],
        visual_style_hint="bright",
    )
    s2 = ScriptSegment(
        segment_text="hello",
        segment_type="hook",
        target_duration=2.0,
        visual_search_queries=["q1"],
        visual_style_hint="bright",
    )
    assert s1.segment_id != s2.segment_id
    assert isinstance(s1.segment_id, str)
    assert len(s1.segment_id) == 36  # UUID4 canonical form


def test_segment_id_preserved_when_passed_explicitly():
    s = ScriptSegment(
        segment_text="hi",
        segment_type="hook",
        target_duration=1.0,
        visual_search_queries=["q"],
        visual_style_hint="",
        segment_id="fixed-id-123",
    )
    assert s.segment_id == "fixed-id-123"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_brief_processor_segment_id.py -v`
Expected: FAIL with `TypeError: __init__() got an unexpected keyword argument 'segment_id'` or `AttributeError: 'ScriptSegment' object has no attribute 'segment_id'`.

- [ ] **Step 3: Add the field**

Edit `src/pipeline/brief_processor.py`. At the top of the file, ensure `uuid4` is imported (check for existing `from uuid import ...` line; if absent, add `from uuid import uuid4` with the other imports). In `ScriptSegment`:

```python
@dataclass
class ScriptSegment:
    """One timed chunk of the voiceover script."""
    segment_text: str
    segment_type: SegmentType
    target_duration: float
    visual_search_queries: list[str]
    visual_style_hint: str
    segment_id: str = field(default_factory=lambda: str(uuid4()))
```

`field` is already imported at the top of this file (used elsewhere). `uuid4` must be imported.

- [ ] **Step 4: Run the test**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_brief_processor_segment_id.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Run the full test suite to catch regressions**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/ -x --ignore=tests/integration -q`
Expected: PASS. Any existing test that constructs `ScriptSegment` positionally or by keyword with the existing five fields still works because `segment_id` has a default factory.

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/brief_processor.py tests/pipeline/test_brief_processor_segment_id.py
git commit -m "feat(brief-processor): add stable segment_id to ScriptSegment [C3]"
```

---

## Task 2: Re-key ShotPlan by segment_id

**Files:**
- Modify: `src/pipeline/shot_planner.py:29-38` (ShotPlan key type), `:115-129` (plan_brief)
- Modify: `src/pipeline/asset_selector.py:288-334` (_select_all_shot_plan loop)
- Modify: `tests/pipeline/test_shot_planner.py:23-29` (existing test fix), `:75-99` (plan_brief test fix)

- [ ] **Step 1: Update the existing tests to use segment_id keys**

Edit `tests/pipeline/test_shot_planner.py`. Replace `test_shot_plan_groups_shots_by_segment`:

```python
def test_shot_plan_groups_shots_by_segment():
    s0 = Shot(index=0, start_sec=0.0, end_sec=1.0, narration_excerpt="a", visual_queries=["q"])
    s1 = Shot(index=1, start_sec=1.0, end_sec=2.0, narration_excerpt="b", visual_queries=["q"])
    plan = ShotPlan(shots_by_segment={"seg-a": [s0, s1]})
    assert plan.total_shots() == 2
    assert plan.shots_for_segment("seg-a") == [s0, s1]
    assert plan.shots_for_segment("missing") == []
```

Also update `test_plan_brief_aggregates_multiple_segments` — the `FakeSeg` class must expose `segment_id` and `segment_text`, and the assertion should check keys:

```python
def test_plan_brief_aggregates_multiple_segments():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 0.0, "end_sec": 1.0, "narration_excerpt": "a",
             "visual_queries": ["q1", "q2", "q3"]},
            {"start_sec": 1.0, "end_sec": 2.0, "narration_excerpt": "b",
             "visual_queries": ["q4", "q5", "q6"]},
        ]},
        0.001,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")

    class FakeSeg:
        def __init__(self, text, seg_id):
            self.segment_text = text
            self.segment_id = seg_id

    words = [_ts("a", 0.0, 1.0), _ts("b", 1.0, 2.0)]
    segments_with_timing = [
        (FakeSeg("a b", "seg-0"), words, 2.0),
        (FakeSeg("a b", "seg-1"), words, 2.0),
    ]
    shot_plan = planner.plan_brief(segments_with_timing, target_cut_seconds=1.0)
    assert shot_plan.total_shots() == 4
    assert set(shot_plan.shots_by_segment.keys()) == {"seg-0", "seg-1"}
    assert len(shot_plan.shots_for_segment("seg-0")) == 2
```

- [ ] **Step 2: Add a new test pinning the segment_id keying behavior**

Append to `tests/pipeline/test_shot_planner.py`:

```python
def test_plan_brief_keys_by_segment_id_not_position():
    """plan_brief must key the plan by segment.segment_id, not list position."""
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 0.0, "end_sec": 1.0, "narration_excerpt": "hi",
             "visual_queries": ["a", "b", "c"]},
        ]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")

    class FakeSeg:
        def __init__(self, seg_id):
            self.segment_text = "hi"
            self.segment_id = seg_id

    words = [_ts("hi", 0.0, 1.0)]
    segments_with_timing = [
        (FakeSeg("uuid-abc-123"), words, 1.0),
    ]
    plan = planner.plan_brief(segments_with_timing, target_cut_seconds=1.0)
    # Must use segment_id as the key, not 0
    assert "uuid-abc-123" in plan.shots_by_segment
    assert 0 not in plan.shots_by_segment
```

- [ ] **Step 3: Run the tests to confirm they fail**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_shot_planner.py -v`
Expected: FAIL on the updated tests (`shots_by_segment={"seg-a": ...}` contradicts `dict[int, list[Shot]]` type, and `plan_brief` still keys by `i`).

- [ ] **Step 4: Update `ShotPlan` and `plan_brief`**

Edit `src/pipeline/shot_planner.py`. Change `ShotPlan`:

```python
@dataclass
class ShotPlan:
    """Per-segment list of shots produced by ShotPlanner, keyed by segment_id."""
    shots_by_segment: dict[str, list[Shot]] = field(default_factory=dict)

    def shots_for_segment(self, segment_id: str) -> list[Shot]:
        return self.shots_by_segment.get(segment_id, [])

    def total_shots(self) -> int:
        return sum(len(v) for v in self.shots_by_segment.values())
```

Change `plan_brief`:

```python
def plan_brief(
    self,
    segments_with_timing,  # list[tuple[ScriptSegment, list[WordTimestamp], float]]
    target_cut_seconds: float,
) -> ShotPlan:
    """Plan all segments. Returns a ShotPlan keyed by segment_id."""
    plan = ShotPlan()
    for seg, words, dur in segments_with_timing:
        plan.shots_by_segment[seg.segment_id] = self.plan_segment(
            segment_text=seg.segment_text,
            word_timestamps=words,
            target_cut_seconds=target_cut_seconds,
            segment_duration=dur,
        )
    return plan
```

- [ ] **Step 5: Update `_select_all_shot_plan` to look up by segment_id**

Edit `src/pipeline/asset_selector.py`. In `_select_all_shot_plan` (currently around line 288), replace the loop:

```python
for seg in segments:
    shots = shot_plan.shots_for_segment(seg.segment_id)
    if shots:
        sa = self._select_for_shot_plan(
            segment=seg, shots=shots,
            database=database, embedding_service=embedding_service,
            style_anchor=None,
            style_consistency=style_config.consistency,
            selected_asset_ids=selected_asset_ids,
            tags=style_config.tags,
        )
    else:
        sa = self._select_for_segment(
            segment=seg, database=database, embedding_service=embedding_service,
            style_anchor=None, style_consistency=style_config.consistency,
            selected_asset_ids=selected_asset_ids,
            candidates_per_query=self.candidates_per_query,
            tags=style_config.tags,
        )
    segment_assets_list.append(sa)
    for a in sa.assets:
        if a.id:
            selected_asset_ids.add(a.id)
```

The only change from the existing loop is `shot_plan.shots_for_segment(seg.segment_id)` instead of `shots_for_segment(seg_index)`. The `for seg_index, seg in enumerate(segments):` becomes `for seg in segments:`. Style anchor stays `None` here — Task 4 replaces it with real plumbing.

- [ ] **Step 6: Run the tests**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_shot_planner.py tests/pipeline/test_asset_selector_per_shot.py -v`
Expected: PASS.

- [ ] **Step 7: Run the full suite**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/ -x --ignore=tests/integration -q`
Expected: PASS. The existing `test_aligned_v1_integration.py` constructs `ScriptSegment` without `segment_id` and relies on the default factory, and the plan now keys by those default UUIDs — it should still work.

- [ ] **Step 8: Commit**

```bash
git add src/pipeline/shot_planner.py src/pipeline/asset_selector.py tests/pipeline/test_shot_planner.py
git commit -m "feat(shot-plan): key ShotPlan by segment_id instead of position [C3]"
```

---

## Task 3: ShotPlanner input validation (I1)

**Files:**
- Modify: `src/pipeline/shot_planner.py:57-113` (plan_segment body)
- Modify: `tests/pipeline/test_shot_planner.py` (append new tests)

- [ ] **Step 1: Write failing tests for each rejected input**

Append to `tests/pipeline/test_shot_planner.py`:

```python
def test_rejects_zero_segment_duration():
    fake_llm = MagicMock()
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    with pytest.raises(ValueError, match="segment_duration"):
        planner.plan_segment(
            segment_text="hi", word_timestamps=[_ts("hi", 0, 1)],
            target_cut_seconds=1.0, segment_duration=0.0,
        )
    fake_llm.call.assert_not_called()


def test_rejects_non_monotonic_shot_starts():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 1.0, "end_sec": 2.0, "narration_excerpt": "b",
             "visual_queries": ["q"]},
            {"start_sec": 0.0, "end_sec": 1.0, "narration_excerpt": "a",
             "visual_queries": ["q"]},
        ]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    with pytest.raises(ValueError, match="monotonic"):
        planner.plan_segment(
            segment_text="a b", word_timestamps=[_ts("a", 0, 1), _ts("b", 1, 2)],
            target_cut_seconds=1.0, segment_duration=2.0,
        )


def test_rejects_negative_shot_duration():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 1.0, "end_sec": 0.5, "narration_excerpt": "x",
             "visual_queries": ["q"]},
        ]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    with pytest.raises(ValueError, match="duration"):
        planner.plan_segment(
            segment_text="x", word_timestamps=[_ts("x", 0, 1)],
            target_cut_seconds=1.0, segment_duration=1.0,
        )


def test_rejects_empty_visual_queries():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 0.0, "end_sec": 1.0, "narration_excerpt": "x",
             "visual_queries": []},
        ]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    with pytest.raises(ValueError, match="visual_queries"):
        planner.plan_segment(
            segment_text="x", word_timestamps=[_ts("x", 0, 1)],
            target_cut_seconds=1.0, segment_duration=1.0,
        )


def test_rejects_missing_json_keys():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 0.0, "end_sec": 1.0, "visual_queries": ["q"]},  # missing narration_excerpt
        ]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    with pytest.raises(ValueError, match="narration_excerpt"):
        planner.plan_segment(
            segment_text="x", word_timestamps=[_ts("x", 0, 1)],
            target_cut_seconds=1.0, segment_duration=1.0,
        )
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_shot_planner.py -v -k "rejects"`
Expected: FAIL — current code either returns `[]` silently for `segment_duration <= 0` or blows up with `KeyError`/`IndexError` deeper in the function.

- [ ] **Step 3: Implement validation in `plan_segment`**

Edit `src/pipeline/shot_planner.py`. Replace `plan_segment`:

```python
def plan_segment(
    self,
    segment_text: str,
    word_timestamps: list[WordTimestamp],
    target_cut_seconds: float,
    segment_duration: float,
) -> list[Shot]:
    if segment_duration <= 0:
        raise ValueError(
            f"segment_duration must be > 0, got {segment_duration}"
        )
    if target_cut_seconds >= segment_duration:
        return [Shot(
            index=0, start_sec=0.0, end_sec=segment_duration,
            narration_excerpt=segment_text,
            visual_queries=[segment_text[:60]],
        )]

    words_payload = [
        {"word": w.word, "start_sec": w.start_ms / 1000.0, "end_sec": w.end_ms / 1000.0}
        for w in word_timestamps
    ]
    user_prompt = json.dumps({
        "segment_text": segment_text,
        "segment_duration": segment_duration,
        "target_cut_seconds": target_cut_seconds,
        "word_timestamps": words_payload,
    })

    data, cost = self._llm.call(self._system_prompt, user_prompt)
    self.total_cost_usd += cost

    raw_shots = data.get("shots") or []
    if not raw_shots:
        raise ValueError("ShotPlanner LLM returned empty shots")

    required_keys = {"start_sec", "end_sec", "narration_excerpt", "visual_queries"}
    shots: list[Shot] = []
    for i, rs in enumerate(raw_shots):
        missing = required_keys - rs.keys()
        if missing:
            raise ValueError(
                f"shot {i} missing required key(s): {sorted(missing)}"
            )
        visual_queries = [str(q) for q in rs["visual_queries"]]
        if not visual_queries:
            raise ValueError(f"shot {i} has empty visual_queries")
        start_sec = float(rs["start_sec"])
        end_sec = float(rs["end_sec"])
        if end_sec <= start_sec:
            raise ValueError(
                f"shot {i} has non-positive duration: start={start_sec} end={end_sec}"
            )
        shots.append(Shot(
            index=i,
            start_sec=start_sec,
            end_sec=end_sec,
            narration_excerpt=str(rs["narration_excerpt"]),
            visual_queries=visual_queries,
        ))

    # Monotonic starts
    for a, b in zip(shots, shots[1:]):
        if b.start_sec < a.start_sec:
            raise ValueError(
                f"shot starts not monotonic: {a.index} starts at {a.start_sec}, "
                f"{b.index} starts at {b.start_sec}"
            )

    # Coverage: shots must span [0, segment_duration] contiguously.
    if abs(shots[0].start_sec) > COVERAGE_TOLERANCE_SEC:
        raise ValueError(f"ShotPlan coverage: first shot starts at {shots[0].start_sec}")
    if abs(shots[-1].end_sec - segment_duration) > COVERAGE_TOLERANCE_SEC:
        raise ValueError(
            f"ShotPlan coverage: last shot ends at {shots[-1].end_sec}, "
            f"expected {segment_duration}"
        )
    for a, b in zip(shots, shots[1:]):
        if abs(a.end_sec - b.start_sec) > COVERAGE_TOLERANCE_SEC:
            raise ValueError(f"ShotPlan gap between shots {a.index} and {b.index}")

    return shots
```

- [ ] **Step 4: Run the tests**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_shot_planner.py -v`
Expected: PASS (all original tests still pass + 5 new validation tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/shot_planner.py tests/pipeline/test_shot_planner.py
git commit -m "feat(shot-planner): reject invalid shot plans upfront [I1]"
```

---

## Task 4: Plumb style_anchor through the shot-plan path (I2)

**Files:**
- Modify: `src/pipeline/asset_selector.py:288-334` (_select_all_shot_plan) and `:336-396` (_select_for_shot_plan signature)
- Modify: `tests/pipeline/test_asset_selector_per_shot.py` (add plumbing test)

- [ ] **Step 1: Write a failing test that captures the style_anchor arg**

Append to `tests/pipeline/test_asset_selector_per_shot.py`:

```python
def test_select_all_shot_plan_plumbs_style_anchor_first_clip(monkeypatch):
    """When anchor_mode='first_clip', the shot-plan path must pass a non-None
    style_anchor into _select_for_shot_plan (derived from the hook segment's
    first asset). Today it hardcodes None — this test pins the fix."""
    from src.pipeline.asset_selector import AssetSelector, SegmentAssets, SelectionResult
    from src.pipeline.brief_processor import ScriptSegment, StyleConfig
    from src.pipeline.shot_planner import ShotPlan, Shot
    import numpy as np

    selector = AssetSelector()

    # Build two segments and a shot plan keyed by their segment_ids.
    seg1 = ScriptSegment(
        segment_text="hook", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    seg2 = ScriptSegment(
        segment_text="body", segment_type="body", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    shot = Shot(index=0, start_sec=0.0, end_sec=2.0, narration_excerpt="x", visual_queries=["q"])
    shot_plan = ShotPlan(shots_by_segment={seg1.segment_id: [shot], seg2.segment_id: [shot]})

    captured_style_anchors: list = []

    def fake_select_for_shot_plan(*, segment, shots, database, embedding_service,
                                  style_anchor, style_consistency, selected_asset_ids, tags=None):
        captured_style_anchors.append(style_anchor)
        # Return a minimal SegmentAssets with a fake asset that has a style_embedding
        from src.assets.database import AssetRecord
        from uuid import uuid4 as _uuid4
        fake_asset = AssetRecord(
            id=_uuid4(), file_path="x.mp4", filename="x.mp4", duration_seconds=2.0,
            content_embedding=np.ones(1152, dtype=np.float32),
            style_embedding=np.ones(1152, dtype=np.float32),
        )
        return SegmentAssets(
            segment=segment, assets=[fake_asset],
            total_duration=2.0, needs_trimming=False,
            avg_content_score=0.5, avg_style_score=0.5,
            per_asset_content_scores=[0.5], per_asset_style_scores=[0.5],
        )

    monkeypatch.setattr(selector, "_select_for_shot_plan", fake_select_for_shot_plan)

    style_cfg = StyleConfig(consistency=0.5, anchor_mode="first_clip", reference_path=None, tags=[])
    selector._select_all_shot_plan(
        segments=[seg1, seg2], shot_plan=shot_plan,
        database=MagicMock(), embedding_service=MagicMock(),
        style_config=style_cfg,
    )
    # The first (hook) segment has no prior anchor, so None is acceptable.
    # The second segment must see the style_embedding from the hook's first asset.
    assert len(captured_style_anchors) == 2
    assert captured_style_anchors[1] is not None, (
        "second segment must receive a non-None style_anchor from the hook clip"
    )
```

Ensure `from unittest.mock import MagicMock` and `import pytest` are already at the top of the file; if not, add them.

- [ ] **Step 2: Run the test to confirm it fails**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_asset_selector_per_shot.py::test_select_all_shot_plan_plumbs_style_anchor_first_clip -v`
Expected: FAIL — second captured style_anchor is `None` because the current implementation hardcodes it.

- [ ] **Step 3: Rewrite `_select_all_shot_plan` to resolve + plumb the style anchor**

Edit `src/pipeline/asset_selector.py`. Replace `_select_all_shot_plan`:

```python
def _select_all_shot_plan(
    self,
    segments: list[ScriptSegment],
    shot_plan: ShotPlan,
    database: AssetDatabase,
    embedding_service: EmbeddingService,
    style_config: StyleConfig,
) -> SelectionResult:
    """Dispatch per-shot retrieval for all segments using a ShotPlan.

    Style anchor handling mirrors the segment-level modes:
      * reference_clip: compute anchor from external reference file up-front
      * first_clip:     pick hook segment first, derive anchor from its first asset
      * average:        not yet supported with shot plan — fall back to None
      * none:           no style anchoring
    """
    anchor_mode = style_config.anchor_mode
    selected_asset_ids: set[UUID] = set()
    segment_assets_map: dict[str, SegmentAssets] = {}
    style_anchor: np.ndarray | None = None
    style_anchor_asset_id: UUID | None = None

    if anchor_mode == "reference_clip":
        if style_config.reference_path is None:
            raise ValueError("reference_clip mode requires reference_path, got None")
        if not style_config.reference_path.exists():
            raise FileNotFoundError(
                f"Reference clip not found: {style_config.reference_path}"
            )
        style_anchor = embedding_service.compute_style_vector(style_config.reference_path)

    def _select_one(seg, style_anchor_for_seg):
        shots = shot_plan.shots_for_segment(seg.segment_id)
        if shots:
            return self._select_for_shot_plan(
                segment=seg, shots=shots,
                database=database, embedding_service=embedding_service,
                style_anchor=style_anchor_for_seg,
                style_consistency=style_config.consistency,
                selected_asset_ids=selected_asset_ids,
                tags=style_config.tags,
            )
        return self._select_for_segment(
            segment=seg, database=database, embedding_service=embedding_service,
            style_anchor=style_anchor_for_seg, style_consistency=style_config.consistency,
            selected_asset_ids=selected_asset_ids,
            candidates_per_query=self.candidates_per_query,
            tags=style_config.tags,
        )

    if anchor_mode == "first_clip":
        # Find the hook segment (fall back to index 0 if none tagged hook)
        hook_idx = 0
        for i, seg in enumerate(segments):
            if seg.segment_type == "hook":
                hook_idx = i
                break
        hook_seg = segments[hook_idx]
        hook_sa = _select_one(hook_seg, None)  # no anchor for the hook itself
        segment_assets_map[hook_seg.segment_id] = hook_sa
        for a in hook_sa.assets:
            if a.id:
                selected_asset_ids.add(a.id)
            if style_anchor is None and a.style_embedding is not None:
                style_anchor = a.style_embedding
                style_anchor_asset_id = a.id
        if style_anchor is None:
            logger.warning(
                "No style_embedding on hook assets; shot-plan path proceeds without style anchor"
            )
        for seg in segments:
            if seg.segment_id == hook_seg.segment_id:
                continue
            sa = _select_one(seg, style_anchor)
            segment_assets_map[seg.segment_id] = sa
            for a in sa.assets:
                if a.id:
                    selected_asset_ids.add(a.id)
    else:
        for seg in segments:
            sa = _select_one(seg, style_anchor)
            segment_assets_map[seg.segment_id] = sa
            for a in sa.assets:
                if a.id:
                    selected_asset_ids.add(a.id)

    segment_assets_list = [segment_assets_map[seg.segment_id] for seg in segments]

    all_assets = [a for sa in segment_assets_list for a in sa.assets]

    all_query_embeddings = []
    for seg in segments:
        all_query_embeddings.append([
            embedding_service.embed_text(q) for q in seg.visual_search_queries
        ])

    effective_mode = anchor_mode if anchor_mode in ("first_clip", "reference_clip") else "none"
    return SelectionResult(
        segment_assets=segment_assets_list,
        style_anchor_asset_id=style_anchor_asset_id,
        style_coherence_score=self._compute_coherence(all_assets),
        anchor_mode=effective_mode,
        reference_path=style_config.reference_path if anchor_mode == "reference_clip" else None,
        query_embeddings_per_segment=all_query_embeddings,
        style_anchor_embedding=style_anchor,
    )
```

- [ ] **Step 4: Run the plumbing test**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_asset_selector_per_shot.py::test_select_all_shot_plan_plumbs_style_anchor_first_clip -v`
Expected: PASS.

- [ ] **Step 5: Run the broader tests to catch regressions**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/ -v --ignore=tests/integration`
Expected: PASS. The existing `test_aligned_v1_integration.py` uses `anchor_mode="none"` which lands in the else branch — unchanged behavior.

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/asset_selector.py tests/pipeline/test_asset_selector_per_shot.py
git commit -m "feat(asset-selector): plumb style_anchor through shot-plan path [I2]"
```

---

## Task 5: Add `shots` field to SegmentAssets

**Files:**
- Modify: `src/pipeline/asset_selector.py:41-58` (SegmentAssets dataclass + Shot import)

This is a tiny dataclass field addition so Task 6 has somewhere to put the shot data. No test — covered by Task 6's tests.

- [ ] **Step 1: Add the field**

Edit `src/pipeline/asset_selector.py`. At the top of the file, ensure `Shot` is importable:

```python
from src.pipeline.shot_planner import Shot, ShotPlan
```

(The existing file already imports `ShotPlan`; add `Shot` to the same line.)

Then update the dataclass:

```python
@dataclass
class SegmentAssets:
    """Selected assets for one script segment."""
    segment: ScriptSegment
    assets: list[AssetRecord]
    total_duration: float
    needs_trimming: bool
    avg_content_score: float
    avg_style_score: float
    per_asset_content_scores: list[float] = field(default_factory=list)
    per_asset_style_scores: list[float] = field(default_factory=list)
    alternatives: list[list[AssetRecord]] = field(default_factory=list)
    per_alternative_content_scores: list[list[float]] = field(default_factory=list)
    per_alternative_style_scores: list[list[float]] = field(default_factory=list)
    clip_duration_overrides: list[float | None] = field(default_factory=list)
    initial_clip_durations: list[float] = field(default_factory=list)
    clip_trim_specs: list[TrimSpec] = field(default_factory=list)
    per_asset_judge_scores: list[float] = field(default_factory=list)
    shots: list[Shot] | None = None  # Phase 2a: originating Shot per clip slot (shot-plan path only)
```

- [ ] **Step 2: Run the full suite to catch any construction-site regressions**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/ -x --ignore=tests/integration -q`
Expected: PASS. The default is `None`, so existing `SegmentAssets(...)` call sites don't need updates.

- [ ] **Step 3: Commit**

```bash
git add src/pipeline/asset_selector.py
git commit -m "feat(segment-assets): add optional shots field for shot-plan provenance"
```

---

## Task 6: Return alternatives from `_select_for_shot` and populate on SegmentAssets

**Files:**
- Modify: `src/pipeline/asset_selector.py:398-506` (_select_for_shot) and `:336-396` (_select_for_shot_plan)
- Modify: `tests/pipeline/test_asset_selector_per_shot.py` (alternatives + shots field tests)

- [ ] **Step 1: Write failing tests**

Append to `tests/pipeline/test_asset_selector_per_shot.py`:

```python
def test_shot_plan_populates_alternatives_and_shots(monkeypatch):
    """The shot-plan path must fill sa.alternatives and sa.shots 1:1 with picks."""
    from src.pipeline.asset_selector import AssetSelector
    from src.pipeline.brief_processor import ScriptSegment, StyleConfig
    from src.pipeline.shot_planner import ShotPlan, Shot
    from src.assets.database import AssetRecord
    from uuid import uuid4 as _uuid4
    import numpy as np

    # Build fake assets: 6 total, all with distinct IDs and content embeddings.
    def _mk(i):
        return AssetRecord(
            id=_uuid4(),
            file_path=f"a{i}.mp4",
            filename=f"a{i}.mp4",
            duration_seconds=3.0,
            content_embedding=np.array([float(i)] * 1152, dtype=np.float32) / 10.0,
            style_embedding=np.array([0.5] * 1152, dtype=np.float32),
        )
    pool = [_mk(i) for i in range(6)]

    class FakeDB:
        def search_by_content(self, embedding, limit, filters=None):
            return pool
        def get_keyframes_for_assets(self, ids):
            return {aid: [] for aid in ids}

    class FakeEmb:
        def embed_text(self, q):
            return np.ones(1152, dtype=np.float32)

    selector = AssetSelector()

    seg = ScriptSegment(
        segment_text="hello",
        segment_type="hook",
        target_duration=3.0,
        visual_search_queries=["q"],
        visual_style_hint="",
    )
    shot = Shot(index=0, start_sec=0.0, end_sec=3.0, narration_excerpt="hello", visual_queries=["q"])
    shot_plan = ShotPlan(shots_by_segment={seg.segment_id: [shot]})
    style_cfg = StyleConfig(consistency=0.5, anchor_mode="none", reference_path=None, tags=[])

    result = selector.select(
        segments=[seg], style_config=style_cfg,
        database=FakeDB(), embedding_service=FakeEmb(),
        shot_plan=shot_plan,
    )

    sa = result.segment_assets[0]
    # shots field aligned 1:1 with assets
    assert sa.shots is not None
    assert len(sa.shots) == len(sa.assets)
    assert sa.shots[0] is shot
    # alternatives non-empty for the single clip slot
    assert len(sa.alternatives) == 1
    assert len(sa.alternatives[0]) > 0
    # per_alternative scores aligned
    assert len(sa.per_alternative_content_scores) == 1
    assert len(sa.per_alternative_content_scores[0]) == len(sa.alternatives[0])
```

- [ ] **Step 2: Run the test to confirm it fails**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_asset_selector_per_shot.py::test_shot_plan_populates_alternatives_and_shots -v`
Expected: FAIL — `sa.shots` is `None` and `sa.alternatives` is empty in current code.

- [ ] **Step 3: Extend `_select_for_shot` to return alternatives**

Edit `src/pipeline/asset_selector.py`. In `_select_for_shot`, change the return type and return statements to include runner-ups. Replace the function body (keeping the signature parameters identical):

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
) -> tuple[
    AssetRecord | None,
    float,
    float,
    float | None,
    float | None,
    list[AssetRecord],
    list[float],
    list[float],
]:
    """Retrieve top-K for one shot, score, return best unused asset + runner-ups.

    Returns (best_asset, content_score, style_score, anchor_ts, judge_score,
             alternatives, alt_content_scores, alt_style_scores). The alternatives
    list contains up to 5 runner-ups from the same shot's scored pool (excluding
    the winner and anything already used). Scores are re-computed per-asset.

    On miss: (None, 0.0, 0.0, None, None, [], [], []).
    """
    query_embeddings = [embedding_service.embed_text(q) for q in shot.visual_queries]
    candidates = self._fetch_candidates(
        query_embeddings=query_embeddings, database=database,
        limit=self.top_k_per_query, tags=tags,
        segment_target_duration=shot.duration,
    )
    valid = [a for a in candidates.values() if a.content_embedding is not None]
    if not valid:
        return None, 0.0, 0.0, None, None, [], [], []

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
        return None, 0.0, 0.0, None, None, [], [], []

    scored.sort(key=lambda x: x[0][0], reverse=True)

    def _build_alts(winner_id):
        alts = [a for (_s, a) in scored if a.id != winner_id][:5]
        alt_cs, alt_ss = [], []
        for alt in alts:
            kfs = keyframes_map.get(alt.id, [])
            alt_cs.append(keyframe_content_score(query_embeddings, kfs, alt.content_embedding))
            alt_ss.append(keyframe_style_score(style_anchor, kfs, alt.style_embedding))
        return alts, alt_cs, alt_ss

    # Vision-judge reranker: optional, feature-flagged off by default.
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
            winner = next(
                ((sc, a) for (sc, a) in top_k if str(a.id) == verdict.asset_id),
                None,
            )
            if winner is not None:
                (score_tuple, winner_asset) = winner
                scorer_composite, anchor_ts_win = score_tuple
                judge_score = verdict.score / 100.0
                alts, alt_cs, alt_ss = _build_alts(winner_asset.id)
                return (
                    winner_asset, scorer_composite, 0.0, anchor_ts_win, judge_score,
                    alts, alt_cs, alt_ss,
                )

    (best_score, anchor_ts), best = scored[0]
    alts, alt_cs, alt_ss = _build_alts(best.id)
    return best, best_score, 0.0, anchor_ts, None, alts, alt_cs, alt_ss
```

- [ ] **Step 4: Update `_select_for_shot_plan` to capture and store**

Edit `src/pipeline/asset_selector.py`. Replace `_select_for_shot_plan`:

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
    """Per-shot retrieval: one clip per shot, trimmed to shot duration."""
    picked: list[AssetRecord] = []
    trim_specs: list[TrimSpec] = []
    used: set[UUID] = set(selected_asset_ids)
    per_content: list[float] = []
    per_style: list[float] = []
    per_judge: list[float] = []
    shots_for_picked: list[Shot] = []
    alternatives_per_slot: list[list[AssetRecord]] = []
    alt_content_per_slot: list[list[float]] = []
    alt_style_per_slot: list[list[float]] = []

    for shot in shots:
        (asset, content_score, style_score, anchor_ts, judge_score,
         alts, alt_cs, alt_ss) = self._select_for_shot(
            shot=shot, database=database, embedding_service=embedding_service,
            style_anchor=style_anchor, style_consistency=style_consistency,
            already_used=used, tags=tags,
        )
        if asset is None:
            continue
        used.add(asset.id)
        picked.append(asset)
        per_content.append(content_score)
        per_style.append(style_score)
        if judge_score is not None:
            per_judge.append(judge_score)
        shots_for_picked.append(shot)
        alternatives_per_slot.append(alts)
        alt_content_per_slot.append(alt_cs)
        alt_style_per_slot.append(alt_ss)
        clip_dur = asset.duration_seconds or 0.0
        anchor = anchor_ts if anchor_ts is not None else clip_dur / 2.0
        raw_start = anchor - shot.duration / 2.0
        start = max(0.0, min(max(0.0, clip_dur - shot.duration), raw_start))
        trim_specs.append(TrimSpec(
            start_sec=start, duration_sec=shot.duration, anchor_keyframe_ts=anchor_ts,
        ))

    if not picked:
        raise ValueError(
            f"ShotPlan path picked 0 clips for segment '{segment.segment_text[:40]}'"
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

- [ ] **Step 5: Run the tests**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_asset_selector_per_shot.py -v`
Expected: PASS (including the new alternatives + shots test).

- [ ] **Step 6: Run the full suite**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/ -x --ignore=tests/integration -q`
Expected: PASS. Existing `_select_for_shot` call sites (only `_select_for_shot_plan`) already updated above.

- [ ] **Step 7: Commit**

```bash
git add src/pipeline/asset_selector.py tests/pipeline/test_asset_selector_per_shot.py
git commit -m "feat(asset-selector): shot-plan path emits alternatives and shots provenance [D]"
```

---

## Task 7: replace_clip_in_selection recomputes trim from Shot

**Files:**
- Modify: `src/ui/pipeline_runner.py:205-276` (replace_clip_in_selection)
- Test: `tests/ui/test_pipeline_runner_replace.py` (new)

- [ ] **Step 1: Write the failing test**

Create `tests/ui/test_pipeline_runner_replace.py`:

```python
"""Tests for PipelineRunner.replace_clip_in_selection shot-plan handling."""
from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import numpy as np

from src.pipeline.asset_selector import SegmentAssets, SelectionResult, TrimSpec
from src.pipeline.brief_processor import ScriptSegment
from src.pipeline.shot_planner import Shot
from src.assets.database import AssetRecord


def _mk_asset(duration_sec: float) -> AssetRecord:
    return AssetRecord(
        id=uuid4(),
        file_path="x.mp4",
        filename="x.mp4",
        duration_seconds=duration_sec,
        content_embedding=np.ones(1152, dtype=np.float32),
        style_embedding=np.ones(1152, dtype=np.float32),
    )


def _mk_runner():
    from src.ui.pipeline_runner import PipelineRunner
    runner = PipelineRunner.__new__(PipelineRunner)  # bypass __init__
    fake_db = MagicMock()
    fake_db.get_keyframes_for_assets.return_value = {}
    runner.database = fake_db
    fake_selector = MagicMock()
    fake_selector._compute_coherence.return_value = 0.9
    runner.asset_selector = fake_selector
    return runner


def test_replace_clip_shot_plan_recomputes_trim_from_shot_duration():
    """When replacing a shot-plan clip, the new trim_spec must use shot.duration."""
    runner = _mk_runner()
    seg = ScriptSegment(
        segment_text="x", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    shot = Shot(index=0, start_sec=0.0, end_sec=1.5, narration_excerpt="x", visual_queries=["q"])
    old_asset = _mk_asset(5.0)
    sa = SegmentAssets(
        segment=seg,
        assets=[old_asset],
        total_duration=1.5,
        needs_trimming=False,
        avg_content_score=0.5,
        avg_style_score=0.5,
        per_asset_content_scores=[0.5],
        per_asset_style_scores=[0.5],
        alternatives=[[]],
        per_alternative_content_scores=[[]],
        per_alternative_style_scores=[[]],
        clip_trim_specs=[TrimSpec(start_sec=1.0, duration_sec=1.5, anchor_keyframe_ts=1.75)],
        shots=[shot],
    )
    selection = SelectionResult(
        segment_assets=[sa], style_anchor_asset_id=None,
        style_coherence_score=0.9, anchor_mode="none",
    )

    new_asset = _mk_asset(4.0)
    updated = runner.replace_clip_in_selection(
        selection=selection,
        segment_index=0,
        clip_index=0,
        new_asset=new_asset,
        query_embeddings=[np.ones(1152, dtype=np.float32)],
        style_anchor=None,
    )
    sa2 = updated.segment_assets[0]
    assert sa2.assets[0] is new_asset
    assert len(sa2.clip_trim_specs) == 1
    # trim duration must still equal the original shot's duration
    assert sa2.clip_trim_specs[0].duration_sec == 1.5
    # start must fit inside the new asset (duration 4.0)
    assert 0.0 <= sa2.clip_trim_specs[0].start_sec <= 2.5


def test_replace_clip_non_shot_plan_uses_legacy_path():
    """sa.shots=None should route through the existing duration-override path."""
    runner = _mk_runner()
    seg = ScriptSegment(
        segment_text="x", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    old_asset = _mk_asset(3.0)
    sa = SegmentAssets(
        segment=seg,
        assets=[old_asset],
        total_duration=3.0,
        needs_trimming=False,
        avg_content_score=0.5,
        avg_style_score=0.5,
        per_asset_content_scores=[0.5],
        per_asset_style_scores=[0.5],
        alternatives=[[]],
        per_alternative_content_scores=[[]],
        per_alternative_style_scores=[[]],
        shots=None,
    )
    selection = SelectionResult(
        segment_assets=[sa], style_anchor_asset_id=None,
        style_coherence_score=0.9, anchor_mode="none",
    )

    new_asset = _mk_asset(2.5)
    updated = runner.replace_clip_in_selection(
        selection=selection,
        segment_index=0,
        clip_index=0,
        new_asset=new_asset,
        query_embeddings=[np.ones(1152, dtype=np.float32)],
        style_anchor=None,
    )
    sa2 = updated.segment_assets[0]
    assert sa2.assets[0] is new_asset
    # legacy path: total_duration recomputed from natural durations
    assert abs(sa2.total_duration - 2.5) < 0.01
```

- [ ] **Step 2: Run the test to confirm it fails**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/ui/test_pipeline_runner_replace.py -v`
Expected: FAIL — `replace_clip_in_selection` does not touch `clip_trim_specs` at all today, so `duration_sec` stays `1.5` but `start_sec` stays `1.0` (which is out of bounds for the 4.0s new asset); also the test assertion on duration passing by coincidence doesn't prove the shot-plan branch runs. The legacy test passes, confirming the baseline.

(If the first test happens to pass coincidentally on `duration_sec` — which it will, because old trim_spec is unchanged — then the test isn't strong enough. Tighten by adding a new asset with `duration_seconds=1.0` so the old trim_spec becomes invalid.)

Replace `_mk_asset(4.0)` with `_mk_asset(1.0)` in the first test, and update the bounds assertion to:

```python
    assert sa2.clip_trim_specs[0].duration_sec == 1.0  # clamped to new asset
    assert sa2.clip_trim_specs[0].start_sec == 0.0
```

Actually the semantics should be: if the new asset is shorter than `shot.duration`, we clamp the trim to the new asset's full duration (best effort — the render will use whatever is available). Document this as part of the behavior.

- [ ] **Step 3: Implement the shot-plan branch in `replace_clip_in_selection`**

Edit `src/ui/pipeline_runner.py`. Replace `replace_clip_in_selection`:

```python
def replace_clip_in_selection(
    self,
    selection: SelectionResult,
    segment_index: int,
    clip_index: int,
    new_asset: AssetRecord,
    query_embeddings: list[np.ndarray],
    style_anchor: np.ndarray | None,
    duration_override: float | None = None,
) -> SelectionResult:
    """Replace a clip in the selection and recalculate scores.

    Mutates ``selection`` in place and returns the same instance. Branches on
    shot-plan provenance:

      * If ``sa.shots[clip_index]`` is set, the replacement is a shot-plan clip:
        recompute the trim_spec using the originating Shot's duration, clamped
        to the new asset's natural duration when the new asset is shorter.
        VisionJudge is NOT re-run (deferred to Phase 2c).
      * Otherwise, falls through to the legacy duration-override path.
    """
    from src.assets.database import keyframe_content_score, keyframe_style_score

    sa = selection.segment_assets[segment_index]
    sa.assets[clip_index] = new_asset

    is_shot_plan_clip = (
        sa.shots is not None
        and clip_index < len(sa.shots)
        and sa.shots[clip_index] is not None
    )

    if is_shot_plan_clip:
        shot = sa.shots[clip_index]
        natural = new_asset.duration_seconds or 0.0
        trim_dur = min(shot.duration, natural) if natural > 0 else shot.duration

        # Recompute anchor against the new asset's keyframes (best-effort)
        kfs_map = self.database.get_keyframes_for_assets(
            [new_asset.id] if new_asset.id else [],
        )
        kfs = kfs_map.get(new_asset.id) if new_asset.id else None
        anchor_ts: float | None = None
        if kfs:
            # Pick the keyframe closest to the clip midpoint
            mid = natural / 2.0
            anchor_ts = min(kfs, key=lambda k: abs(k.timestamp_sec - mid)).timestamp_sec

        anchor = anchor_ts if anchor_ts is not None else natural / 2.0
        raw_start = anchor - trim_dur / 2.0
        start = max(0.0, min(max(0.0, natural - trim_dur), raw_start))

        # Ensure clip_trim_specs has a slot for this clip
        while len(sa.clip_trim_specs) <= clip_index:
            sa.clip_trim_specs.append(
                TrimSpec(start_sec=0.0, duration_sec=trim_dur, anchor_keyframe_ts=None)
            )
        sa.clip_trim_specs[clip_index] = TrimSpec(
            start_sec=start, duration_sec=trim_dur, anchor_keyframe_ts=anchor_ts,
        )
    else:
        # Legacy path: duration_override clamped to natural duration
        if duration_override is not None and duration_override > 0:
            natural = new_asset.duration_seconds or 0.0
            if natural > 0 and duration_override > natural:
                logger.warning(
                    "duration_override (%.2fs) exceeds natural duration (%.2fs); clamping",
                    duration_override, natural,
                )
                duration_override = natural

        if len(sa.clip_duration_overrides) > len(sa.assets):
            sa.clip_duration_overrides = sa.clip_duration_overrides[:len(sa.assets)]
        while len(sa.clip_duration_overrides) < len(sa.assets):
            sa.clip_duration_overrides.append(None)
        sa.clip_duration_overrides[clip_index] = duration_override

    # Recalculate scores for the replaced clip (shared path)
    kfs_map = self.database.get_keyframes_for_assets(
        [new_asset.id] if new_asset.id else [],
    )
    kfs = kfs_map.get(new_asset.id) if new_asset.id else None
    sa.per_asset_content_scores[clip_index] = keyframe_content_score(
        query_embeddings, kfs, new_asset.content_embedding,
    )
    sa.per_asset_style_scores[clip_index] = keyframe_style_score(
        style_anchor, kfs, new_asset.style_embedding,
    )

    if sa.per_asset_content_scores:
        sa.avg_content_score = sum(sa.per_asset_content_scores) / len(sa.per_asset_content_scores)
    if sa.per_asset_style_scores:
        sa.avg_style_score = sum(sa.per_asset_style_scores) / len(sa.per_asset_style_scores)

    # Recalculate total duration
    if is_shot_plan_clip:
        sa.total_duration = sum(t.duration_sec for t in sa.clip_trim_specs)
    else:
        def effective_dur(i: int, asset) -> float:
            ov = sa.clip_duration_overrides[i] if i < len(sa.clip_duration_overrides) else None
            if ov is not None and ov > 0:
                return ov
            return asset.duration_seconds or 0.0
        sa.total_duration = sum(effective_dur(i, a) for i, a in enumerate(sa.assets))
    sa.needs_trimming = sa.total_duration > sa.segment.target_duration

    # Recalculate overall style coherence
    all_assets = [a for seg_a in selection.segment_assets for a in seg_a.assets]
    selection.style_coherence_score = self.asset_selector._compute_coherence(all_assets)

    return selection
```

Import `TrimSpec` at the top of `src/ui/pipeline_runner.py` if it's not already imported (it probably isn't since the old code didn't need it):

```python
from src.pipeline.asset_selector import ..., TrimSpec
```

- [ ] **Step 4: Run the test**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/ui/test_pipeline_runner_replace.py -v`
Expected: PASS (both tests).

- [ ] **Step 5: Run the full suite**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/ -x --ignore=tests/integration -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/ui/pipeline_runner.py tests/ui/test_pipeline_runner_replace.py
git commit -m "feat(pipeline-runner): shot-plan-aware clip replacement [D]"
```

---

## Task 8: Update the aligned_v1 integration test

**Files:**
- Modify: `tests/pipeline/test_aligned_v1_integration.py`

- [ ] **Step 1: Add assertions for shots and alternatives population**

Locate the existing `test_aligned_v1_integration` test (or equivalent). After the selection call, add assertions that exercise the new invariants. Append at the end of the assertions block (wherever `sa.per_asset_judge_scores` is already asserted):

```python
    # Phase 2a: shot provenance and alternatives
    for sa in result.segment_assets:
        assert sa.shots is not None, "shot-plan path must set sa.shots"
        assert len(sa.shots) == len(sa.assets), (
            f"shots/assets mismatch: {len(sa.shots)} shots vs {len(sa.assets)} assets"
        )
        assert len(sa.alternatives) == len(sa.assets), (
            f"alternatives must be one list per clip slot"
        )
        assert len(sa.per_alternative_content_scores) == len(sa.assets)
        assert len(sa.per_alternative_style_scores) == len(sa.assets)

    # At least one slot has a non-empty alternatives list (the fake DB provides enough)
    assert any(len(alts) > 0 for sa in result.segment_assets for alts in sa.alternatives)
```

- [ ] **Step 2: Run the integration test**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_aligned_v1_integration.py -v`
Expected: PASS.

- [ ] **Step 3: Run the full suite one more time**

Run: `PYTHONPATH=. .venv/bin/python -m pytest tests/ --ignore=tests/integration -q`
Expected: PASS (all 151+ tests).

- [ ] **Step 4: Commit**

```bash
git add tests/pipeline/test_aligned_v1_integration.py
git commit -m "test(aligned-v1): assert shots provenance and alternatives [2a]"
```

---

## Task 9: Harness regression rerun

**Files:** no code changes, measurement only.

- [ ] **Step 1: Verify `prompts/shot_planner.md` exists in the main repo root**

The harness chdirs to main. Check:

```bash
ls /Users/Dmytro/PycharmProjects/creative_pipeline/prompts/shot_planner.md
```

If missing, copy from the worktree:

```bash
cp prompts/shot_planner.md /Users/Dmytro/PycharmProjects/creative_pipeline/prompts/shot_planner.md
```

- [ ] **Step 2: Verify docker postgres is up**

```bash
docker ps | grep creative_pipeline-db-1
```

Expected: one running container on port 5432. If missing, start it from the main repo:

```bash
docker compose -f /Users/Dmytro/PycharmProjects/creative_pipeline/docker-compose.yml -p creative_pipeline up -d db
```

- [ ] **Step 3: Run the harness**

From the worktree:

```bash
PYTHONPATH=. .venv/bin/python scripts/eval_alignment.py --variant aligned_v1 --out reports/phase2a-regression-2026-04-14
```

Expected: completes in 10–15 min (Gemini latency). Look for the final `layer2` section in the output.

- [ ] **Step 4: Read the regression report**

```bash
cat reports/phase2a-regression-2026-04-14/report.md
```

Acceptance gate:
- L2 overall ≥ 83 (no regression from Phase 1.5's 83.7)
- L2 semantic ≥ 87 (was 88.2)
- L2 action ≥ 72 (was 73.5)
- L2 beat ≥ 90 (was 92.0)
- Worst moments count ≤ 2

If any metric regresses below its floor, STOP and investigate — do not mark Phase 2a complete.

- [ ] **Step 5: Commit the report**

```bash
git add reports/phase2a-regression-2026-04-14/
git commit -m "docs(eval): phase 2a regression rerun"
```

- [ ] **Step 6: Update the handoff doc**

Append a Phase 2a completion section to `docs/superpowers/HANDOFF-alignment-phase2-start.md` (or create a new `HANDOFF-alignment-phase2a-results.md`) with the final metrics and a note that 2b (tiered toggle) is the next pickup.

```bash
git add docs/superpowers/
git commit -m "docs: phase 2a complete, handoff updated for 2b"
```

---

## Self-Review Results

**Spec coverage check:**
- ✅ C3 (segment_id) → Tasks 1, 2
- ✅ I2 (style_anchor plumbing) → Task 4
- ✅ D (scene replacement) → Tasks 5, 6, 7
- ✅ I1 (ShotPlanner validation) → Task 3
- ✅ Success criterion "feature flags still default to False" → unchanged, no task needed
- ✅ Success criterion "harness rerun L2 ≥ 83" → Task 9
- ✅ All new tests from spec Testing section covered across Tasks 1, 3, 4, 6, 7, 8

**Type consistency check:**
- `segment_id: str` used consistently in Tasks 1, 2, 4 (lookup key, plan_brief, _select_all_shot_plan)
- `ShotPlan.shots_by_segment: dict[str, list[Shot]]` matches in Tasks 2, 4, 6
- `SegmentAssets.shots: list[Shot] | None` consistent in Tasks 5, 6, 7, 8
- `_select_for_shot` 8-tuple return type matches between Task 6 definition and Task 6 call site
- `replace_clip_in_selection` signature unchanged from current baseline — only body logic changes

**Placeholder scan:** None found. All test bodies have real assertions, all code blocks are complete, all commands are concrete.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-14-alignment-phase2a.md`. Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration.

**2. Inline Execution** — execute tasks in this session using `executing-plans`, batch execution with checkpoints.

**Which approach?**
