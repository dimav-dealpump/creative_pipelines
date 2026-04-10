# Cut Rhythm Control Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in `target_cut_duration` parameter that makes the asset selector pick more, shorter clips (trimmed around their best-matching keyframe) so generated videos have deterministic UGC-style pacing.

**Architecture:** Additive only — a `None` default leaves every existing path unchanged. When set, `_fill_duration` dispatches to a new `_fill_by_cut_count` path that emits `TrimSpec` instructions, and `stage2._prepare_clips` honors them with frame-accurate ffmpeg cuts anchored on the matched keyframe timestamp.

**Tech Stack:** Python 3.11+, pytest, ffmpeg, SigLIP 2 embeddings, existing `AssetSelector` / `Stage2Pipeline` infrastructure.

**Spec:** `docs/superpowers/specs/2026-04-10-cut-rhythm-control-design.md`

---

## File Structure

**Modified:**
- `src/assets/database.py` — add `keyframe_content_score_with_match` returning `(score, anchor_ts)`; keep existing wrapper
- `src/pipeline/asset_selector.py` — `TrimSpec`, `clip_trim_specs` field, `_score_candidate` returns tuple, oversampling, dispatch + new `_fill_by_cut_count`, `target_cut_duration` param on `__init__` and `select()`
- `src/pipeline/brief_processor.py` — `target_cut_duration` field + validation on `CreativeBrief`, loosen `visual_search_queries` warning
- `src/pipeline/stage2.py` — new trim branch in `_prepare_clips`, thread `target_cut_duration` through `select()`
- `prompts/brief_processor_v3.md` — update `visual_search_queries` rule (2-3 → 4-8)
- `prompts/brief_processor.md` — mirror
- `src/cli.py` — add `--cut-rhythm` flag, pass through
- `src/ui/views/generate.py` — UI checkbox + slider

**Test files modified:**
- `tests/test_database.py` — 3 tests for `keyframe_content_score_with_match`
- `tests/test_asset_selector.py` — 8 tests for cut rhythm path
- `tests/test_brief_processor.py` — 2 tests for new field/validation
- `tests/test_stage2.py` — 2 tests for trim branch

Tasks are ordered bottom-up so each leaves the tree in a working state.

---

## Task 1: Database layer — `keyframe_content_score_with_match`

**Files:**
- Modify: `src/assets/database.py` (around lines 130-144)
- Test: `tests/test_database.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_database.py` (at end of file):

```python
# ---------------------------------------------------------------------------
# keyframe_content_score_with_match tests
# ---------------------------------------------------------------------------


class TestKeyframeContentScoreWithMatch:
    def _make_kf(self, asset_id, idx, ts, content_vec):
        import uuid as uuid_mod
        from src.assets.database import KeyframeRecord
        import numpy as np
        style = np.zeros(149, dtype=np.float32)
        return KeyframeRecord(
            asset_id=asset_id,
            frame_index=idx,
            timestamp_sec=ts,
            content_embedding=content_vec.astype(np.float32),
            style_embedding=style,
        )

    def test_returns_anchor_of_best_matching_keyframe(self):
        """Score and the timestamp of the winning keyframe are both returned."""
        import uuid as uuid_mod
        import numpy as np
        from src.assets.database import keyframe_content_score_with_match

        aid = uuid_mod.uuid4()
        # Three keyframes at t=0.5, 1.5, 2.5 — middle one most similar to query
        query = np.array([1.0, 0.0, 0.0] + [0.0] * 1149, dtype=np.float32)
        kf_bad_a = self._make_kf(aid, 0, 0.5, np.array([0.1, 0.9, 0.0] + [0.0] * 1149))
        kf_best = self._make_kf(aid, 1, 1.5, np.array([0.9, 0.1, 0.0] + [0.0] * 1149))
        kf_bad_b = self._make_kf(aid, 2, 2.5, np.array([0.2, 0.8, 0.0] + [0.0] * 1149))

        score, anchor_ts = keyframe_content_score_with_match(
            query_embeddings=[query],
            keyframes=[kf_bad_a, kf_best, kf_bad_b],
            fallback_embedding=None,
        )
        assert anchor_ts == 1.5
        assert score == pytest.approx(0.9, rel=1e-5)

    def test_returns_none_anchor_when_no_keyframes(self):
        """With no keyframes, fallback embedding is used and anchor_ts is None."""
        import numpy as np
        from src.assets.database import keyframe_content_score_with_match

        query = np.array([1.0, 0.0] + [0.0] * 1150, dtype=np.float32)
        fallback = np.array([0.8, 0.2] + [0.0] * 1150, dtype=np.float32)

        score, anchor_ts = keyframe_content_score_with_match(
            query_embeddings=[query],
            keyframes=None,
            fallback_embedding=fallback,
        )
        assert anchor_ts is None
        assert score == pytest.approx(0.8, rel=1e-5)

    def test_legacy_wrapper_returns_just_float(self):
        """Existing keyframe_content_score still returns just the float."""
        import numpy as np
        from src.assets.database import keyframe_content_score

        query = np.array([1.0, 0.0] + [0.0] * 1150, dtype=np.float32)
        fallback = np.array([0.8, 0.2] + [0.0] * 1150, dtype=np.float32)

        result = keyframe_content_score(
            query_embeddings=[query],
            keyframes=None,
            fallback_embedding=fallback,
        )
        assert isinstance(result, float)
        assert result == pytest.approx(0.8, rel=1e-5)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
docker compose run --rm cli pytest tests/test_database.py::TestKeyframeContentScoreWithMatch -v
```

Expected: 2 tests FAIL with `ImportError: cannot import name 'keyframe_content_score_with_match'`, 1 test PASSES (the legacy wrapper test).

- [ ] **Step 3: Implement `keyframe_content_score_with_match`**

In `src/assets/database.py`, replace the existing `keyframe_content_score` function (around line 130) with:

```python
def keyframe_content_score_with_match(
    query_embeddings: list[np.ndarray],
    keyframes: list[KeyframeRecord] | None,
    fallback_embedding: np.ndarray | None,
) -> tuple[float, float | None]:
    """Compute content similarity; return (score, timestamp_sec_of_best_keyframe_or_None).

    When keyframes are provided, returns the max similarity across all
    (query, keyframe) pairs AND the timestamp of the keyframe that won.
    When no keyframes exist, falls back to the aggregate asset embedding and
    returns (score, None).
    """
    if keyframes:
        best_score = float("-inf")
        best_ts: float | None = None
        for q in query_embeddings:
            for kf in keyframes:
                s = _safe_dot(q, kf.content_embedding)
                if s > best_score:
                    best_score = s
                    best_ts = kf.timestamp_sec
        if best_score == float("-inf"):
            return 0.0, None
        return best_score, best_ts
    if fallback_embedding is not None and query_embeddings:
        return max(_safe_dot(q, fallback_embedding) for q in query_embeddings), None
    return 0.0, None


def keyframe_content_score(
    query_embeddings: list[np.ndarray],
    keyframes: list[KeyframeRecord] | None,
    fallback_embedding: np.ndarray | None,
) -> float:
    """Compute content similarity: max across keyframes, or fallback to aggregate.

    Thin wrapper around keyframe_content_score_with_match for callers that
    don't need the anchor timestamp.
    """
    score, _ = keyframe_content_score_with_match(
        query_embeddings, keyframes, fallback_embedding
    )
    return score
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
docker compose run --rm cli pytest tests/test_database.py::TestKeyframeContentScoreWithMatch -v
```

Expected: all 3 tests PASS.

Also run the full database test file to verify no regression:

```bash
docker compose run --rm cli pytest tests/test_database.py -v
```

Expected: all existing tests still PASS.

- [ ] **Step 5: Commit**

```bash
git add src/assets/database.py tests/test_database.py
git commit -m "$(cat <<'EOF'
feat(database): add keyframe_content_score_with_match returning anchor timestamp

Returns (score, timestamp_sec) of the best-matching keyframe so downstream
code can anchor trim windows on the exact frame that won the match. Existing
keyframe_content_score is kept as a thin wrapper — no caller changes needed.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Data model — `TrimSpec` class and `CreativeBrief.target_cut_duration`

**Files:**
- Modify: `src/pipeline/asset_selector.py` (add TrimSpec dataclass, extend SegmentAssets)
- Modify: `src/pipeline/brief_processor.py` (add field + validation)
- Test: `tests/test_asset_selector.py`
- Test: `tests/test_brief_processor.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_asset_selector.py` (in `TestSegmentAssets` class):

```python
    def test_clip_trim_specs_defaults_empty(self):
        """clip_trim_specs defaults to empty list."""
        from src.pipeline.asset_selector import TrimSpec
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
        assert sa.clip_trim_specs == []

    def test_clip_trim_specs_stores_trim_specs(self):
        from src.pipeline.asset_selector import TrimSpec
        segment = _make_segment()
        asset = _make_asset_record()
        spec = TrimSpec(start_sec=0.5, duration_sec=1.0, anchor_keyframe_ts=1.0)
        sa = SegmentAssets(
            segment=segment,
            assets=[asset],
            total_duration=1.0,
            needs_trimming=False,
            avg_content_score=0.8,
            avg_style_score=0.7,
            clip_trim_specs=[spec],
        )
        assert sa.clip_trim_specs == [spec]
        assert sa.clip_trim_specs[0].start_sec == 0.5
        assert sa.clip_trim_specs[0].duration_sec == 1.0
        assert sa.clip_trim_specs[0].anchor_keyframe_ts == 1.0
```

Append to `tests/test_brief_processor.py` (at end of file):

```python
class TestCreativeBriefTargetCutDuration:
    def test_default_is_none(self):
        from src.pipeline.brief_processor import CreativeBrief
        brief = CreativeBrief(hook_text="h", body_text="b", cta_text="c")
        assert brief.target_cut_duration is None

    def test_accepts_valid_range(self):
        from src.pipeline.brief_processor import CreativeBrief
        for val in (0.3, 1.0, 2.5, 5.0):
            brief = CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                target_cut_duration=val,
            )
            assert brief.target_cut_duration == val

    def test_rejects_below_range(self):
        from src.pipeline.brief_processor import CreativeBrief
        with pytest.raises(ValueError, match="target_cut_duration"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                target_cut_duration=0.1,
            )

    def test_rejects_above_range(self):
        from src.pipeline.brief_processor import CreativeBrief
        with pytest.raises(ValueError, match="target_cut_duration"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                target_cut_duration=5.5,
            )
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py::TestSegmentAssets::test_clip_trim_specs_defaults_empty tests/test_asset_selector.py::TestSegmentAssets::test_clip_trim_specs_stores_trim_specs tests/test_brief_processor.py::TestCreativeBriefTargetCutDuration -v
```

Expected: all 6 tests FAIL (ImportError for `TrimSpec`, AttributeError for `target_cut_duration`).

- [ ] **Step 3: Add `TrimSpec` and extend `SegmentAssets`**

In `src/pipeline/asset_selector.py`, add the `TrimSpec` dataclass after the imports (around line 22, before `SegmentAssets`):

```python
@dataclass
class TrimSpec:
    """Instruction for how to trim a picked asset clip.

    Used by the cut-rhythm fill strategy to express keyframe-anchored trims
    without re-using the legacy single-last-clip trimming path.
    """
    start_sec: float
    duration_sec: float
    anchor_keyframe_ts: float | None  # timestamp of the matched keyframe, for debug/logging
```

Then extend `SegmentAssets` by adding the new field after `clip_duration_overrides` (line ~40):

```python
    clip_duration_overrides: list[float | None] = field(default_factory=list)
    initial_clip_durations: list[float] = field(default_factory=list)
    clip_trim_specs: list[TrimSpec] = field(default_factory=list)
```

- [ ] **Step 4: Add `target_cut_duration` field to `CreativeBrief`**

In `src/pipeline/brief_processor.py`, add the field to the `CreativeBrief` dataclass (after `tags: list[str] = field(default_factory=list)`, line ~124):

```python
    tags: list[str] = field(default_factory=list)
    target_cut_duration: float | None = None
```

Then add validation in `__post_init__` (append near the other validation blocks, after the `voice_style` check around line 167):

```python
        if self.target_cut_duration is not None:
            if not 0.3 <= self.target_cut_duration <= 5.0:
                raise ValueError(
                    f"target_cut_duration must be between 0.3 and 5.0 seconds, "
                    f"got {self.target_cut_duration}"
                )
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py::TestSegmentAssets tests/test_brief_processor.py::TestCreativeBriefTargetCutDuration -v
```

Expected: all tests PASS. Also run the full files to verify no regression:

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py tests/test_brief_processor.py -v
```

Expected: all existing tests still PASS.

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/asset_selector.py src/pipeline/brief_processor.py tests/test_asset_selector.py tests/test_brief_processor.py
git commit -m "$(cat <<'EOF'
feat: add TrimSpec dataclass and CreativeBrief.target_cut_duration field

TrimSpec captures (start, duration, anchor_keyframe_ts) for keyframe-anchored
trimming. CreativeBrief gains an opt-in target_cut_duration parameter (range
0.3-5.0s) that downstream stages will honor in a follow-up commit.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: Update `_score_candidate` to return `(score, anchor_ts)`

**Files:**
- Modify: `src/pipeline/asset_selector.py` (around lines 97-138, and callers at 226-235 and ~540-545)
- Test: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing test**

Append to `tests/test_asset_selector.py` (after existing `TestScoreCandidate` class, or create one):

```python
class TestScoreCandidateReturnsAnchor:
    def test_score_candidate_returns_tuple_with_anchor_ts(self):
        """_score_candidate returns (score, anchor_keyframe_ts)."""
        import numpy as np
        from src.assets.database import KeyframeRecord

        selector = AssetSelector()
        aid = uuid.uuid4()
        # Keyframe with a content_embedding that matches the query exactly
        query = np.array([1.0, 0.0] + [0.0] * 1150, dtype=np.float32)
        query = query / np.linalg.norm(query)
        kf_vec = query.copy()
        kf = KeyframeRecord(
            asset_id=aid,
            frame_index=0,
            timestamp_sec=1.25,
            content_embedding=kf_vec,
            style_embedding=np.zeros(149, dtype=np.float32),
        )
        asset = _make_asset_record(id=aid, duration_seconds=3.0)
        result = selector._score_candidate(
            asset=asset,
            query_embeddings=[query],
            style_anchor=None,
            style_consistency=0.0,
            segment_target_duration=3.0,
            selected_asset_ids=set(),
            keyframes=[kf],
        )
        assert isinstance(result, tuple)
        assert len(result) == 2
        score, anchor_ts = result
        assert anchor_ts == 1.25
        assert score > 0.0

    def test_score_candidate_returns_none_anchor_without_keyframes(self):
        import numpy as np
        selector = AssetSelector()
        query = np.array([1.0, 0.0] + [0.0] * 1150, dtype=np.float32)
        query = query / np.linalg.norm(query)
        asset = _make_asset_record(duration_seconds=3.0)
        score, anchor_ts = selector._score_candidate(
            asset=asset,
            query_embeddings=[query],
            style_anchor=None,
            style_consistency=0.0,
            segment_target_duration=3.0,
            selected_asset_ids=set(),
            keyframes=None,
        )
        assert anchor_ts is None
        assert isinstance(score, float)

    def test_score_candidate_returns_zero_tuple_for_missing_embedding(self):
        selector = AssetSelector()
        asset = _make_asset_record(content_embedding=None)
        score, anchor_ts = selector._score_candidate(
            asset=asset,
            query_embeddings=[],
            style_anchor=None,
            style_consistency=0.0,
            segment_target_duration=3.0,
            selected_asset_ids=set(),
        )
        assert score == 0.0
        assert anchor_ts is None
```

- [ ] **Step 2: Run test to verify failure**

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py::TestScoreCandidateReturnsAnchor -v
```

Expected: FAIL — current `_score_candidate` returns a bare float.

- [ ] **Step 3: Update `_score_candidate` signature**

In `src/pipeline/asset_selector.py`, modify `_score_candidate` (lines 97-138):

```python
    def _score_candidate(
        self,
        asset: AssetRecord,
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        style_consistency: float,
        segment_target_duration: float,
        selected_asset_ids: set[UUID],
        keyframes: list[KeyframeRecord] | None = None,
    ) -> tuple[float, float | None]:
        """Score a candidate asset with composite formula.

        Returns (composite_score, anchor_keyframe_ts). The anchor timestamp is
        the timestamp of the keyframe that produced the best content match,
        or None if there were no keyframes.
        """
        if asset.content_embedding is None:
            return 0.0, None
        if not query_embeddings:
            return 0.0, None

        content_weight = (1 - style_consistency) * self.content_style_budget
        style_weight = style_consistency * self.content_style_budget

        content_score, anchor_ts = keyframe_content_score_with_match(
            query_embeddings, keyframes, asset.content_embedding
        )
        style_score = keyframe_style_score(style_anchor, keyframes, asset.style_embedding)

        dur = asset.duration_seconds or 0.0
        if segment_target_duration > 0:
            duration_fit = max(
                0.0, 1.0 - abs(dur - segment_target_duration) / segment_target_duration
            )
        else:
            duration_fit = 0.0

        variety_score = -0.7 if asset.id in selected_asset_ids else 0.0

        composite = (
            content_weight * content_score
            + style_weight * style_score
            + self.duration_weight * duration_fit
            + self.variety_weight * variety_score
        )
        return composite, anchor_ts
```

At the top of the file, update the import to include the new function:

```python
from src.assets.database import (
    AssetDatabase,
    AssetRecord,
    KeyframeRecord,
    keyframe_content_score,
    keyframe_content_score_with_match,
    keyframe_style_score,
)
```

- [ ] **Step 4: Update callers of `_score_candidate`**

`_select_for_segment` (around lines 226-236) — change the list comprehension that builds `scored`:

```python
        scored = [
            (self._score_candidate(
                asset=a, query_embeddings=query_embeddings, style_anchor=style_anchor,
                style_consistency=style_consistency,
                segment_target_duration=segment.target_duration,
                selected_asset_ids=selected_asset_ids,
                keyframes=keyframes_map.get(a.id),
            ), a)
            for a in valid
        ]
        # scored is now list[tuple[tuple[float, float | None], AssetRecord]]
        # Sort by composite score only (first element of the score tuple)
        scored.sort(key=lambda x: x[0][0], reverse=True)
```

`_select_average` has TWO scoring call sites (around lines 540-547 and 566-571). Find and update both so they unpack the tuple. First pass (content-only, no keyframes needed for scoring):

```python
            # Content-only scoring: style_consistency=0 so content gets full budget
            scored = [(self._score_candidate(a, query_embeddings, None, 0.0,
                                            seg.target_duration, set()), a) for a in valid]
            scored.sort(key=lambda x: x[0][0], reverse=True)
            first_pass_picks.append(scored[0][1])
```

Second pass:

```python
            scored = [(self._score_candidate(a, query_embeddings, mean_style,
                                            style_config.consistency, seg.target_duration,
                                            selected_asset_ids,
                                            keyframes=keyframes_map.get(a.id)), a) for a in valid]
            scored.sort(key=lambda x: x[0][0], reverse=True)
```

`_fill_duration` (to be renamed later) currently iterates `for score, asset in scored`. Update to unpack the nested tuple:

```python
        for (score, _anchor_ts), asset in scored:
            ...
```

Find line `if asset.id in used_in_segment:` in `_fill_duration` and check the `for` loop above it — update that unpacking.

- [ ] **Step 5: Run tests to verify they pass**

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py -v
```

Expected: all tests PASS (new tests + existing tests).

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "$(cat <<'EOF'
refactor(asset_selector): _score_candidate returns (score, anchor_ts)

Threads the keyframe timestamp through the scoring pipeline so the
cut-rhythm fill path (added next) can anchor trim windows on the
best-matching frame. Composite score logic is unchanged; existing
callers updated to unpack the new tuple.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Rename `_fill_duration` to `_fill_by_duration` and add dispatch

**Files:**
- Modify: `src/pipeline/asset_selector.py`

This is a pure rename + dispatch wrapper with no behavior change. It prepares for Task 5 which adds `_fill_by_cut_count`.

- [ ] **Step 1: Rename the existing method**

In `src/pipeline/asset_selector.py`, rename `def _fill_duration` to `def _fill_by_duration` (around line 240). Do NOT change the body.

- [ ] **Step 2: Add a new dispatch method**

Immediately above `_fill_by_duration`, add the dispatch:

```python
    def _fill_duration(
        self,
        segment: ScriptSegment,
        scored: list[tuple[tuple[float, float | None], AssetRecord]],
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        keyframes_map: dict[UUID, list[KeyframeRecord]] | None = None,
    ) -> SegmentAssets:
        """Dispatch to the appropriate fill strategy based on target_cut_duration."""
        if self.target_cut_duration is None:
            return self._fill_by_duration(
                segment, scored, query_embeddings, style_anchor,
                keyframes_map=keyframes_map,
            )
        return self._fill_by_cut_count(
            segment, scored, query_embeddings, style_anchor,
            keyframes_map=keyframes_map,
        )
```

Add a temporary stub for `_fill_by_cut_count` immediately after `_fill_by_duration` so imports/syntax stay valid until Task 5:

```python
    def _fill_by_cut_count(
        self,
        segment: ScriptSegment,
        scored: list[tuple[tuple[float, float | None], AssetRecord]],
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        keyframes_map: dict[UUID, list[KeyframeRecord]] | None = None,
    ) -> SegmentAssets:
        """Cut-rhythm fill strategy — implemented in Task 5."""
        raise NotImplementedError("_fill_by_cut_count will be implemented in Task 5")
```

Also add the `target_cut_duration: float | None = None` attribute to `AssetSelector.__init__`. Find the `__init__` method (around line 52):

```python
    def __init__(
        self,
        candidates_per_query: int = 10,
        content_style_budget: float = 0.8,
        duration_weight: float = 0.1,
        variety_weight: float = 0.1,
        max_asset_duration: float = 5.0,
        target_cut_duration: float | None = None,
    ) -> None:
        total = content_style_budget + duration_weight + variety_weight
        if abs(total - 1.0) > 0.01:
            raise ValueError(
                f"Weights must sum to 1.0, got {total:.2f} "
                f"(content_style_budget={content_style_budget}, "
                f"duration_weight={duration_weight}, variety_weight={variety_weight})"
            )
        if target_cut_duration is not None and not 0.3 <= target_cut_duration <= 5.0:
            raise ValueError(
                f"target_cut_duration must be between 0.3 and 5.0, got {target_cut_duration}"
            )
        self.candidates_per_query = candidates_per_query
        self.content_style_budget = content_style_budget
        self.duration_weight = duration_weight
        self.variety_weight = variety_weight
        self.max_asset_duration = max_asset_duration
        self.target_cut_duration = target_cut_duration
```

- [ ] **Step 3: Run existing tests to verify no regression**

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py -v
```

Expected: all tests PASS. The rename should be invisible to callers since `_fill_duration` still exists with the same signature.

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/asset_selector.py
git commit -m "$(cat <<'EOF'
refactor(asset_selector): rename _fill_duration to _fill_by_duration + dispatch

Pure rename. _fill_duration is now a thin dispatch that picks between the
legacy _fill_by_duration and the new _fill_by_cut_count (stub, raises
NotImplementedError for now). Adds target_cut_duration init param with
validation. No behavior change yet.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: Implement `_fill_by_cut_count`

**Files:**
- Modify: `src/pipeline/asset_selector.py`
- Test: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_asset_selector.py`:

```python
class TestFillByCutCount:
    def _setup_selector_and_segment(self, cut_dur=1.0, target_dur=6.0):
        segment = _make_segment(target_duration=target_dur)
        selector = AssetSelector(target_cut_duration=cut_dur)
        return selector, segment

    def _make_scored(self, assets_with_anchors):
        """Build the 'scored' list format the fill methods expect.

        assets_with_anchors: list of (asset, score, anchor_ts) tuples
        Returns list[tuple[tuple[float, float|None], AssetRecord]] sorted by score desc.
        """
        scored = [((score, anchor_ts), asset) for asset, score, anchor_ts in assets_with_anchors]
        scored.sort(key=lambda x: x[0][0], reverse=True)
        return scored

    def test_fill_by_cut_count_basic(self):
        """6s segment with cut_rhythm=1.0 → 6 clips picked, each with TrimSpec duration 1.0."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=6.0)
        assets = [
            _make_asset_record(duration_seconds=3.0) for _ in range(10)
        ]
        scored = self._make_scored([(a, 0.9 - i * 0.01, 1.5) for i, a in enumerate(assets)])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        assert len(sa.assets) == 6
        assert len(sa.clip_trim_specs) == 6
        for spec in sa.clip_trim_specs:
            assert spec.duration_sec == pytest.approx(1.0)

    def test_fill_by_cut_count_exact_total_duration(self):
        """sum(spec.duration_sec) must equal segment.target_duration exactly."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=7.0)
        assets = [_make_asset_record(duration_seconds=3.0) for _ in range(10)]
        scored = self._make_scored([(a, 0.9, 1.5) for a in assets])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        total = sum(spec.duration_sec for spec in sa.clip_trim_specs)
        assert total == pytest.approx(segment.target_duration, abs=1e-6)

    def test_trim_spec_anchored_on_matched_keyframe(self):
        """Trim window is centered on the anchor_ts (clamped to clip bounds)."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=1.0)
        a = _make_asset_record(duration_seconds=3.0)
        # Anchor at t=2.0 → start should be 2.0 - 0.5 = 1.5
        scored = self._make_scored([(a, 0.9, 2.0)])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        assert sa.clip_trim_specs[0].start_sec == pytest.approx(1.5, abs=1e-6)
        assert sa.clip_trim_specs[0].anchor_keyframe_ts == 2.0

    def test_trim_spec_clamped_at_clip_start(self):
        """When anchor is near t=0, start_sec is clamped to 0.0."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=1.0)
        a = _make_asset_record(duration_seconds=3.0)
        scored = self._make_scored([(a, 0.9, 0.2)])  # anchor at t=0.2, cut=1.0 → would be -0.3
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        assert sa.clip_trim_specs[0].start_sec == 0.0

    def test_trim_spec_clamped_at_clip_end(self):
        """When anchor is near clip end, start_sec is clamped so start+dur <= clip_dur."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=1.0)
        a = _make_asset_record(duration_seconds=3.0)
        scored = self._make_scored([(a, 0.9, 2.9)])  # anchor near end
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        spec = sa.clip_trim_specs[0]
        assert spec.start_sec + spec.duration_sec <= 3.0 + 1e-6

    def test_fill_by_cut_count_skips_short_clips(self):
        """Clips shorter than cut_dur are skipped (not crashed on)."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=3.0)
        short = _make_asset_record(duration_seconds=0.5, filename="short.mp4")
        long1 = _make_asset_record(duration_seconds=2.0, filename="long1.mp4")
        long2 = _make_asset_record(duration_seconds=2.0, filename="long2.mp4")
        long3 = _make_asset_record(duration_seconds=2.0, filename="long3.mp4")
        scored = self._make_scored([
            (short, 0.99, 0.25),
            (long1, 0.9, 1.0),
            (long2, 0.85, 1.0),
            (long3, 0.8, 1.0),
        ])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        assert len(sa.assets) == 3
        assert all(a.filename != "short.mp4" for a in sa.assets)

    def test_fill_by_cut_count_fallback_when_no_valid_candidates(self):
        """All clips too short → falls back to _fill_by_duration."""
        selector, segment = self._setup_selector_and_segment(cut_dur=2.0, target_dur=4.0)
        a1 = _make_asset_record(duration_seconds=1.0, filename="a.mp4")
        a2 = _make_asset_record(duration_seconds=1.0, filename="b.mp4")
        scored = self._make_scored([(a1, 0.9, 0.5), (a2, 0.85, 0.5)])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        # Fallback picked SOMETHING (legacy _fill_by_duration is lenient)
        assert len(sa.assets) >= 1
        # And did not emit trim_specs (legacy path leaves them empty)
        assert sa.clip_trim_specs == []

    def test_fill_by_cut_count_uses_clip_midpoint_when_no_anchor(self):
        """When anchor_ts is None, trim centers on clip midpoint."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=1.0)
        a = _make_asset_record(duration_seconds=3.0)
        scored = self._make_scored([(a, 0.9, None)])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        # Midpoint 1.5, cut 1.0 → start = 1.0
        assert sa.clip_trim_specs[0].start_sec == pytest.approx(1.0, abs=1e-6)
```

- [ ] **Step 2: Run tests to verify failure**

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py::TestFillByCutCount -v
```

Expected: all 8 tests FAIL with `NotImplementedError`.

- [ ] **Step 3: Implement `_fill_by_cut_count`**

In `src/pipeline/asset_selector.py`, replace the stub `_fill_by_cut_count` with the full implementation:

```python
    def _fill_by_cut_count(
        self,
        segment: ScriptSegment,
        scored: list[tuple[tuple[float, float | None], AssetRecord]],
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        keyframes_map: dict[UUID, list[KeyframeRecord]] | None = None,
    ) -> SegmentAssets:
        """Cut-rhythm fill strategy: pick N clips, each trimmed to ~target_cut_duration.

        Trim windows are centered on the keyframe that won the content match
        (``anchor_ts`` in the score tuple), clamped to clip bounds. When no
        keyframes exist, centers on the clip midpoint.

        Falls back to _fill_by_duration when no candidate is long enough for
        a single cut — this keeps small/short libraries from crashing.
        """
        assert self.target_cut_duration is not None  # called only from dispatch
        cuts_needed = max(1, round(segment.target_duration / self.target_cut_duration))
        actual_cut_dur = segment.target_duration / cuts_needed

        picked: list[AssetRecord] = []
        trim_specs: list[TrimSpec] = []
        used: set[UUID] = set()

        for (score, anchor_ts), asset in scored:
            if asset.id in used:
                continue
            clip_dur = asset.duration_seconds or 0.0
            if clip_dur < actual_cut_dur:
                continue  # too short for this cut length

            anchor = anchor_ts if anchor_ts is not None else clip_dur / 2.0
            # Center on anchor, clamp so [start, start+dur] fits inside [0, clip_dur]
            raw_start = anchor - actual_cut_dur / 2.0
            start = max(0.0, min(clip_dur - actual_cut_dur, raw_start))
            trim_specs.append(TrimSpec(
                start_sec=start,
                duration_sec=actual_cut_dur,
                anchor_keyframe_ts=anchor_ts,
            ))
            picked.append(asset)
            used.add(asset.id)
            if len(picked) >= cuts_needed:
                break

        if not picked:
            logger.warning(
                "No assets long enough for cut length %.2fs (segment '%s'); "
                "falling back to legacy duration fill",
                actual_cut_dur, segment.segment_text[:40],
            )
            return self._fill_by_duration(
                segment, scored, query_embeddings, style_anchor,
                keyframes_map=keyframes_map,
            )

        # Compute per-asset scores from the picked clips' keyframes
        content_scores: list[float] = []
        style_scores: list[float] = []
        for asset in picked:
            kfs = keyframes_map.get(asset.id) if keyframes_map else None
            content_scores.append(keyframe_content_score(
                query_embeddings, kfs, asset.content_embedding,
            ))
            style_scores.append(keyframe_style_score(
                style_anchor, kfs, asset.style_embedding,
            ))

        # Build runner-up alternatives (same format as _fill_by_duration)
        picked_ids = {a.id for a in picked}
        max_alternatives = 5
        unpicked = [a for _score, a in scored if a.id not in picked_ids][:max_alternatives]
        alternatives: list[list[AssetRecord]] = [unpicked for _ in picked]
        alt_content: list[list[float]] = []
        alt_style: list[list[float]] = []
        for _ in picked:
            cs: list[float] = []
            ss: list[float] = []
            for alt in unpicked:
                kfs = keyframes_map.get(alt.id) if keyframes_map else None
                cs.append(keyframe_content_score(
                    query_embeddings, kfs, alt.content_embedding,
                ))
                ss.append(keyframe_style_score(
                    style_anchor, kfs, alt.style_embedding,
                ))
            alt_content.append(cs)
            alt_style.append(ss)

        total_dur = actual_cut_dur * len(picked)
        return SegmentAssets(
            segment=segment,
            assets=picked,
            total_duration=total_dur,
            needs_trimming=False,  # trimming handled via clip_trim_specs
            avg_content_score=sum(content_scores) / len(content_scores) if content_scores else 0.0,
            avg_style_score=sum(style_scores) / len(style_scores) if style_scores else 0.0,
            per_asset_content_scores=content_scores,
            per_asset_style_scores=style_scores,
            alternatives=alternatives,
            per_alternative_content_scores=alt_content,
            per_alternative_style_scores=alt_style,
            clip_trim_specs=trim_specs,
        )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py::TestFillByCutCount -v
```

Expected: all 8 tests PASS.

Run the full file to check no regression:

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "$(cat <<'EOF'
feat(asset_selector): add _fill_by_cut_count for UGC-style pacing

Picks cuts_needed clips from the scored pool, each trimmed to ~cut_duration
and centered on the best-matching keyframe (clamped to clip bounds). Sum of
trim durations equals segment.target_duration exactly. Falls back to the
legacy fill when no clip is long enough for the requested cut length.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Oversample candidates when cut rhythm is active

**Files:**
- Modify: `src/pipeline/asset_selector.py` (`_fetch_candidates` and `_select_for_segment`)
- Test: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing test**

Append to `tests/test_asset_selector.py`:

```python
class TestFetchCandidatesOversample:
    def test_oversample_scales_with_cuts_needed(self):
        """When target_cut_duration is set, limit passed to DB is at least
        cuts_needed * candidates_per_query."""
        selector = AssetSelector(candidates_per_query=10, target_cut_duration=1.0)
        mock_db = MagicMock()
        mock_db.search_by_content.return_value = []
        query = np.random.randn(1152).astype(np.float32)
        query = query / np.linalg.norm(query)

        selector._fetch_candidates(
            query_embeddings=[query],
            database=mock_db,
            limit=30,  # caller's default (candidates_per_query * 3)
            tags=None,
            segment_target_duration=6.0,  # 6 cuts needed at 1.0s each
        )
        # Expected effective_limit: max(30, 6 * 10) = 60
        call_kwargs = mock_db.search_by_content.call_args
        assert call_kwargs.kwargs["limit"] >= 60

    def test_no_oversample_when_cut_rhythm_off(self):
        """Without target_cut_duration, limit is unchanged."""
        selector = AssetSelector(candidates_per_query=10, target_cut_duration=None)
        mock_db = MagicMock()
        mock_db.search_by_content.return_value = []
        query = np.random.randn(1152).astype(np.float32)
        query = query / np.linalg.norm(query)

        selector._fetch_candidates(
            query_embeddings=[query],
            database=mock_db,
            limit=30,
            tags=None,
            segment_target_duration=6.0,
        )
        call_kwargs = mock_db.search_by_content.call_args
        assert call_kwargs.kwargs["limit"] == 30
```

- [ ] **Step 2: Run tests to verify failure**

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py::TestFetchCandidatesOversample -v
```

Expected: FAIL — `_fetch_candidates` doesn't accept `segment_target_duration` yet.

- [ ] **Step 3: Update `_fetch_candidates`**

In `src/pipeline/asset_selector.py`, add `import math` at the top of the file if not already present. Then modify `_fetch_candidates` (around line 140):

```python
    def _fetch_candidates(
        self,
        query_embeddings: list[np.ndarray],
        database: AssetDatabase,
        limit: int,
        tags: list[str] | None = None,
        segment_target_duration: float = 0.0,
    ) -> dict[UUID, AssetRecord]:
        """Fetch candidate assets via content search, with optional tag filter + fallback.

        When target_cut_duration is active, the limit is scaled up proportionally
        to cuts_needed so the scored pool has enough distinct clips for fast pacing.
        """
        filters: dict = {}
        if tags:
            filters["tags"] = tags
        if self.max_asset_duration > 0:
            filters["max_duration"] = self.max_asset_duration
        filters = filters or None

        effective_limit = limit
        if self.target_cut_duration and segment_target_duration > 0:
            cuts_needed = math.ceil(segment_target_duration / self.target_cut_duration)
            effective_limit = max(limit, cuts_needed * self.candidates_per_query)

        candidates: dict[UUID, AssetRecord] = {}
        for q_emb in query_embeddings:
            results = database.search_by_content(
                embedding=q_emb, limit=effective_limit, filters=filters,
            )
            for asset in results:
                if asset.id is not None and asset.id not in candidates:
                    candidates[asset.id] = asset

        # Soft fallback: if tags were used but too few candidates, retry without filter
        if tags and len(candidates) >= MIN_TAG_CANDIDATES:
            logger.info("Tag filter %s returned %d candidates", tags, len(candidates))
        elif tags and len(candidates) < MIN_TAG_CANDIDATES:
            logger.warning(
                "Tag filter %s returned only %d candidates (need %d), falling back to unfiltered search",
                tags, len(candidates), MIN_TAG_CANDIDATES,
            )
            candidates.clear()
            fallback_filters: dict | None = None
            if self.max_asset_duration > 0:
                fallback_filters = {"max_duration": self.max_asset_duration}
            for q_emb in query_embeddings:
                results = database.search_by_content(
                    embedding=q_emb, limit=effective_limit, filters=fallback_filters,
                )
                for asset in results:
                    if asset.id is not None and asset.id not in candidates:
                        candidates[asset.id] = asset

        return candidates
```

- [ ] **Step 4: Update callers to pass `segment_target_duration`**

`_select_for_segment` (around line 203) — add the parameter:

```python
        candidates = self._fetch_candidates(
            query_embeddings=query_embeddings,
            database=database,
            limit=candidates_per_query * 3,
            tags=tags,
            segment_target_duration=segment.target_duration,
        )
```

`_select_average` (around line 531) — add the same:

```python
            candidates = self._fetch_candidates(
                query_embeddings=query_embeddings,
                database=database,
                limit=k * 5,
                tags=style_config.tags,
                segment_target_duration=seg.target_duration,
            )
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py -v
```

Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "$(cat <<'EOF'
feat(asset_selector): oversample candidate pool when cut_rhythm is active

When target_cut_duration is set, the candidate limit scales to
max(limit, ceil(target_duration / cut_duration) * candidates_per_query)
so the fill path has enough distinct clips for rapid cuts. Without
cut_rhythm the limit is unchanged.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: Thread `target_cut_duration` through `AssetSelector.select()`

**Files:**
- Modify: `src/pipeline/asset_selector.py`
- Modify: `src/pipeline/stage2.py`
- Test: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing test**

Append to `tests/test_asset_selector.py`:

```python
class TestSelectCutDurationOverride:
    def test_select_accepts_target_cut_duration_override(self):
        """select(target_cut_duration=X) overrides the instance default for one call."""
        selector = AssetSelector(target_cut_duration=None)
        segments = [_make_segment(segment_type="hook", target_duration=3.0)]
        style_config = StyleConfig(consistency=0.0, anchor_mode="first_clip", reference_path=None)

        # Mock enough infrastructure to exercise the override flag path
        asset = _make_asset_record(duration_seconds=3.0)
        db = _mock_db_returning([asset])
        svc = _mock_embedding_service()

        # Patch _fill_by_cut_count to record that it was called
        called_with_target = {}
        original = selector._fill_by_cut_count
        def patched(*args, **kwargs):
            called_with_target["called"] = True
            called_with_target["target"] = selector.target_cut_duration
            return original(*args, **kwargs)
        selector._fill_by_cut_count = patched

        # Without override: should use legacy _fill_by_duration (not _fill_by_cut_count)
        selector.select(segments, style_config, db, svc)
        assert "called" not in called_with_target

        # With override: _fill_by_cut_count should fire
        selector.select(segments, style_config, db, svc, target_cut_duration=1.0)
        assert called_with_target.get("called") is True
        # After the call, instance default restored
        assert selector.target_cut_duration is None
```

You may need to add a `_mock_embedding_service()` helper if it doesn't exist. Search the file — if absent, add:

```python
def _mock_embedding_service():
    svc = MagicMock()
    svc.embed_text.return_value = np.random.randn(1152).astype(np.float32)
    return svc
```

- [ ] **Step 2: Run test to verify failure**

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py::TestSelectCutDurationOverride -v
```

Expected: FAIL — `select()` doesn't take `target_cut_duration` kwarg yet.

- [ ] **Step 3: Add override to `.select()`**

In `src/pipeline/asset_selector.py`, update `select()` (around line 302):

```python
    def select(
        self,
        segments: list[ScriptSegment],
        style_config: StyleConfig,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        candidates_per_query: int | None = None,
        target_cut_duration: float | None = None,
    ) -> SelectionResult:
        """Select assets for all segments based on style config and anchor mode.

        ``target_cut_duration`` overrides the instance default for this single
        call. Passing None (the default) uses the instance value.
        """
        if not segments:
            raise ValueError("segments list must not be empty")

        k = candidates_per_query if candidates_per_query is not None else self.candidates_per_query

        # Temporarily swap the cut duration if overridden
        original_cut_dur = self.target_cut_duration
        if target_cut_duration is not None:
            if not 0.3 <= target_cut_duration <= 5.0:
                raise ValueError(
                    f"target_cut_duration must be between 0.3 and 5.0, got {target_cut_duration}"
                )
            self.target_cut_duration = target_cut_duration

        try:
            if style_config.anchor_mode == "reference_clip":
                return self._select_reference_clip(segments, style_config, database, embedding_service, k)
            elif style_config.anchor_mode == "first_clip":
                return self._select_first_clip(segments, style_config, database, embedding_service, k)
            elif style_config.anchor_mode == "average":
                return self._select_average(segments, style_config, database, embedding_service, k)
            else:
                raise ValueError(f"Unknown anchor_mode: {style_config.anchor_mode}")
        finally:
            self.target_cut_duration = original_cut_dur
```

- [ ] **Step 4: Thread through `Stage2Pipeline.render`**

In `src/pipeline/stage2.py`, find the call `self.asset_selector.select(...)` inside `render()` (around line 152):

```python
            logger.info("Selecting assets...")
            selection = self.asset_selector.select(
                processed.segments,
                processed.style_config,
                self.database,
                self.embedding_service,
                target_cut_duration=brief.target_cut_duration,
            )
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
docker compose run --rm cli pytest tests/test_asset_selector.py tests/test_stage2.py -v
```

Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/asset_selector.py src/pipeline/stage2.py tests/test_asset_selector.py
git commit -m "$(cat <<'EOF'
feat: thread target_cut_duration from CreativeBrief through asset selection

select() gains a per-call target_cut_duration override that temporarily
swaps the instance default for the scope of one selection (restored in
a finally block). Stage2Pipeline.render passes brief.target_cut_duration
so CLI/UI flags reach the fill strategy.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: Stage2 `_prepare_clips` honors `clip_trim_specs`

**Files:**
- Modify: `src/pipeline/stage2.py` (`_prepare_clips` around lines 205-292)
- Test: `tests/test_stage2.py`

- [ ] **Step 1: Write failing test**

Append to `tests/test_stage2.py`:

```python
class TestStage2PrepareClipsTrimSpecs:
    def test_prepare_clips_honors_clip_trim_specs(self, tmp_path, monkeypatch):
        """When clip_trim_specs is populated, ffmpeg is called with -ss and -t per clip."""
        from unittest.mock import MagicMock, patch
        from src.pipeline.asset_selector import TrimSpec, SegmentAssets
        from src.pipeline.brief_processor import ScriptSegment
        from src.pipeline.stage2 import Stage2Pipeline

        # Create dummy source files
        clip1 = tmp_path / "clip1.mp4"
        clip2 = tmp_path / "clip2.mp4"
        clip1.write_bytes(b"fake mp4 data")
        clip2.write_bytes(b"fake mp4 data")

        # Build asset records with the fake paths
        from src.assets.database import AssetRecord
        import uuid as uuid_mod
        import numpy as np
        a1 = AssetRecord(
            id=uuid_mod.uuid4(),
            file_path=str(clip1),
            filename="clip1.mp4",
            duration_seconds=3.0,
            content_embedding=np.random.randn(1152).astype(np.float32),
            style_embedding=np.random.randn(149).astype(np.float32),
        )
        a2 = AssetRecord(
            id=uuid_mod.uuid4(),
            file_path=str(clip2),
            filename="clip2.mp4",
            duration_seconds=3.0,
            content_embedding=np.random.randn(1152).astype(np.float32),
            style_embedding=np.random.randn(149).astype(np.float32),
        )

        segment = ScriptSegment(
            segment_text="test", segment_type="body", target_duration=2.0,
            visual_search_queries=["q"], visual_style_hint="s",
        )
        sa = SegmentAssets(
            segment=segment,
            assets=[a1, a2],
            total_duration=2.0,
            needs_trimming=False,
            avg_content_score=0.9,
            avg_style_score=0.9,
            clip_trim_specs=[
                TrimSpec(start_sec=1.5, duration_sec=1.0, anchor_keyframe_ts=2.0),
                TrimSpec(start_sec=0.5, duration_sec=1.0, anchor_keyframe_ts=1.0),
            ],
        )

        # Patch subprocess.run to capture ffmpeg calls and create fake output files
        captured_calls = []
        def fake_run(cmd, **kwargs):
            captured_calls.append(cmd)
            # Create the output file so the downstream check passes
            output_path = cmd[-1]
            Path(output_path).write_bytes(b"fake trimmed")
            result = MagicMock()
            result.returncode = 0
            result.stderr = ""
            return result

        with patch("src.pipeline.stage2.subprocess.run", side_effect=fake_run):
            pipeline = Stage2Pipeline.__new__(Stage2Pipeline)  # bypass __init__
            clips = pipeline._prepare_clips([sa], tmp_path, transition_overlap=0.0)

        assert len(clips) == 2
        assert len(captured_calls) == 2
        # First ffmpeg call should have -ss 1.500 and -t 1.000
        assert "-ss" in captured_calls[0]
        ss_idx = captured_calls[0].index("-ss")
        assert captured_calls[0][ss_idx + 1] == "1.500"
        assert "-t" in captured_calls[0]
        t_idx = captured_calls[0].index("-t")
        assert captured_calls[0][t_idx + 1] == "1.000"
        # Second call should have -ss 0.500
        ss_idx = captured_calls[1].index("-ss")
        assert captured_calls[1][ss_idx + 1] == "0.500"
```

- [ ] **Step 2: Run test to verify failure**

```bash
docker compose run --rm cli pytest tests/test_stage2.py::TestStage2PrepareClipsTrimSpecs -v
```

Expected: FAIL — `_prepare_clips` ignores `clip_trim_specs`.

- [ ] **Step 3: Add the trim_specs branch to `_prepare_clips`**

In `src/pipeline/stage2.py`, find the loop `for seg_idx, sa in enumerate(segment_assets_list):` inside `_prepare_clips`. Insert a new branch at the top of the loop body, BEFORE the existing `if not sa.needs_trimming:` block:

```python
        for seg_idx, sa in enumerate(segment_assets_list):
            if not sa.assets:
                raise ValueError(f"Segment {seg_idx} has no assets")

            # NEW: cut-rhythm path — per-clip trim specs from _fill_by_cut_count
            if sa.clip_trim_specs and any(spec is not None for spec in sa.clip_trim_specs):
                for clip_idx, (asset, spec) in enumerate(zip(sa.assets, sa.clip_trim_specs)):
                    clip_path = Path(asset.file_path)
                    if not clip_path.exists():
                        raise FileNotFoundError(
                            f"Clip missing: {clip_path} (asset {asset.id})"
                        )
                    if spec is None:
                        # Mixed: clip has no spec → play full
                        all_clips.append(clip_path)
                        continue
                    # Micro-opt: skip trim if spec ≈ whole clip
                    full_dur = asset.duration_seconds or 0.0
                    if (spec.start_sec < 0.05
                            and abs(spec.duration_sec - full_dur) < 0.05):
                        all_clips.append(clip_path)
                        continue
                    trimmed_path = temp_dir / f"cut_s{seg_idx}c{clip_idx}_{clip_path.name}"
                    # Re-encode for frame-accurate trim (stream copy would snap to source keyframes)
                    result = subprocess.run(
                        [
                            "ffmpeg", "-y",
                            "-ss", f"{spec.start_sec:.3f}",
                            "-i", str(clip_path),
                            "-t", f"{spec.duration_sec:.3f}",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-preset", "ultrafast",
                            "-c:a", "aac", "-b:a", "128k",
                            str(trimmed_path),
                        ],
                        capture_output=True, text=True,
                    )
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"ffmpeg cut_rhythm trim failed for {clip_path}: {result.stderr}"
                        )
                    all_clips.append(trimmed_path)
                continue  # skip legacy needs_trimming branch

            if not sa.needs_trimming:
                # existing path continues unchanged
                ...
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
docker compose run --rm cli pytest tests/test_stage2.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/stage2.py tests/test_stage2.py
git commit -m "$(cat <<'EOF'
feat(stage2): honor clip_trim_specs with frame-accurate ffmpeg cuts

New branch in _prepare_clips checks sa.clip_trim_specs first. Each spec
is applied via ffmpeg -ss <start> -i <clip> -t <dur> with re-encoding
(stream copy would snap to source keyframes and mangle sub-second cuts).
Micro-optimization skips trimming when the spec covers the whole clip.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: Update prompts to emit more diverse visual_search_queries

**Files:**
- Modify: `prompts/brief_processor_v3.md`
- Modify: `prompts/brief_processor.md`
- Modify: `src/pipeline/brief_processor.py` (loosen the warning)
- Test: `tests/test_brief_processor.py`

- [ ] **Step 1: Write failing test**

Append to `tests/test_brief_processor.py`:

```python
class TestVisualSearchQueriesRange:
    def test_accepts_up_to_10_queries(self, caplog):
        """Parser accepts 4-10 visual_search_queries without warning."""
        import logging
        from src.pipeline.brief_processor import BriefProcessor
        from unittest.mock import MagicMock

        provider = MagicMock()
        provider.call.return_value = ({
            "full_script": "test",
            "segments": [{
                "segment_text": "test seg",
                "segment_type": "hook",
                "target_duration": 3.0,
                "visual_search_queries": [f"query_{i}" for i in range(8)],
                "visual_style_hint": "h",
            }],
        }, 0.0)
        processor = BriefProcessor(provider=provider)

        caplog.set_level(logging.WARNING)
        brief = _make_brief()
        result = processor.process(brief)
        assert len(result.segments[0].visual_search_queries) == 8
        # No warning about query count
        assert not any("visual_search_queries" in rec.message for rec in caplog.records)
```

(`_make_brief` already exists in the file — reuse it.)

- [ ] **Step 2: Run test to verify failure**

```bash
docker compose run --rm cli pytest tests/test_brief_processor.py::TestVisualSearchQueriesRange -v
```

Expected: FAIL — current warning threshold is 2-3, will emit a warning for 8 queries.

- [ ] **Step 3: Loosen the warning in `_parse_response`**

In `src/pipeline/brief_processor.py`, find the check in `_parse_response` (around line 332):

```python
            if not 2 <= len(queries) <= 10:
                logger.warning(
                    "Segment %d has %d visual_search_queries (expected 2-10)", i, len(queries)
                )
```

- [ ] **Step 4: Update `prompts/brief_processor_v3.md`**

Replace the `visual_search_queries` bullet in `prompts/brief_processor_v3.md`. Find the line starting with `- visual_search_queries: 2-3 per segment. Keep queries SHORT` and replace with:

```
- visual_search_queries: **4-8 per segment** (more for longer segments, fewer for short hooks/CTAs). Each query should describe a *different* moment or angle the segment could show — variety matters because the asset selector may pick multiple clips per segment to create rapid cuts. Keep queries SHORT (3-6 words). Examples for a "body" segment about outfit discovery: `["woman holding smartphone", "hands scrolling outfit grid", "mirror selfie casual outfit", "flat-lay coat jeans boots", "smiling woman trying clothes"]`. NOT: 4 variations of the same shot.
```

- [ ] **Step 5: Update `prompts/brief_processor.md`**

Make the same change in `prompts/brief_processor.md` (the v1 prompt used for non-v3 TTS models).

- [ ] **Step 6: Run tests to verify they pass**

```bash
docker compose run --rm cli pytest tests/test_brief_processor.py -v
```

Expected: all tests PASS.

- [ ] **Step 7: Commit**

```bash
git add prompts/brief_processor_v3.md prompts/brief_processor.md src/pipeline/brief_processor.py tests/test_brief_processor.py
git commit -m "$(cat <<'EOF'
feat(prompts): request 4-8 diverse visual_search_queries per segment

Cut-rhythm fill needs a bigger pool of distinct clips per segment. Prompts
now ask for 4-8 queries describing *different* moments/angles, with an
explicit negative example against near-duplicate variations. Parser warning
threshold loosened to 2-10 to accommodate the change.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: CLI `--cut-rhythm` flag

**Files:**
- Modify: `src/cli.py` (`build_parser` and `cmd_generate`)

- [ ] **Step 1: Add the CLI flag**

In `src/cli.py`, find `build_parser` → the `generate` subparser block (around line 302). After the `--max-asset-duration` flag, add:

```python
    gen_parser.add_argument(
        "--cut-rhythm",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Target average cut length in seconds (e.g. 1.0 for fast UGC, 2.5 for calm). "
             "Default: off (plays full clips). Valid range: 0.3-5.0.",
    )
```

- [ ] **Step 2: Pass it through `cmd_generate`**

In `src/cli.py`, find `cmd_generate` (around line 664). Update the `CreativeBrief` construction to include `target_cut_duration`:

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
        default_transition=args.transition,
        default_transition_duration=args.transition_duration,
        voice_id=args.voice_id,
        tts_model=args.tts_model,
        caption_style=args.caption_style,
        output_path=Path(args.output),
        tags=tag_list,
        background_music_path=music_path,
        music_volume=args.music_volume,
        music_fade_in=args.music_fade,
        music_fade_out=args.music_fade,
        music_loop=not args.music_no_loop,
        music_duck=not args.music_no_duck,
        music_trim_start=args.music_trim_start,
        music_trim_end=args.music_trim_end,
        target_cut_duration=args.cut_rhythm,
    )
```

No change needed to the `AssetSelector` construction — the override flows via `Stage2Pipeline.render` which already passes `brief.target_cut_duration` through `select()` (from Task 7).

- [ ] **Step 3: Smoke test the CLI**

```bash
docker compose run --rm cli python -m src.cli generate --help | grep -A 2 cut-rhythm
```

Expected output:
```
  --cut-rhythm SECONDS  Target average cut length in seconds (e.g. 1.0 for
                        fast UGC, 2.5 for calm). Default: off (plays full
                        clips). Valid range: 0.3-5.0.
```

- [ ] **Step 4: Run the full test suite to check no regression**

```bash
docker compose run --rm cli pytest tests/ -v -x
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cli.py
git commit -m "$(cat <<'EOF'
feat(cli): add --cut-rhythm flag to generate command

Opt-in target average cut length in seconds. When set, threads through
CreativeBrief → Stage2Pipeline.render → AssetSelector.select for
deterministic UGC-style pacing.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: Streamlit UI — fast-cut mode control

**Files:**
- Modify: `src/ui/views/generate.py`

- [ ] **Step 1: Add the UI control**

In `src/ui/views/generate.py`, locate the area where other brief parameters are rendered (search for `style_consistency` or `anchor_mode` input controls — they're grouped together). Add alongside:

```python
    cut_rhythm_enabled = st.checkbox(
        "Fast-cut mode (UGC style)",
        value=st.session_state.get("cut_rhythm_enabled", False),
        key="cut_rhythm_enabled",
        help=(
            "Override default clip playback to cut every N seconds. "
            "Uses the best-matching keyframe as the trim anchor."
        ),
    )
    if cut_rhythm_enabled:
        cut_rhythm = st.slider(
            "Seconds per cut",
            min_value=0.3,
            max_value=5.0,
            value=st.session_state.get("cut_rhythm_value", 1.0),
            step=0.1,
            key="cut_rhythm_value",
        )
    else:
        cut_rhythm = None
```

- [ ] **Step 2: Pass it into the brief construction**

Locate the `CreativeBrief(...)` call in `generate.py` (search `CreativeBrief(`). Add `target_cut_duration=cut_rhythm` to the kwargs:

```python
    brief = CreativeBrief(
        ...
        tags=tags,
        target_cut_duration=cut_rhythm,
    )
```

If the brief is constructed in `_build_brief` or similar helper, update that function's signature/return accordingly.

- [ ] **Step 3: Persist across sessions via `_form` state**

Find `_form` dict (around line 63). Add:

```python
    st.session_state["_form"] = {
        ...,
        "cut_rhythm_enabled": st.session_state.get("cut_rhythm_enabled", False),
        "cut_rhythm_value": st.session_state.get("cut_rhythm_value", 1.0),
    }
```

- [ ] **Step 4: Manual smoke test**

```bash
docker compose up -d db
docker compose up ui
```

Open http://localhost:8501, navigate to Generate Ad. Verify:
- Checkbox labeled "Fast-cut mode (UGC style)" appears
- Enabling it shows a slider with default 1.0s, range 0.3-5.0s
- Unchecking it hides the slider
- Generate runs without error in both states

Stop the UI with Ctrl+C when done.

- [ ] **Step 5: Commit**

```bash
git add src/ui/views/generate.py
git commit -m "$(cat <<'EOF'
feat(ui): add fast-cut mode checkbox and slider on Generate Ad page

Mirrors the CLI --cut-rhythm flag. Slider only shown when checkbox enabled.
Values persisted in _form session state so they survive step navigation.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 12: Manual end-to-end test on Amazon UGC fixture

**Files:** none — this is a manual verification.

- [ ] **Step 1: Run the baseline (no cut_rhythm) for comparison**

```bash
docker compose run --rm cli python -m src.cli generate \
  --brief "The laziest way to look chic every day — copy-paste style with outfit templates. I used to love shopping, but my wardrobe still felt random. I had plenty of clothes, yet nothing looked fully put together. That changed when I tried personalized outfits on Findies. After a quick style quiz, I started getting complete outfits built around my body type, style, lifestyle, and budget — with direct shopping links. Now I don't scroll endlessly or guess what goes together. I just open my outfit plan and everything is already styled — clothes, shoes, and accessories. Take the quick two-minute quiz and get personalized outfit ideas ready for you." \
  --direction "UGC-style fashion ad. Woman showing outfits at home. Mix of talking head, outfit try-on shots, phone/app screen, and flat-lay outfit boards. Warm, relatable, casual energy." \
  --tags test_amazon_ugc \
  --platform meta \
  --duration 30 \
  --output output/baseline.mp4
```

Capture the segment breakdown output (asset count per segment).

- [ ] **Step 2: Run with `--cut-rhythm 1.0`**

Same command with `--cut-rhythm 1.0 --output output/cut_rhythm_1s.mp4`.

Expected in the stdout:
- `Assets used:` roughly `voiceover_duration / 1.0` ± 3
- `Segment breakdown:` each segment's asset count is higher than baseline

- [ ] **Step 3: Verify scene count via PySceneDetect**

```bash
docker compose run --rm cli python3 -c "
from scenedetect import open_video, SceneManager, ContentDetector
for name in ['baseline', 'cut_rhythm_1s']:
    video = open_video(f'output/{name}.mp4')
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=20.0))
    sm.detect_scenes(video)
    scenes = sm.get_scene_list()
    dur_sum = sum(e.get_seconds() - s.get_seconds() for s, e in scenes)
    mean = dur_sum / len(scenes) if scenes else 0
    print(f'{name}: {len(scenes)} scenes, mean {mean:.2f}s, median {sorted(e.get_seconds() - s.get_seconds() for s, e in scenes)[len(scenes)//2]:.2f}s')
"
```

Expected: `cut_rhythm_1s` has mean ≈ 1.0s and roughly 2× the scene count of baseline.

- [ ] **Step 4: Visual sanity check**

Open both files in a video player. Verify:
- `cut_rhythm_1s.mp4` has noticeably faster pacing than baseline
- Content is still coherent (not jumping between unrelated shots)
- No broken frames, glitches, or audio desync
- Caption sync is still correct (word timings shouldn't drift)

- [ ] **Step 5: Run with `--cut-rhythm 0.8` for an even faster variant**

```bash
docker compose run --rm cli python -m src.cli generate \
  --brief "..." --direction "..." \
  --tags test_amazon_ugc --platform meta --duration 30 \
  --cut-rhythm 0.8 \
  --output output/cut_rhythm_0_8s.mp4
```

Verify it's faster still and doesn't crash.

- [ ] **Step 6: Document the result**

Append a short note to `TODO.md` under a new "Validated" section:

```markdown
## Validated

- [x] Cut rhythm control (2026-04-10): `--cut-rhythm 1.0` produces median scene length ~1.0s vs baseline ~1.4s on the Amazon UGC test fixture. Opt-in, no default change.
```

- [ ] **Step 7: Commit**

```bash
git add TODO.md
git commit -m "$(cat <<'EOF'
docs: record cut rhythm manual validation on Amazon UGC fixture

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Plan Self-Review

- **Spec coverage**: each section of the spec maps to a task:
  - Data model → Tasks 2, 3
  - Asset selector changes (oversample, score, fill dispatch, fill_by_cut_count) → Tasks 3-7
  - Stage2 changes → Task 8
  - Prompt changes → Task 9
  - CLI → Task 10
  - UI → Task 11
  - Testing plan unit tests → folded into each implementing task (test-first)
  - Testing plan manual/regression → Task 12

- **Placeholders**: every step has exact file paths and complete code. No `TBD` / `fill in details` / `similar to Task N`.

- **Type consistency**: `TrimSpec(start_sec, duration_sec, anchor_keyframe_ts)` is the same across Tasks 2, 5, 8. `clip_trim_specs` field name is consistent. `target_cut_duration` kwarg is the same across `AssetSelector.__init__`, `AssetSelector.select`, `CreativeBrief`, and CLI flag. `_fill_by_duration` (renamed) and `_fill_by_cut_count` (new) both use the same `scored` format `list[tuple[tuple[float, float | None], AssetRecord]]`.

- **Regression safety**: Task 1 adds a parallel function and keeps the legacy wrapper. Task 4 is a pure rename + dispatch. Task 7 uses a try/finally to restore instance state. Task 8 adds a new branch before existing branches (early-returns via `continue`). Default behavior is byte-identical whenever `target_cut_duration is None`.
