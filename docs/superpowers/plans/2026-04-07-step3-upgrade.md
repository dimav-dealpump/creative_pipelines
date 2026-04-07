# Step 3 Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade Step 3 (Review Assets) with inline video previews, per-clip replacement (alternatives + search), live score recalculation, and per-clip transition selectors.

**Architecture:** Extend `SegmentAssets` with runner-up alternatives captured during `_fill_duration()`. Add `replace_clip_in_selection()` to `PipelineRunner` for score-safe swaps. Extract Step 3 UI into its own module (`step3_helpers.py`) since `generate.py` is already 1319 lines. Add `clip_transition_overrides` to `CreativeBrief` and `build_transitions_list()`.

**Tech Stack:** Streamlit, numpy (dot products for score recalculation), pytest

---

## File Structure

| File | Responsibility |
|------|---------------|
| `src/pipeline/asset_selector.py` | Add alternatives to `SegmentAssets`, capture runner-ups in `_fill_duration()` |
| `src/pipeline/brief_processor.py` | Add `clip_transition_overrides` to `CreativeBrief` |
| `src/pipeline/transition_utils.py` | Apply clip-level overrides in `build_transitions_list()` |
| `src/ui/pipeline_runner.py` | Add `replace_clip_in_selection()`, store selection context |
| `src/ui/views/step3_helpers.py` | **New** — extracted Step 3 UI: clip cards, replace panel, per-clip transitions |
| `src/ui/views/generate.py` | `_render_step3()` delegates to `step3_helpers.py` |
| `tests/test_asset_selector.py` | Test alternatives captured |
| `tests/test_pipeline_runner.py` | Test `build_transitions_list` with clip overrides |

---

### Task 1: Add Alternatives to SegmentAssets

**Files:**
- Modify: `src/pipeline/asset_selector.py:27-37` (SegmentAssets dataclass)
- Modify: `src/pipeline/asset_selector.py:233-271` (_fill_duration method)
- Test: `tests/test_asset_selector.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_asset_selector.py`:

```python
class TestAlternatives:
    def test_fill_duration_captures_alternatives(self):
        """_fill_duration returns alternatives for each picked asset."""
        selector = AssetSelector()

        # Create a segment needing 5s
        segment = _make_segment(target_duration=5.0)

        # Create 6 assets: 3 will be picked (3s each = 9s, but pick stops at >=5s after 2),
        # remaining become alternatives. Use controlled embeddings.
        assets = []
        for i in range(6):
            a = _make_asset_record(
                file_path=f"/clips/alt_{i}.mp4",
                filename=f"alt_{i}.mp4",
                duration_seconds=3.0,
            )
            assets.append(a)

        # Build scored list — higher score first
        query_emb = [np.random.randn(1152).astype(np.float32)]
        query_emb[0] = query_emb[0] / np.linalg.norm(query_emb[0])
        scored = [(10.0 - i, a) for i, a in enumerate(assets)]

        sa = selector._fill_duration(segment, scored, query_emb, None)

        # Should have picked 2 assets (3s + 3s >= 5s target)
        assert len(sa.assets) == 2
        assert sa.assets[0].filename == "alt_0.mp4"
        assert sa.assets[1].filename == "alt_1.mp4"

        # Alternatives should be populated
        assert len(sa.alternatives) == 2  # one list per picked asset
        # Each alternative list has up to 5 unpicked candidates
        assert len(sa.alternatives[0]) <= 5
        assert len(sa.alternatives[1]) <= 5
        # Alternatives should not include picked assets
        picked_ids = {a.id for a in sa.assets}
        for alt_list in sa.alternatives:
            for alt in alt_list:
                assert alt.id not in picked_ids
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_asset_selector.py::TestAlternatives::test_fill_duration_captures_alternatives -v`
Expected: FAIL (SegmentAssets has no `alternatives` field)

- [ ] **Step 3: Add alternatives fields to SegmentAssets**

In `src/pipeline/asset_selector.py`, modify the `SegmentAssets` dataclass (lines 27-37). Add after `per_asset_style_scores`:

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
```

- [ ] **Step 4: Update `_fill_duration()` to capture runner-ups**

In `src/pipeline/asset_selector.py`, modify `_fill_duration()` (lines 233-271). After picking assets and computing scores, capture alternatives from the remaining scored candidates:

```python
    def _fill_duration(
        self,
        segment: ScriptSegment,
        scored: list[tuple[float, AssetRecord]],
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        keyframes_map: dict[UUID, list[KeyframeRecord]] | None = None,
    ) -> SegmentAssets:
        """Pick top-scored assets until segment duration is filled."""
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
        picked_ids = {a.id for a in assets}
        content_scores: list[float] = []
        style_scores: list[float] = []
        for _, asset in picked:
            kfs = keyframes_map.get(asset.id) if keyframes_map else None
            content_scores.append(keyframe_content_score(query_embeddings, kfs, asset.content_embedding))
            style_scores.append(keyframe_style_score(style_anchor, kfs, asset.style_embedding))

        # Capture runner-up alternatives (up to 5 per slot, shared pool)
        max_alternatives = 5
        unpicked = [a for _, a in scored if a.id not in picked_ids][:max_alternatives]
        alternatives: list[list[AssetRecord]] = [unpicked for _ in picked]
        alt_content: list[list[float]] = []
        alt_style: list[list[float]] = []
        for _ in picked:
            cs = []
            ss = []
            for alt in unpicked:
                kfs = keyframes_map.get(alt.id) if keyframes_map else None
                cs.append(keyframe_content_score(query_embeddings, kfs, alt.content_embedding))
                ss.append(keyframe_style_score(style_anchor, kfs, alt.style_embedding))
            alt_content.append(cs)
            alt_style.append(ss)

        return SegmentAssets(
            segment=segment,
            assets=assets,
            total_duration=total_dur,
            needs_trimming=total_dur > segment.target_duration,
            avg_content_score=sum(content_scores) / len(content_scores) if content_scores else 0.0,
            avg_style_score=sum(style_scores) / len(style_scores) if style_scores else 0.0,
            per_asset_content_scores=content_scores,
            per_asset_style_scores=style_scores,
            alternatives=alternatives,
            per_alternative_content_scores=alt_content,
            per_alternative_style_scores=alt_style,
        )
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_asset_selector.py::TestAlternatives -v`
Expected: PASS

- [ ] **Step 6: Run full asset_selector tests**

Run: `pytest tests/test_asset_selector.py -v`
Expected: All PASS (existing tests unaffected — new fields have default_factory)

- [ ] **Step 7: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "feat: capture runner-up alternatives in SegmentAssets"
```

---

### Task 2: Add clip_transition_overrides to CreativeBrief and build_transitions_list

**Files:**
- Modify: `src/pipeline/brief_processor.py:110`
- Modify: `src/pipeline/transition_utils.py:14-58`
- Test: `tests/test_pipeline_runner.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_pipeline_runner.py` inside the `TestBuildTransitionsList` class:

```python
    def test_clip_transition_overrides(self):
        """clip_transition_overrides apply directly to clip boundaries."""
        result = build_transitions_list(
            "dissolve", 0.3, None, total_clips=5, segment_clip_counts=[2, 3],
            clip_transition_overrides=[{"clip_index": 0, "transition": "wipeleft"}],
        )
        assert len(result) == 4
        assert result[0].name == TransitionType.WIPELEFT  # clip boundary 0
        assert result[1].name == TransitionType.DISSOLVE   # clip boundary 1 (seg boundary)
        assert result[2].name == TransitionType.DISSOLVE
        assert result[3].name == TransitionType.DISSOLVE

    def test_clip_overrides_after_segment_overrides(self):
        """clip_transition_overrides take precedence over segment overrides."""
        result = build_transitions_list(
            "dissolve", 0.3,
            [{"index": 0, "transition": "fade"}],  # seg boundary 0 = clip boundary 1
            total_clips=5, segment_clip_counts=[2, 3],
            clip_transition_overrides=[{"clip_index": 1, "transition": "wipeleft"}],
        )
        assert result[1].name == TransitionType.WIPELEFT  # clip override wins
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_pipeline_runner.py::TestBuildTransitionsList::test_clip_transition_overrides -v`
Expected: FAIL (unexpected keyword argument `clip_transition_overrides`)

- [ ] **Step 3: Add `clip_transition_overrides` to `CreativeBrief`**

In `src/pipeline/brief_processor.py`, add after line 110 (`transition_overrides`):

```python
    transition_overrides: list[dict] | None = None
    clip_transition_overrides: list[dict] | None = None
```

- [ ] **Step 4: Update `build_transitions_list()` to accept and apply clip overrides**

In `src/pipeline/transition_utils.py`, modify the function signature and add clip override logic after segment overrides:

```python
def build_transitions_list(
    default_transition: str | None,
    default_transition_duration: float,
    transition_overrides: list[dict] | None,
    total_clips: int,
    segment_clip_counts: list[int],
    clip_transition_overrides: list[dict] | None = None,
) -> list[TransitionEffect] | None:
    """Build the full transitions list from default + overrides.

    Returns None if no default transition is set.
    Each segment boundary override maps to the clip boundary between
    the last clip of segment N and the first clip of segment N+1.
    Clip-level overrides apply directly to clip boundary indices
    and take precedence over segment overrides.
    """
    if not default_transition:
        return None

    n_transitions = max(total_clips - 1, 0)
    if n_transitions == 0:
        return None

    tt = TransitionType(default_transition.lower())
    transitions = [
        TransitionEffect(name=tt, duration=default_transition_duration)
        for _ in range(n_transitions)
    ]

    if transition_overrides:
        for ov in transition_overrides:
            seg_boundary_idx = ov["index"]
            clip_idx = segment_boundary_to_clip_index(
                segment_clip_counts, seg_boundary_idx,
            )
            if 0 <= clip_idx < len(transitions):
                ov_tt = TransitionType(ov["transition"].lower())
                transitions[clip_idx] = TransitionEffect(
                    name=ov_tt, duration=default_transition_duration,
                )
            else:
                logger.warning(
                    "Transition override index %d mapped to clip boundary %d "
                    "(out of range 0..%d) — skipping",
                    seg_boundary_idx, clip_idx, n_transitions - 1,
                )

    # Apply per-clip overrides (take precedence over segment overrides)
    if clip_transition_overrides:
        for ov in clip_transition_overrides:
            clip_idx = ov["clip_index"]
            if 0 <= clip_idx < len(transitions):
                ov_tt = TransitionType(ov["transition"].lower())
                transitions[clip_idx] = TransitionEffect(
                    name=ov_tt, duration=default_transition_duration,
                )
            else:
                logger.warning(
                    "Clip transition override index %d out of range 0..%d — skipping",
                    clip_idx, n_transitions - 1,
                )

    return transitions
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_pipeline_runner.py::TestBuildTransitionsList -v`
Expected: All PASS

- [ ] **Step 6: Update `prepare_and_render` to pass clip overrides**

In `src/ui/pipeline_runner.py`, update the `prepare_and_render` method. Find the call to `build_transitions_list` (around line 203) and add `clip_transition_overrides`:

```python
            transitions_list = build_transitions_list(
                brief.default_transition,
                brief.default_transition_duration,
                brief.transition_overrides,
                total_clips,
                segment_clip_counts,
                clip_transition_overrides=brief.clip_transition_overrides,
            )
```

- [ ] **Step 7: Commit**

```bash
git add src/pipeline/brief_processor.py src/pipeline/transition_utils.py src/ui/pipeline_runner.py tests/test_pipeline_runner.py
git commit -m "feat: add clip_transition_overrides to CreativeBrief and build_transitions_list"
```

---

### Task 3: Add replace_clip_in_selection to PipelineRunner

**Files:**
- Modify: `src/ui/pipeline_runner.py`

- [ ] **Step 1: Add `replace_clip_in_selection()` method**

Add to `PipelineRunner` after the `select_assets` method (around line 158):

```python
    def replace_clip_in_selection(
        self,
        selection: SelectionResult,
        segment_index: int,
        clip_index: int,
        new_asset: AssetRecord,
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
    ) -> SelectionResult:
        """Replace a clip in the selection and recalculate scores."""
        from src.assets.database import keyframe_content_score, keyframe_style_score

        sa = selection.segment_assets[segment_index]
        sa.assets[clip_index] = new_asset

        # Recalculate scores for the replaced clip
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

        # Recalculate segment averages
        if sa.per_asset_content_scores:
            sa.avg_content_score = sum(sa.per_asset_content_scores) / len(sa.per_asset_content_scores)
        if sa.per_asset_style_scores:
            sa.avg_style_score = sum(sa.per_asset_style_scores) / len(sa.per_asset_style_scores)

        # Recalculate total duration
        sa.total_duration = sum(a.duration_seconds or 0.0 for a in sa.assets)
        sa.needs_trimming = sa.total_duration > sa.segment.target_duration

        # Recalculate overall style coherence
        all_assets = [a for seg_a in selection.segment_assets for a in seg_a.assets]
        selection.style_coherence_score = self.asset_selector._compute_coherence(all_assets)

        return selection
```

- [ ] **Step 2: Update `select_assets()` to store selection context**

Modify the existing `select_assets` method to also return query embeddings and style anchor for later use by the replacement flow. Store them in session state from the UI side. First, update `AssetSelector.select()` to return context.

Add a new dataclass in `src/pipeline/asset_selector.py` after `SelectionResult`:

```python
@dataclass
class SelectionContext:
    """Context needed for post-selection clip replacement."""
    query_embeddings: list[list[np.ndarray]]  # per segment
    style_anchor: np.ndarray | None
```

Update `_select_average`, `_select_first_clip`, `_select_reference_clip` to also return a `SelectionContext`. The simplest approach: add `selection_context` as a field to `SelectionResult`:

In `SelectionResult` (line 40-46), add:

```python
@dataclass
class SelectionResult:
    """Output of AssetSelector.select()."""
    segment_assets: list[SegmentAssets]
    style_anchor_asset_id: UUID | None
    style_coherence_score: float
    anchor_mode: str
    reference_path: Path | None = None
    query_embeddings_per_segment: list[list[np.ndarray]] = field(default_factory=list)
    style_anchor_embedding: np.ndarray | None = None
```

Then in each `_select_*` method, populate these fields before returning.

In `_select_average()` (around line 536), change the return to:

```python
        return SelectionResult(
            segment_assets=segment_assets_list,
            style_anchor_asset_id=None,
            style_coherence_score=self._compute_coherence(all_assets),
            anchor_mode="average",
            query_embeddings_per_segment=[qe for _, qe, _ in per_segment_candidates],
            style_anchor_embedding=mean_style,
        )
```

In `_select_first_clip()`, after the loop, store the query_embeddings per segment. Find where `segment_assets_list` is built and add:

```python
            query_embeddings_per_segment=all_query_embeddings,
            style_anchor_embedding=style_anchor,
```

(Collect `all_query_embeddings` as you iterate segments.)

In `_select_reference_clip()`, do the same.

- [ ] **Step 3: Run full test suite for asset_selector and pipeline_runner**

Run: `pytest tests/test_asset_selector.py tests/test_pipeline_runner.py -v`
Expected: All PASS

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/asset_selector.py src/ui/pipeline_runner.py
git commit -m "feat: add replace_clip_in_selection and SelectionContext"
```

---

### Task 4: Extract Step 3 UI into step3_helpers.py

**Files:**
- Create: `src/ui/views/step3_helpers.py`
- Modify: `src/ui/views/generate.py:839-1140`

This is the main UI task. It replaces the table-based clip display with video cards, adds the replacement panel, and adds per-clip transition selectors.

- [ ] **Step 1: Create `src/ui/views/step3_helpers.py`**

```python
"""Step 3 helpers — clip cards with video preview, replacement, per-clip transitions."""
from __future__ import annotations

import logging
from pathlib import Path
from uuid import UUID

import numpy as np
import streamlit as st

from src.assets.database import AssetRecord
from src.pipeline.asset_selector import SegmentAssets, SelectionResult
from src.ui.pipeline_runner import PipelineRunner

logger = logging.getLogger(__name__)


def _get_runner() -> PipelineRunner:
    return st.session_state["pipeline_runner"]


def render_clip_card(
    asset: AssetRecord,
    content_score: float,
    style_score: float,
    clip_key: str,
) -> bool:
    """Render a single clip card with video preview. Returns True if Replace was clicked."""
    col_video, col_info = st.columns([1, 2])

    with col_video:
        video_path = Path(asset.file_path)
        if video_path.exists():
            st.video(str(video_path))
        else:
            st.caption(f"[missing: {asset.filename}]")

    with col_info:
        st.write(f"**{asset.filename}**")
        st.write(f"Duration: {asset.duration_seconds or 0:.1f}s | "
                 f"Content: {content_score:.2f} | Style: {style_score:.2f}")
        replace_clicked = st.button("Replace", key=f"replace_{clip_key}")

    return replace_clicked


def render_replacement_panel(
    segment_index: int,
    clip_index: int,
    sa: SegmentAssets,
    selection: SelectionResult,
) -> None:
    """Render the replacement panel with Alternatives and Search tabs."""
    runner = _get_runner()
    panel_key = f"replace_panel_{segment_index}_{clip_index}"

    tab_alt, tab_search = st.tabs(["Alternatives", "Search"])

    with tab_alt:
        if clip_index < len(sa.alternatives) and sa.alternatives[clip_index]:
            alternatives = sa.alternatives[clip_index]
            alt_cs = (
                sa.per_alternative_content_scores[clip_index]
                if clip_index < len(sa.per_alternative_content_scores) else []
            )
            alt_ss = (
                sa.per_alternative_style_scores[clip_index]
                if clip_index < len(sa.per_alternative_style_scores) else []
            )
            for j, alt in enumerate(alternatives):
                col_v, col_i = st.columns([1, 2])
                with col_v:
                    vp = Path(alt.file_path)
                    if vp.exists():
                        st.video(str(vp))
                with col_i:
                    cs = alt_cs[j] if j < len(alt_cs) else 0.0
                    ss = alt_ss[j] if j < len(alt_ss) else 0.0
                    st.write(f"**{alt.filename}** — {alt.duration_seconds or 0:.1f}s")
                    st.write(f"Content: {cs:.2f} | Style: {ss:.2f}")
                    if st.button("Use This", key=f"use_alt_{panel_key}_{j}"):
                        _do_replacement(selection, segment_index, clip_index, alt)
        else:
            st.info("No alternatives available.")

    with tab_search:
        query = st.text_input("Search query", key=f"search_{panel_key}",
                              placeholder="e.g. close-up of hands typing")
        if st.button("Search", key=f"search_btn_{panel_key}") and query.strip():
            with st.spinner("Searching..."):
                results = runner.search_assets_with_scores(query.strip(), limit=10)
            if results:
                for j, (asset, score) in enumerate(results):
                    col_v, col_i = st.columns([1, 2])
                    with col_v:
                        vp = Path(asset.file_path)
                        if vp.exists():
                            st.video(str(vp))
                    with col_i:
                        st.write(f"**{asset.filename}** — {asset.duration_seconds or 0:.1f}s")
                        st.write(f"Score: {score:.3f}")
                        if st.button("Use This", key=f"use_search_{panel_key}_{j}"):
                            _do_replacement(selection, segment_index, clip_index, asset)
            else:
                st.info("No results found.")


def _do_replacement(
    selection: SelectionResult,
    segment_index: int,
    clip_index: int,
    new_asset: AssetRecord,
) -> None:
    """Perform clip replacement with score recalculation."""
    runner = _get_runner()
    query_embeddings = (
        selection.query_embeddings_per_segment[segment_index]
        if segment_index < len(selection.query_embeddings_per_segment) else []
    )
    updated = runner.replace_clip_in_selection(
        selection, segment_index, clip_index, new_asset,
        query_embeddings=query_embeddings,
        style_anchor=selection.style_anchor_embedding,
    )
    st.session_state["selection_result"] = updated
    st.rerun()


def render_clip_transition_row(
    global_clip_index: int,
    default_transition: str | None,
    show_selectors: bool,
) -> dict | None:
    """Render a thin transition indicator between clips.

    Returns {"clip_index": int, "transition": str} override dict, or None.
    """
    if default_transition is None:
        return None

    overrides = st.session_state.get("clip_transition_overrides") or []
    current = default_transition
    for ov in overrides:
        if ov["clip_index"] == global_clip_index:
            current = ov["transition"]
            break

    if not show_selectors:
        st.caption(f"↕ {current}")
        return None

    # Import the transition selector from generate.py
    from src.ui.views.generate import _render_transition_selector
    selected = _render_transition_selector(
        index=f"clip_{global_clip_index}",
        default_transition=default_transition,
    )
    if selected:
        return {"clip_index": global_clip_index, "transition": selected}
    return None


def render_segment_clips(
    segment_index: int,
    sa: SegmentAssets,
    selection: SelectionResult,
    default_transition: str | None,
    global_clip_offset: int,
) -> list[dict]:
    """Render all clips in a segment with video previews, replace buttons, and transitions.

    Returns list of clip transition overrides.
    """
    clip_overrides: list[dict] = []

    # Customize transitions toggle
    show_trans = False
    if default_transition and len(sa.assets) > 1:
        show_trans = st.checkbox(
            "Customize transitions", key=f"custom_trans_seg_{segment_index}",
        )

    for j, asset in enumerate(sa.assets):
        cs = sa.per_asset_content_scores[j] if j < len(sa.per_asset_content_scores) else 0.0
        ss = sa.per_asset_style_scores[j] if j < len(sa.per_asset_style_scores) else 0.0

        clip_key = f"seg{segment_index}_clip{j}"
        replace_clicked = render_clip_card(asset, cs, ss, clip_key)

        # Replace panel
        if replace_clicked:
            st.session_state[f"replacing_{clip_key}"] = True

        if st.session_state.get(f"replacing_{clip_key}"):
            render_replacement_panel(segment_index, j, sa, selection)
            if st.button("Cancel", key=f"cancel_{clip_key}"):
                st.session_state[f"replacing_{clip_key}"] = False
                st.rerun()

        # Transition between this clip and the next (within segment)
        if j < len(sa.assets) - 1 and default_transition:
            global_idx = global_clip_offset + j
            ov = render_clip_transition_row(global_idx, default_transition, show_trans)
            if ov:
                clip_overrides.append(ov)

    return clip_overrides
```

- [ ] **Step 2: Update `_render_step3()` in generate.py to use step3_helpers**

Replace the clip table and transition rendering in `_render_step3()` (lines 997-1044 in `src/ui/views/generate.py`). The new version delegates to `step3_helpers`:

```python
    from src.ui.views.step3_helpers import render_segment_clips

    all_clip_overrides: list[dict] = []
    global_clip_offset = 0

    for i, sa in enumerate(segment_assets):
        seg = sa.segment
        with st.expander(
            f"{seg.segment_type.upper()} — {sa.total_duration:.1f}s / "
            f"{seg.target_duration:.1f}s target — {len(sa.assets)} clips",
            expanded=True,
        ):
            clip_ovs = render_segment_clips(
                segment_index=i,
                sa=sa,
                selection=selection,
                default_transition=default_transition,
                global_clip_offset=global_clip_offset,
            )
            all_clip_overrides.extend(clip_ovs)

        global_clip_offset += len(sa.assets)

        # Transition selector between this segment and the next
        if i < len(segment_assets) - 1 and default_transition is not None:
            selected = _render_transition_selector(
                index=i,
                default_transition=default_transition,
            )
            transition_selections.append(
                {"index": i, "transition": selected} if selected else None
            )

    # Save overrides to session state
    overrides = [s for s in transition_selections if s is not None]
    st.session_state["transition_overrides"] = overrides if overrides else None
    st.session_state["clip_transition_overrides"] = all_clip_overrides if all_clip_overrides else None
```

Remove the old `st.table(rows)` code and the score caption that was inside the expander.

- [ ] **Step 3: Update the brief construction before render to include clip_transition_overrides**

In `_render_step3()`, find where `brief` is used for rendering (around line 1109 in the "Render Video" button handler). Before calling `prepare_and_render`, update the brief:

```python
                brief.clip_transition_overrides = st.session_state.get("clip_transition_overrides")
```

- [ ] **Step 4: Verify imports and run the app**

Run: `python -c "from src.ui.views.step3_helpers import render_segment_clips; print('OK')"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/ui/views/step3_helpers.py src/ui/views/generate.py
git commit -m "feat: rewrite Step 3 with video previews, clip replacement, per-clip transitions"
```

---

### Task 5: Store query_embeddings_per_segment in _select_* methods

**Files:**
- Modify: `src/pipeline/asset_selector.py:296-540`

This task populates `query_embeddings_per_segment` and `style_anchor_embedding` in the `SelectionResult` returned by each `_select_*` method.

- [ ] **Step 1: Update `_select_average()`**

In `_select_average()` (around line 536), change the return statement to include context:

```python
        return SelectionResult(
            segment_assets=segment_assets_list,
            style_anchor_asset_id=None,
            style_coherence_score=self._compute_coherence(all_assets),
            anchor_mode="average",
            query_embeddings_per_segment=[qe for _, qe, _ in per_segment_candidates],
            style_anchor_embedding=mean_style,
        )
```

- [ ] **Step 2: Update `_select_first_clip()`**

In `_select_first_clip()`, collect query embeddings as segments are processed. Find the loop where `_select_for_segment` is called and collect:

```python
        all_query_embeddings: list[list[np.ndarray]] = []
```

Before each `_select_for_segment` call, compute and store:

```python
            query_embeddings = [
                embedding_service.embed_text(q) for q in seg.visual_search_queries
            ]
            all_query_embeddings.append(query_embeddings)
```

Note: `_select_for_segment` already computes these internally, but we need them externally. The cleanest approach is to compute them once and pass them through. However, to minimize changes, just recompute them when building the return value — the cost is negligible (text embeddings are fast and already cached in the model).

Actually, looking at `_select_first_clip()` more carefully, it calls `_select_for_segment` which internally computes `query_embeddings`. To avoid duplication, collect them in the return:

```python
        all_query_embeddings = []
        for seg in segments:
            all_query_embeddings.append([
                embedding_service.embed_text(q) for q in seg.visual_search_queries
            ])
```

Add before the return, and include in `SelectionResult`:

```python
        return SelectionResult(
            segment_assets=segment_assets_list,
            style_anchor_asset_id=style_anchor_asset_id,
            style_coherence_score=self._compute_coherence(all_assets),
            anchor_mode="first_clip",
            query_embeddings_per_segment=all_query_embeddings,
            style_anchor_embedding=style_anchor,
        )
```

- [ ] **Step 3: Update `_select_reference_clip()`**

Same pattern — collect query embeddings and style anchor, add to return. The reference clip method uses the reference path's style embedding as anchor. Find the style_anchor computation and include it.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_asset_selector.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/asset_selector.py
git commit -m "feat: populate query_embeddings_per_segment and style_anchor in SelectionResult"
```

---

### Task 6: Run Full Test Suite and Verify

**Files:** None (verification only)

- [ ] **Step 1: Run all tests**

Run: `pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 2: Verify imports**

Run: `python -c "from src.ui.views.step3_helpers import render_segment_clips, render_clip_card, render_replacement_panel; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Manual verification**

Run: `streamlit run src/ui/app.py`
1. Generate a brief, process through Steps 1-2
2. In Step 3: verify video previews appear for each clip
3. Click "Replace" on a clip — verify alternatives tab and search tab appear
4. Swap a clip — verify scores update
5. Toggle "Customize transitions" within a segment — verify per-clip selectors appear
6. Render a video — verify transitions apply correctly
