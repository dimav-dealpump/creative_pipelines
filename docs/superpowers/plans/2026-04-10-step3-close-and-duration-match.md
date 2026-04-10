# Step 3: Close Button + Duration Match Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a close button to the replacement panel and allow matching the original clip's duration via per-clip ffmpeg trimming.

**Architecture:** Extend `SegmentAssets` with `clip_duration_overrides`. `_prepare_clips()` trims per-clip when overrides are set. `replace_clip_in_selection()` accepts a `duration_override` parameter and sets the override list. UI adds a close button and dual "Use This" buttons.

**Tech Stack:** Streamlit, ffmpeg subprocess, pytest

---

## File Structure

| File | Responsibility |
|------|---------------|
| `src/pipeline/asset_selector.py` | Add `clip_duration_overrides` field to `SegmentAssets` |
| `src/ui/pipeline_runner.py` | `_prepare_clips` per-clip trimming + `replace_clip_in_selection` override param |
| `src/ui/views/step3_helpers.py` | Close button, dual "Use This" buttons, pass override |
| `tests/test_asset_selector.py` | Test new field defaults |
| `tests/test_pipeline_runner.py` | Test `_prepare_clips` with duration overrides |

---

### Task 1: Add clip_duration_overrides to SegmentAssets

**Files:**
- Modify: `src/pipeline/asset_selector.py` (SegmentAssets dataclass, lines 27-40)
- Test: `tests/test_asset_selector.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_asset_selector.py` inside `TestSegmentAssets`:

```python
    def test_clip_duration_overrides_defaults_empty(self):
        """clip_duration_overrides defaults to empty list."""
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
        assert sa.clip_duration_overrides == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_asset_selector.py::TestSegmentAssets::test_clip_duration_overrides_defaults_empty -v`
Expected: FAIL with `AttributeError: 'SegmentAssets' object has no attribute 'clip_duration_overrides'`

- [ ] **Step 3: Add field to SegmentAssets**

In `src/pipeline/asset_selector.py`, modify the `SegmentAssets` dataclass. Add `clip_duration_overrides` after `per_alternative_style_scores`:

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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_asset_selector.py::TestSegmentAssets::test_clip_duration_overrides_defaults_empty -v`
Expected: PASS

- [ ] **Step 5: Run full asset_selector tests**

Run: `pytest tests/test_asset_selector.py -v`
Expected: All PASS (existing tests unaffected, new field has default)

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "feat: add clip_duration_overrides to SegmentAssets"
```

---

### Task 2: Per-clip trimming in _prepare_clips

**Files:**
- Modify: `src/ui/pipeline_runner.py` (_prepare_clips method, lines 410-509)
- Test: `tests/test_pipeline_runner.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_pipeline_runner.py`. Find `TestPrepareClips` class (if it exists) or add a new class. The test should verify that when a middle clip has a duration override, it gets trimmed via ffmpeg:

```python
class TestPrepareClipsWithDurationOverrides:
    def test_middle_clip_override_triggers_trim(self, tmp_path):
        """A middle clip with duration_override is trimmed via ffmpeg."""
        from unittest.mock import patch, MagicMock
        from src.ui.pipeline_runner import PipelineRunner
        from src.pipeline.asset_selector import SegmentAssets

        # Set up three real 3s clips via ffmpeg lavfi so the test can actually trim them
        import subprocess
        clip_paths = []
        for i in range(3):
            p = tmp_path / f"clip{i}.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi",
                 "-i", "testsrc=duration=3:size=320x240:rate=25",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)],
                capture_output=True, check=True,
            )
            clip_paths.append(p)

        assets = []
        for i, p in enumerate(clip_paths):
            a = MagicMock()
            a.id = f"uuid-{i}"
            a.file_path = str(p)
            a.filename = p.name
            a.duration_seconds = 3.0
            assets.append(a)

        segment = MagicMock()
        segment.target_duration = 9.0

        sa = SegmentAssets(
            segment=segment,
            assets=assets,
            total_duration=9.0,
            needs_trimming=False,  # total fits, no segment-level trim
            avg_content_score=0.0,
            avg_style_score=0.0,
            clip_duration_overrides=[None, 1.5, None],  # trim middle clip to 1.5s
        )

        runner = PipelineRunner.__new__(PipelineRunner)
        result = runner._prepare_clips([sa], tmp_path, transition_overlap=0.0)

        assert len(result) == 3
        # First and third clips are original paths
        assert str(result[0]) == str(clip_paths[0])
        assert str(result[2]) == str(clip_paths[2])
        # Middle clip is a trimmed temp file
        assert str(result[1]) != str(clip_paths[1])
        # Verify trimmed duration via ffprobe
        probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", str(result[1])],
            capture_output=True, text=True, check=True,
        )
        import json
        duration = float(json.loads(probe.stdout)["format"]["duration"])
        assert 1.3 < duration < 1.7  # allow tolerance for ffmpeg trimming
```

Mark with `@pytest.mark.skipif` to skip without ffmpeg:

```python
import shutil
pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not available",
)
```

Apply this mark to the new class only (not the whole file).

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline_runner.py::TestPrepareClipsWithDurationOverrides -v`
Expected: FAIL — the middle clip will not be trimmed (returned as original path)

- [ ] **Step 3: Update `_prepare_clips()` to respect per-clip overrides**

In `src/ui/pipeline_runner.py`, modify `_prepare_clips()`. The current logic has two branches: `needs_trimming=False` (append all as-is) and `needs_trimming=True` (drop/trim last clip). In both branches, before appending each clip to `all_clips`, check for a per-clip override and trim via ffmpeg if set.

Extract a helper method at the class level, above `_prepare_clips`:

```python
    def _trim_clip_to_duration(
        self,
        src_path: Path,
        duration: float,
        temp_dir: Path,
        label: str,
    ) -> Path:
        """Trim a clip to the specified duration via ffmpeg, return the trimmed path."""
        trimmed_path = temp_dir / f"override_{label}_{src_path.name}"
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(src_path),
                "-t", f"{duration:.3f}",
                "-c", "copy",
                str(trimmed_path),
            ],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg trim failed for {src_path}: {result.stderr}"
            )
        return trimmed_path
```

Then in `_prepare_clips()`, introduce a per-asset helper that resolves the path for a given asset index, applying override if set:

```python
        def resolve_clip_path(asset, clip_idx: int, seg_idx: int) -> Path:
            src = Path(asset.file_path)
            if not src.exists():
                raise FileNotFoundError(f"Clip missing: {src} (asset {asset.id})")
            override = (
                sa.clip_duration_overrides[clip_idx]
                if clip_idx < len(sa.clip_duration_overrides)
                else None
            )
            if override is not None and override > 0:
                return self._trim_clip_to_duration(
                    src, override, temp_dir, f"s{seg_idx}c{clip_idx}",
                )
            return src
```

Then replace the existing `all_clips.append(clip_path)` calls to use this resolver. Both the no-trim branch (lines 439-447) and the trimming branch (lines 466-473 for untrimmed clips, and lines 476-507 for the last trimmed clip) need updating.

**Important nuance for the last-clip trim branch:** the existing code trims the last clip based on segment overshoot. If the last clip also has a per-clip override, the per-clip override should take precedence (don't double-trim). The simplest approach: if the last clip has an override, skip segment-level last-clip trimming and just use `resolve_clip_path` for it too.

Full updated `_prepare_clips()`:

```python
    def _prepare_clips(
        self,
        segment_assets_list: list[SegmentAssets],
        temp_dir: Path,
        transition_overlap: float = 0.0,
    ) -> list[Path]:
        """Collect and trim clips for all segments.

        Mirrors ``Stage2Pipeline._prepare_clips`` logic: drops trailing clips
        when overshoot >= their duration, then trims the last clip via ffmpeg.
        ``transition_overlap`` adds extra budget so clips compensate for xfade.
        Per-clip ``clip_duration_overrides`` are applied first, taking precedence
        over segment-level last-clip trim for the overridden clips.
        """
        all_clips: list[Path] = []

        total_target = sum(sa.segment.target_duration for sa in segment_assets_list)
        overlap_budgets: list[float] = []
        for sa in segment_assets_list:
            if total_target > 0 and transition_overlap > 0:
                overlap_budgets.append(
                    transition_overlap * sa.segment.target_duration / total_target
                )
            else:
                overlap_budgets.append(0.0)

        for seg_idx, sa in enumerate(segment_assets_list):
            if not sa.assets:
                raise ValueError(f"Segment {seg_idx} has no assets")

            def resolve_clip_path(asset, clip_idx: int) -> Path:
                src = Path(asset.file_path)
                if not src.exists():
                    raise FileNotFoundError(f"Clip missing: {src} (asset {asset.id})")
                override = (
                    sa.clip_duration_overrides[clip_idx]
                    if clip_idx < len(sa.clip_duration_overrides)
                    else None
                )
                if override is not None and override > 0:
                    return self._trim_clip_to_duration(
                        src, override, temp_dir, f"s{seg_idx}c{clip_idx}",
                    )
                return src

            if not sa.needs_trimming:
                for clip_idx, asset in enumerate(sa.assets):
                    all_clips.append(resolve_clip_path(asset, clip_idx))
                continue

            # Trimming needed — work with a mutable copy of assets and track indices
            assets = list(sa.assets)
            orig_indices = list(range(len(assets)))
            for asset in assets:
                if asset.duration_seconds is None:
                    raise ValueError(
                        f"Cannot trim segment {seg_idx}: asset '{asset.filename}' "
                        f"has no duration_seconds"
                    )

            # Effective duration of each clip for overshoot math honours overrides
            def effective_duration(asset, clip_idx: int) -> float:
                override = (
                    sa.clip_duration_overrides[clip_idx]
                    if clip_idx < len(sa.clip_duration_overrides)
                    else None
                )
                if override is not None and override > 0:
                    return override
                return asset.duration_seconds

            effective_total = sum(
                effective_duration(a, i) for i, a in zip(orig_indices, assets)
            )
            effective_target = sa.segment.target_duration + overlap_budgets[seg_idx]
            overshoot = effective_total - effective_target

            # Drop trailing clips while overshoot >= last clip's effective duration
            while len(assets) > 1 and overshoot >= effective_duration(assets[-1], orig_indices[-1]):
                overshoot -= effective_duration(assets[-1], orig_indices[-1])
                assets.pop()
                orig_indices.pop()

            # Add untrimmed clips (everything except the last)
            for asset, clip_idx in zip(assets[:-1], orig_indices[:-1]):
                all_clips.append(resolve_clip_path(asset, clip_idx))

            # Last clip: honour per-clip override first; otherwise segment-level trim
            last = assets[-1]
            last_orig_idx = orig_indices[-1]
            last_override = (
                sa.clip_duration_overrides[last_orig_idx]
                if last_orig_idx < len(sa.clip_duration_overrides)
                else None
            )
            if last_override is not None and last_override > 0:
                all_clips.append(resolve_clip_path(last, last_orig_idx))
            else:
                last_path = Path(last.file_path)
                if not last_path.exists():
                    raise FileNotFoundError(
                        f"Clip missing: {last_path} (asset {last.id})"
                    )
                if overshoot > 0:
                    trimmed_dur = last.duration_seconds - overshoot
                    if trimmed_dur <= 0:
                        raise ValueError(
                            f"Cannot trim segment {seg_idx}: overshoot ({overshoot:.2f}s) "
                            f"exceeds remaining clip duration ({last.duration_seconds}s)"
                        )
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

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_pipeline_runner.py::TestPrepareClipsWithDurationOverrides -v`
Expected: PASS

- [ ] **Step 5: Run full pipeline_runner tests**

Run: `pytest tests/test_pipeline_runner.py -v`
Expected: All PASS (existing tests use `clip_duration_overrides=[]` by default, so resolve_clip_path returns the original path)

- [ ] **Step 6: Commit**

```bash
git add src/ui/pipeline_runner.py tests/test_pipeline_runner.py
git commit -m "feat: per-clip duration overrides in _prepare_clips via ffmpeg trim"
```

---

### Task 3: replace_clip_in_selection accepts duration_override

**Files:**
- Modify: `src/ui/pipeline_runner.py` (replace_clip_in_selection method, lines 161-202)

- [ ] **Step 1: Update method signature and implementation**

In `src/ui/pipeline_runner.py`, modify `replace_clip_in_selection` to accept the optional `duration_override` parameter and update `sa.clip_duration_overrides`:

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

        If ``duration_override`` is provided, the render pipeline will trim
        the new clip to that duration (enforced in _prepare_clips).
        """
        from src.assets.database import keyframe_content_score, keyframe_style_score

        sa = selection.segment_assets[segment_index]
        sa.assets[clip_index] = new_asset

        # Ensure clip_duration_overrides has the same length as assets
        while len(sa.clip_duration_overrides) < len(sa.assets):
            sa.clip_duration_overrides.append(None)
        sa.clip_duration_overrides[clip_index] = duration_override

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

        # Recalculate total duration — use override where set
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

- [ ] **Step 2: Run tests**

Run: `pytest tests/test_pipeline_runner.py -v`
Expected: All PASS

- [ ] **Step 3: Commit**

```bash
git add src/ui/pipeline_runner.py
git commit -m "feat: replace_clip_in_selection accepts duration_override"
```

---

### Task 4: UI — Close button + dual "Use This" buttons

**Files:**
- Modify: `src/ui/views/step3_helpers.py`

- [ ] **Step 1: Add close button header to `render_replacement_panel`**

In `src/ui/views/step3_helpers.py`, at the top of `render_replacement_panel()` (before the `st.tabs` call), add:

```python
def render_replacement_panel(
    segment_index: int,
    clip_index: int,
    sa,
    selection,
) -> None:
    """Show alternative / search tabs for replacing a clip."""
    # Header with close button
    col_header, col_close = st.columns([6, 1])
    with col_header:
        st.markdown("**Replace clip**")
    with col_close:
        if st.button("✕", key=f"close_panel_{segment_index}_{clip_index}"):
            st.session_state[f"replacing_seg{segment_index}"] = None
            st.rerun()

    # Capture the original (currently-selected) duration to offer duration match
    current_asset = sa.assets[clip_index]
    current_override = (
        sa.clip_duration_overrides[clip_index]
        if clip_index < len(sa.clip_duration_overrides)
        else None
    )
    original_duration = (
        current_override if current_override is not None and current_override > 0
        else (current_asset.duration_seconds or 0.0)
    )

    tab_alt, tab_search = st.tabs(["Alternatives", "Search"])
```

- [ ] **Step 2: Update `_do_replacement` to accept and forward duration_override**

```python
def _do_replacement(
    selection,
    segment_index: int,
    clip_index: int,
    new_asset,
    duration_override: float | None = None,
) -> None:
    """Swap a clip via the pipeline runner and rerun."""
    runner = st.session_state["pipeline_runner"]
    query_embeddings = selection.query_embeddings_per_segment[segment_index]
    style_anchor = selection.style_anchor_embedding

    updated = runner.replace_clip_in_selection(
        selection,
        segment_index,
        clip_index,
        new_asset,
        query_embeddings,
        style_anchor,
        duration_override=duration_override,
    )
    st.session_state["selection_result"] = updated
    st.rerun()
```

- [ ] **Step 3: Add dual "Use This" buttons in Alternatives tab**

In `render_replacement_panel`, inside the Alternatives tab loop, replace the single "Use This" button with the dual button logic:

```python
                with col_d:
                    st.markdown(f"**{alt_asset.filename}**")
                    dur = alt_asset.duration_seconds or 0.0
                    st.caption(
                        f"Duration: {dur:.1f}s  ·  "
                        f"Content: {c_score:.2f}  ·  "
                        f"Style: {s_score:.2f}"
                    )
                    btn_col1, btn_col2 = st.columns(2)
                    with btn_col1:
                        if st.button(
                            f"Use full ({dur:.1f}s)",
                            key=f"alt_full_{segment_index}_{clip_index}_{k}",
                        ):
                            _do_replacement(
                                selection, segment_index, clip_index, alt_asset,
                            )
                    with btn_col2:
                        if dur >= original_duration > 0:
                            if st.button(
                                f"Match ({original_duration:.1f}s)",
                                key=f"alt_match_{segment_index}_{clip_index}_{k}",
                            ):
                                _do_replacement(
                                    selection, segment_index, clip_index, alt_asset,
                                    duration_override=original_duration,
                                )
```

- [ ] **Step 4: Add dual "Use This" buttons in Search tab**

In `render_replacement_panel`, inside the Search tab results loop, replace the single "Use This" button with the same dual logic:

```python
                with col_d:
                    st.markdown(f"**{r_asset.filename}**")
                    dur = r_asset.duration_seconds or 0.0
                    st.caption(f"Duration: {dur:.1f}s  ·  Content: {r_score:.2f}")
                    btn_col1, btn_col2 = st.columns(2)
                    with btn_col1:
                        if st.button(
                            f"Use full ({dur:.1f}s)",
                            key=f"{search_key}_full_{r_idx}",
                        ):
                            _do_replacement(
                                selection, segment_index, clip_index, r_asset,
                            )
                    with btn_col2:
                        if dur >= original_duration > 0:
                            if st.button(
                                f"Match ({original_duration:.1f}s)",
                                key=f"{search_key}_match_{r_idx}",
                            ):
                                _do_replacement(
                                    selection, segment_index, clip_index, r_asset,
                                    duration_override=original_duration,
                                )
```

- [ ] **Step 5: Verify imports work**

Run: `python -c "from src.ui.views.step3_helpers import render_replacement_panel, _do_replacement; print('OK')"`
Expected: `OK`

- [ ] **Step 6: Commit**

```bash
git add src/ui/views/step3_helpers.py
git commit -m "feat: close button and dual Use This buttons in replacement panel"
```

---

### Task 5: Full test suite + manual verification

**Files:** None (verification only)

- [ ] **Step 1: Run all tests**

Run: `pytest tests/ -v`
Expected: All PASS (new trimming test may be skipped if ffmpeg not available)

- [ ] **Step 2: Verify imports**

Run: `python -c "from src.ui.views.step3_helpers import render_replacement_panel; from src.ui.pipeline_runner import PipelineRunner; from src.pipeline.asset_selector import SegmentAssets; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Manual UI test**

Run: `streamlit run src/ui/app.py`
1. Generate a brief, process through Steps 1-2
2. In Step 3: click Replace on a clip
3. Verify Close (✕) button at top of panel, click it, verify panel closes
4. Click Replace again, scroll to an alternative, verify two buttons: "Use full (X.Xs)" and "Match (Y.Ys)" (if alt >= original)
5. Click "Match" — verify the clip swaps and the displayed duration matches the original
6. Render the video, verify the output plays correctly with the new clip trimmed to original length
