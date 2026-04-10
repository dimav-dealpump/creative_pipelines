# Cut Rhythm Control — Design

**Date:** 2026-04-10
**Status:** Approved, ready for planning
**Related:** Slow pacing in generated videos (median 1.4s vs pro 0.9s on the Amazon UGC test case)

## Problem

The asset selection pipeline picks whole clips and fills a segment's target duration by stacking them. For a library with average clip duration ~1.3s and segments of 8-14s, this produces 3-10 cuts per segment with variable length (mean 1.8s, median 1.4s on the test run). Professional UGC ads cut much faster (median ~0.9s, no scene over 2.6s). There is no knob to control cut rhythm today.

Root causes:
1. **`_fill_duration` picks whole clips** — no subdivision; cut count is a side-effect of clip durations and segment target.
2. **Prompt has zero pacing guidance** — the LLM has no signal about visual cut rhythm; `visual_search_queries` are only 2-3 per segment, limiting candidate diversity.
3. **Stage2 only trims the last clip** and only when the segment overshoots; frame-accurate trimming isn't used for intentional pacing.

## Goal

Provide a deterministic opt-in knob — `target_cut_duration` (seconds per cut) — that, when set, makes the pipeline generate cuts at approximately that rhythm regardless of source clip durations. Default behavior is unchanged.

## Out of scope

- Beat-sync to music
- Per-phrase / word-level editing plans (future "Option C" work)
- Changing the content-scoring formula
- Auto-detecting rhythm from `creative_direction`
- Changing the segment structure the LLM emits (still hook/body/cta)

## Architecture

```
CreativeBrief(target_cut_duration=1.0)
        │
        ▼
BriefProcessor ── generates segments (hook/body/cta) + 4-8 visual_search_queries per segment
        │
        ▼
Voiceover ── produces real per-segment durations (unchanged)
        │
        ▼
AssetSelector
  ├─ _fetch_candidates: oversamples to cuts_needed × candidates_per_query
  ├─ _score_candidate: returns (composite_score, anchor_keyframe_ts)
  └─ _fill_duration: branches on target_cut_duration
        ├─ None → legacy _fill_by_duration (unchanged)
        └─ set  → _fill_by_cut_count (new)
              emits TrimSpec per picked asset
        │
        ▼
Stage2._prepare_clips
  └─ if sa.trim_specs → frame-accurate ffmpeg cut per spec
        │
        ▼
Rendered video at target rhythm
```

**Additive invariant:** every existing code path remains unchanged when `target_cut_duration is None`. This is enforced by tests #6 and #17.

## Data model changes

### `CreativeBrief` (`src/pipeline/brief_processor.py`)

```python
@dataclass
class CreativeBrief:
    ...
    target_cut_duration: float | None = None
```

**Validation** in `__post_init__`:
- If set, must be in `[0.3, 5.0]` (inclusive). Outside → `ValueError`.
- Rationale: <0.3s is seizure-inducing and unusable; >5.0 defeats the purpose (use default path).

### Existing infrastructure to reuse

`SegmentAssets` already has a `clip_duration_overrides: list[float | None]` field populated by the Streamlit UI's manual clip replacement flow, and `pipeline_runner.py` has a `_trim_clip_to_duration` helper that re-encodes frame-accurately. However:

1. `clip_duration_overrides` stores only a duration — no start offset → cannot express keyframe-anchored trims
2. The trim is applied in `pipeline_runner.py::_prepare_clips`, not `stage2.py::_prepare_clips` → CLI path bypasses it entirely
3. The two `_prepare_clips` implementations have drifted; unifying them is out of scope for this work but noted as follow-up

**Decision:** add a new parallel field `clip_trim_specs` on `SegmentAssets` (non-conflicting with the existing override field) and teach `stage2.py::_prepare_clips` to honor it. The existing `clip_duration_overrides` UI flow is untouched.

### `TrimSpec` (new, in `src/pipeline/asset_selector.py`)

```python
@dataclass
class TrimSpec:
    start_sec: float                    # ffmpeg -ss value
    duration_sec: float                 # ffmpeg -t value
    anchor_keyframe_ts: float | None    # for debugging/logging
```

### `SegmentAssets` (`src/pipeline/asset_selector.py`)

```python
@dataclass
class SegmentAssets:
    ...
    clip_duration_overrides: list[float | None] = field(default_factory=list)  # existing, unchanged
    clip_trim_specs: list[TrimSpec | None] = field(default_factory=list)       # NEW
```

Empty list preserves current behavior. When populated, `clip_trim_specs[i]` takes precedence over `clip_duration_overrides[i]` for clip `i` in `stage2._prepare_clips` (never mixed in the same clip).

### `keyframe_content_score` (`src/assets/database.py`)

New function, existing one kept as a thin wrapper:

```python
def keyframe_content_score_with_match(
    query_embeddings: list[np.ndarray],
    keyframes: list[KeyframeRecord] | None,
    fallback_embedding: np.ndarray | None,
) -> tuple[float, float | None]:
    """Returns (best_score, timestamp_sec_of_best_keyframe_or_None)."""

def keyframe_content_score(...) -> float:
    score, _ = keyframe_content_score_with_match(...)
    return score
```

## Asset selector changes

### `AssetSelector.__init__`

New parameter: `target_cut_duration: float | None = None`. Stored as `self.target_cut_duration`.

### `AssetSelector.select`

New keyword override: `target_cut_duration: float | None = None`. When passed, overrides the instance default for this call. Effective value is `override if override is not None else self.target_cut_duration`. The effective value is threaded through to `_select_for_segment`, `_fetch_candidates`, and `_fill_duration`.

### `_fetch_candidates`

Oversample when cut rhythm is active:

```python
if effective_cut_duration and segment_target_duration:
    cuts_needed = math.ceil(segment_target_duration / effective_cut_duration)
    effective_limit = max(limit, cuts_needed * self.candidates_per_query)
else:
    effective_limit = limit
```

Tag filter and fallback logic stay identical.

### `_score_candidate`

Returns `tuple[float, float | None]` — `(composite_score, anchor_keyframe_ts)`. Internally calls `keyframe_content_score_with_match` to get the anchor timestamp.

### `_fill_duration` — dispatch

The existing method body is renamed to `_fill_by_duration` (no behavior change). A new thin `_fill_duration` dispatches based on `self.target_cut_duration`:

```python
def _fill_duration(self, segment, scored, ...) -> SegmentAssets:
    if self.target_cut_duration is None:
        return self._fill_by_duration(segment, scored, ...)  # legacy path, renamed
    return self._fill_by_cut_count(segment, scored, ...)
```

All existing call sites of `_fill_duration` stay unchanged — they now go through the dispatch. The renamed `_fill_by_duration` keeps the current body verbatim.

### `_fill_by_cut_count` (new)

```python
def _fill_by_cut_count(self, segment, scored, ...) -> SegmentAssets:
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
            continue
        anchor = anchor_ts if anchor_ts is not None else clip_dur / 2
        start = max(0.0, min(clip_dur - actual_cut_dur, anchor - actual_cut_dur / 2))
        trim_specs.append(TrimSpec(
            start_sec=start,
            duration_sec=actual_cut_dur,
            anchor_keyframe_ts=anchor_ts,
        ))
        picked.append(asset)
        used.add(asset.id)
        if len(picked) >= cuts_needed:
            break

    # Fallback: no candidates long enough for this cut length
    if not picked:
        logger.warning(
            "No assets long enough for cut length %.2fs, falling back to legacy fill",
            actual_cut_dur,
        )
        return self._fill_by_duration(segment, scored, ...)

    # Scores are computed from the full-clip keyframes, same as the legacy path.
    # Rationale: the trim is anchored on the best-matching keyframe, so the
    # kept portion is already the "best-scoring frame ± half cut length" —
    # no need to re-score the trimmed window.
    content_scores, style_scores = _compute_segment_scores(
        picked, query_embeddings, style_anchor, keyframes_map
    )
    alternatives, alt_content, alt_style = _build_alternatives(
        scored, picked_ids={a.id for a in picked},
        query_embeddings=query_embeddings,
        style_anchor=style_anchor,
        keyframes_map=keyframes_map,
    )
    return SegmentAssets(
        segment=segment,
        assets=picked,
        total_duration=actual_cut_dur * len(picked),
        needs_trimming=False,
        clip_trim_specs=trim_specs,
        avg_content_score=_mean(content_scores),
        avg_style_score=_mean(style_scores),
        per_asset_content_scores=content_scores,
        per_asset_style_scores=style_scores,
        alternatives=alternatives,
        per_alternative_content_scores=alt_content,
        per_alternative_style_scores=alt_style,
    )
```

`_compute_segment_scores` and `_build_alternatives` are extracted helpers refactored out of the existing `_fill_by_duration` body so both fill strategies share them (DRY). This refactor is part of the implementation plan.

**Properties:**
- `sum(spec.duration_sec) == segment.target_duration` exactly (no rounding drift)
- Trim is centered on the actual matched keyframe — the "best frame" stays in the cut
- Boundary clamps prevent start<0 or start+duration>clip_dur
- Fallback path ensures the pipeline never crashes on short-clip libraries
- Scores are computed from the full clip's keyframes (same as legacy), so scores remain comparable across fill strategies

## Stage2 changes

### `_prepare_clips` (`src/pipeline/stage2.py`)

New branch at the top of the per-segment loop, before the existing `needs_trimming` logic:

```python
if any(spec is not None for spec in sa.clip_trim_specs):
    for asset, spec in zip(sa.assets, sa.clip_trim_specs):
        if spec is None:
            # mixed: clip in this segment has no trim_spec → play full
            clip_path = Path(asset.file_path)
            if not clip_path.exists():
                raise FileNotFoundError(f"Clip missing: {clip_path}")
            all_clips.append(clip_path)
            continue
        clip_path = Path(asset.file_path)
        if not clip_path.exists():
            raise FileNotFoundError(f"Clip missing: {clip_path} (asset {asset.id})")

        # Micro-optimization: skip trimming when spec ≈ full clip
        if (spec.start_sec < 0.05
                and abs(spec.duration_sec - (asset.duration_seconds or 0)) < 0.05):
            all_clips.append(clip_path)
            continue

        trimmed_path = temp_dir / f"cut_s{seg_idx}c{len(all_clips)}_{clip_path.name}"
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
            raise RuntimeError(f"ffmpeg cut_rhythm trim failed for {clip_path}: {result.stderr}")
        all_clips.append(trimmed_path)
    continue  # skip legacy needs_trimming branch for this segment
```

**Important details:**
- `-ss` **before** `-i` → fast input seek
- Re-encode (not `-c copy`) → frame-accurate trim (stream copy snaps to source keyframes, which would mangle sub-second cuts)
- `-preset ultrafast` + `-pix_fmt yuv420p` → matches the existing `_trim_clip_to_duration` pattern in `pipeline_runner.py`; fast and stream-compatible
- Existing `needs_trimming` branch is untouched; segments without `trim_specs` use the legacy path

## Prompt changes

### `prompts/brief_processor_v3.md`

Change the `visual_search_queries` bullet:

**Before:**
> visual_search_queries: 2-3 per segment. Keep queries SHORT (3-6 words) — they match against video frame embeddings via SigLIP, which works best with concise noun phrases, not sentences. [...]

**After:**
> visual_search_queries: **4-8 per segment** (more for longer segments, fewer for short hooks/CTAs). Each query should describe a *different* moment or angle the segment could show — variety matters because the asset selector may pick multiple clips per segment to create rapid cuts. Keep queries SHORT (3-6 words). Examples for a "body" segment about outfit discovery: `["woman holding phone", "hands scrolling outfit grid", "mirror selfie casual outfit", "flat-lay coat jeans boots", "smiling woman trying clothes"]`. NOT: 4 variations of the same shot.

### `prompts/brief_processor.md`

Mirror the same change (v1 prompt is still used for non-v3 TTS models).

### `brief_processor.py::_parse_response`

Loosen the warning threshold:

```python
if not 2 <= len(queries) <= 10:
    logger.warning("Segment %d has %d visual_search_queries (expected 2-10)", ...)
```

Additive: 2-3 still passes.

## CLI / UI

### CLI (`src/cli.py`)

New flag on `generate`:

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

`cmd_generate` passes `args.cut_rhythm` into `CreativeBrief(target_cut_duration=...)` and into `AssetSelector(target_cut_duration=...)`.

### Streamlit UI (`src/ui/views/generate.py`)

New control in the generate form (near other pacing/style controls):

```python
cut_rhythm_enabled = st.checkbox(
    "Fast-cut mode (UGC style)",
    value=False,
    help="Override default clip playback to cut every N seconds.",
)
if cut_rhythm_enabled:
    cut_rhythm = st.slider(
        "Seconds per cut", min_value=0.3, max_value=5.0, value=1.0, step=0.1,
    )
else:
    cut_rhythm = None
```

Wired into the `CreativeBrief` construction where other params go.

### Pipeline wiring (`src/pipeline/stage2.py::Stage2Pipeline.render`)

Calls `self.asset_selector.select(..., target_cut_duration=brief.target_cut_duration)` using the new `.select()` override parameter. No new selector instance needed per call.

## Testing plan

### Unit — `tests/test_asset_selector.py`

1. `test_fill_by_cut_count_basic` — 6s segment, cut_rhythm=1.0, 10 candidates ≥1s → 6 clips, each `TrimSpec.duration_sec == 1.0`.
2. `test_fill_by_cut_count_exact_duration` — `sum(spec.duration_sec) == segment.target_duration`.
3. `test_trim_spec_anchored_on_keyframe` — asset 3s, anchor at t=2.0, cut=1.0 → `start_sec ≈ 1.5`. Edge: anchor=0.2 → `start_sec = 0.0` (clamped).
4. `test_fill_by_cut_count_skips_short_clips` — mix of clips, too-short ones skipped, no crash.
5. `test_fill_by_cut_count_fallback_when_no_valid_candidates` — all clips too short → fallback to `_fill_by_duration`, warning logged.
6. `test_cut_duration_none_preserves_legacy_behavior` — selector with `target_cut_duration=None` produces output structurally identical to pre-change snapshot.
7. `test_oversample_limit_scales_with_cuts_needed` — mock DB, assert `search_by_content` called with `limit >= cuts_needed * candidates_per_query`.
8. `test_cut_duration_validation` — `CreativeBrief(target_cut_duration=0.1)` raises; `5.5` raises; `None` and `1.0` pass.

### Unit — `tests/test_database.py`

9. `test_keyframe_content_score_with_match_returns_anchor` — 3 keyframes at t=0.5, 1.5, 2.5, best match on #2 → returns `(score, 1.5)`.
10. `test_keyframe_content_score_with_match_no_keyframes` — fallback used → returns `(score, None)`.
11. `test_legacy_keyframe_content_score_unchanged` — wrapper still returns just the float.

### Unit — `tests/test_brief_processor.py`

12. `test_visual_search_queries_up_to_10_accepted` — 8 queries passes without warning.
13. `test_creative_brief_target_cut_duration_field` — constructs and reads back.

### Integration — `tests/test_stage2.py`

14. `test_stage2_cut_rhythm_end_to_end` — mocked LLM/TTS/selector, brief with cut_rhythm=1.0 → `RenderBrief` has N clips where `N ≈ voiceover_duration / 1.0`.
15. `test_stage2_cut_rhythm_trim_specs_honored` — patch `subprocess.run`, assert each ffmpeg call has `-ss <value>` matching a `TrimSpec.start_sec`.

### Manual

16. Amazon UGC test case: `docker compose run --rm cli python -m src.cli generate ... --cut-rhythm 1.0`. Verify total duration matches VO, scene count ≈ duration/1.0, visual content still coherent, no broken frames.

### Regression

17. Existing end-to-end generate test (no `--cut-rhythm`) produces identical output to pre-change baseline.

## Rollout

1. Land behind the opt-in flag. No default change. No migration.
2. Run the Amazon UGC manual test at `--cut-rhythm 1.0` and `--cut-rhythm 0.8`; eyeball the output.
3. If quality is good, document the flag in `README.md` / `ARCHITECTURE.md` and update CLI help examples.
4. Optionally expose cut rhythm presets in the UI ("calm / normal / fast / UGC-punch") as a future follow-up.

## Risks & mitigations

- **Re-encoding cost**: each trim re-encodes a short clip. At 1s × ~30 clips = 30 re-encodes per video. `-preset fast` keeps this under ~10s total; acceptable. If this becomes slow, can parallelize with `multiprocessing`.
- **Low-diversity candidate pools**: small libraries may run out of distinct clips long enough for the target cut length. Fallback to legacy fill + warning log ensures no crash; this is a library-size problem, not a pipeline problem.
- **Content score regression**: trimming to 1s around a single keyframe may lose context that helped the overall clip score. Acceptable for v1 — the score is computed on the full clip and the chosen portion is centered on the best-matching frame, so the scored relevance is preserved as closely as possible.
- **Stream-copy vs re-encode drift**: if anyone later "optimizes" the ffmpeg command to `-c copy`, the trims will silently snap to source keyframes and break pacing. Mitigation: comment in the code explaining why re-encoding is required.
