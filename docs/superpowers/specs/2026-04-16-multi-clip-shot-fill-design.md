# Multi-Clip Shot Fill — Design Spec

**Date:** 2026-04-16
**Status:** Accepted
**Problem:** In aligned mode, voiceover often exceeds selected video duration. The pipeline silently clamps clip trim to available duration (`stage2.py:245-246`), creating gaps filled only by freeze-framing the last frame (`composer.py:262-282`). No additional clips are ever selected.

## Root Cause

`_select_for_shot_plan()` (`asset_selector.py:409-480`) assigns exactly **one clip per shot**. When a clip is shorter than the shot's duration:

1. `TrimSpec.duration_sec` is set to `shot.duration` regardless of clip length (line 456)
2. `stage2._prepare_clips()` silently clamps: `if target_dur > full_dur: target_dur = full_dur` (line 245)
3. The gap propagates to the final composition where `tpad` freeze-frames the last frame

This happens at **both** shot level (clip shorter than shot) and segment level (cumulative shortfall across shots).

## Solution: Multi-Clip Shots

Allow `_select_for_shot_plan()` to pick **multiple clips per shot** when one clip can't fill the duration. The fill loop picks clips from the same scored candidate pool until the shot duration is covered.

### Algorithm

For each shot in a segment:

```
remaining = shot.duration
candidates = fetch_and_score(shot.visual_queries)  # same as today
primary = pick_best_unused(candidates)
create TrimSpec(usable = min(primary.duration, remaining))
remaining -= usable

while remaining >= MIN_FILL_DURATION (0.3s):
    filler = pick_next_best_unused(candidates)
    if filler is None:
        log warning, break  # let tpad handle residual
    usable = min(filler.duration, remaining)
    create TrimSpec(usable)
    remaining -= usable

if 0 < remaining < MIN_FILL_DURATION:
    absorb into last TrimSpec  # tpad handles sub-0.3s residual
```

### Constants

- `MIN_FILL_DURATION = 0.3` — below this, not worth selecting another clip; tpad handles it

### Data Structure Impact

No new dataclasses. Existing parallel lists expand naturally:

| Field | Current (1 clip/shot) | New (N clips/shot) |
|-------|----------------------|-------------------|
| `assets` | 1 entry per shot | 1+ entries per shot |
| `clip_trim_specs` | 1 TrimSpec per shot | 1+ TrimSpecs per shot |
| `shots` | 1 Shot per clip | Same Shot repeated for each clip in that shot |
| `per_asset_content_scores` | 1 score per shot | 1 score per clip |
| `per_asset_style_scores` | 1 score per shot | 1 score per clip |
| `alternatives` | 5 alts per shot | 5 alts for primary, `[]` for fills |
| `per_asset_judge_scores` | 1 score per shot | 1 score for primary only |

### Method Signature Change

`_select_for_shot()` currently returns a single tuple:
```python
(asset, content_score, style_score, anchor_ts, judge_score, alts, alt_cs, alt_ss)
```

New return: **list of tuples**, one per clip filling the shot:
```python
list[(asset, content_score, style_score, anchor_ts, trim_spec, alts, alt_cs, alt_ss)]
```

- `trim_spec` is now computed inside `_select_for_shot()` (moved from `_select_for_shot_plan()`)
- `judge_score` is only set on the primary (first) entry; `None` for fills
- `alts/alt_cs/alt_ss` are populated for primary, empty for fills

### Vision Judge

Runs on the **primary clip only** (first pick). Fill clips use the same visual queries and are drawn from the same scored pool, so the judge's ranking already informed the ordering. Running it on fills would add latency and cost with minimal quality gain.

### Candidate Pool Reuse

Within one shot, the scored candidate list from the initial fetch is reused for fill picks. No additional DB queries or embedding calls. Each fill pick just takes the next-best unused candidate from the already-scored list.

### Cross-Shot Deduplication

The `already_used` set grows as clips are consumed (including fills). A fill clip in shot 1 won't be reused in shot 2. This is existing behavior, unchanged.

### Downstream: No Changes Required

- **`stage2._prepare_clips()`** — iterates `zip(sa.assets, sa.clip_trim_specs)`. More entries means more iterations. The silent clamping at line 245 becomes a true safety net (should rarely trigger now) rather than the primary gap handler.
- **`composer.py`** — concatenates whatever clips it receives. No change.
- **UI Step 3** — clips appear in segment list. Fill clips are additional entries. Users can swap/replace as usual.

### Edge Cases

1. **No fill needed** (clip >= shot duration): Single clip, trimmed. Identical to current behavior.
2. **Pool exhausted**: Log warning, remaining gap handled by tpad. Strictly better than today.
3. **Very short remaining** (< 0.3s): Absorbed into last TrimSpec or left for tpad.
4. **All candidates shorter than MIN_FILL**: Each candidate contributes what it can; multiple tiny clips accumulate.

## Testing

### Unit Tests
1. Shot 4s, only 2s clips → picks 2 clips, TrimSpecs sum to 4s
2. Shot 2s, clip 3s → single clip trimmed to 2s (regression)
3. Shot 3s, clips 2s + 0.8s → picks both, 0.2s residual absorbed
4. Shot 5s, one 2s clip in pool → picks it, warning logged, 3s for tpad
5. Multi-shot segment → `shots` list has correct repeated Shot objects, all parallel arrays aligned

### Integration Test
End-to-end aligned pipeline with known long VO + short clips → final video duration matches VO without freeze-frame.

## Files to Modify

| File | Change |
|------|--------|
| `src/pipeline/asset_selector.py` | `_select_for_shot()` returns multi-clip list; `_select_for_shot_plan()` unpacks fills into parallel arrays |
| `tests/pipeline/test_asset_selector.py` | New tests for multi-clip fill scenarios |

## Files Unchanged (Verified)

- `src/pipeline/stage2.py` — iterates parallel lists, handles any count
- `src/ffmpeg/composer.py` — concatenates clips, no shot awareness
- `src/pipeline/shot_planner.py` — shot planning is upstream, unaffected
- `src/ui/views/` — clips render from parallel lists, more clips just means more rows
