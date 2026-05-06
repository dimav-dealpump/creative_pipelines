# Sub-spec 03 — Silence trim + SRT re-time (R2)

**Status:** implemented 2026-05-04

**Parent:** `00-architecture.md`
**Module:** `src/smm/source_prep/silence_trim.py`
**Roadmap reference:** R2 in `docs/color_combos_ffmpeg_pipeline.md`.

## Goal

Cut dead air between phrases in the HeyGen source so the reel feels TikTok-tight. Re-time the SRT cues to match the trimmed timeline.

## Public API

```python
# src/smm/source_prep/silence_trim.py

def trim_silence(
    src_video: Path,
    src_srt: Path,
    out_video: Path,
    out_srt: Path,
    *,
    threshold_db: float = -30.0,
    min_silence_s: float = 0.4,
    max_remove_ratio: float = 0.5,
    audio_speedup: float = 1.0,
) -> TrimResult:
    """Cut silence regions from src_video; re-time SRT cues.

    audio_speedup: post-trim atempo multiplier (FB2, 2026-05-06). Range
    [1.0, 2.0]; 1.0 = no change. When > 1.0, ffmpeg's atempo filter speeds
    the audio chain only (video stream untouched), and SRT cue timestamps
    compress by 1/audio_speedup so cue ranges still align with the trimmed
    audio. Slowdown (<1.0) and >2.0 (atempo's per-pass ceiling) raise
    TrimError. Use this when HeyGen's `speed` field is ignored (e.g.
    avatar_iv engines).

    Raises:
        TrimError: ffmpeg failure, SRT misalignment, or audio_speedup outside [1.0, 2.0].
    """

@dataclass(frozen=True)
class TrimResult:
    out_video: Path
    out_srt: Path
    removed_total_s: float
    speech_regions: list[tuple[float, float]]   # [(start, end), ...] in original timeline
    new_duration_s: float
    dropped_cue_indices: list[int]              # 1-based; cues that fell entirely in silence
```

## Approach

**Pre-cut + re-time** (option (a) from the roadmap).

1. **Detect silence.** `ffmpeg -i <src> -af silencedetect=n={threshold_db}dB:d={min_silence_s} -f null -` writes start/end timestamps to stderr. Parse with regex.
2. **Build speech regions.** Inverse of silence regions clipped to `[0, duration]`.
3. **Concat speech regions.** ffmpeg `select` + `aselect` filters with concat:
   ```
   ffmpeg -i <src> -filter_complex \
     "select='between(t,a1,b1)+between(t,a2,b2)+...',setpts=N/FRAME_RATE/TB,
      aselect='between(t,a1,b1)+between(t,a2,b2)+...',asetpts=N/SR/TB" \
     -c:v libx264 -c:a aac <out>
   ```
4. **Re-time SRT.** For each cue:
   - Find which speech region(s) it overlaps.
   - New start = original start − cumulative_silence_before(original_start).
   - New end = same formula. Cues partially overlapping silence are silently clipped to the nearest speech-region boundary; cues entirely inside silence are dropped and reported in `TrimResult.dropped_cue_indices`. Surviving cues keep their original 1-based indices (the extractor's `cue_range` contract requires stable indexing).
5. Write retimed SRT.

## Why pre-cut over inline `select`

- Cleaner pipeline boundary: downstream stages see one trimmed video, no special timing logic.
- Easier to debug: you can play `trimmed.mp4` and confirm pacing visually.
- SRT re-timing is mechanical: `offset_after_cut = offset_before_cut − cumulative_silence_before_cut`.

## Defaults and tuning

- `threshold_db = -30`: typical default; HeyGen audio has very faint room tone. Verify on a real sample.
- `min_silence_s = 0.4`: trims breaths and inter-phrase pauses but keeps natural sentence-end beats.
- **Open:** keep 100 ms of trailing silence at segment boundaries for breath? **Default v1: no — trim aggressively.** Add `keep_tail_ms` flag if it sounds clipped.

## Tests

```
tests/test_silence_trim.py
  - test_silencedetect_parser                   # canned ffmpeg stderr → regions
  - test_speech_region_inversion
  - test_srt_retime_simple                      # cues fully outside silence
  - test_srt_retime_cue_overlapping_silence_warns
  - test_trim_preserves_audio_video_sync        # integration with fixture
```

Integration test uses a 10s fixture mp4 with a known 1s silence at t=4s; asserts output is 9s and SRT cue timestamps shift correctly.

## Failure surface

| Failure | Behavior |
|---|---|
| `silencedetect` finds no silence | No-op: copy input → output, log info |
| `silencedetect` removes >50% of duration | Raise `TrimError` (sanity check; threshold likely wrong; override via `max_remove_ratio`) |
| ffmpeg concat fails | Raise with stderr |
| SRT cue lands entirely inside silence region | Drop the cue (recorded in `TrimResult.dropped_cue_indices`) |
| SRT cue partially overlaps silence | Clip the cue to the speech region. Surviving cues keep original 1-based indices (extractor's `cue_range` contract) |
| `src_video` has no audio stream | Raise `TrimError` (probed up-front) |
| `src_video` or `src_srt` does not exist | Raise `TrimError` |

## Module layout

- `src/smm/source_prep/silence_trim.py` — `trim_silence`, `TrimResult`, `TrimError`,
  `parse_silencedetect_stderr`, `invert_to_speech_regions`, `retime_cues`, plus
  private subprocess wrappers `_probe_duration_s`, `_probe_has_audio`,
  `_run_silencedetect`, `_build_filter_complex`, `_run_trim_concat`.
- `src/smm/heygen/srt.py` — adds `write_srt(cues, path)` (atomic, .tmp+rename, OSError-cleanup).
- `src/smm/source_prep/__init__.py` — re-exports `TrimError`, `TrimResult`, `trim_silence` next to existing matte symbols.
- `tests/test_smm_silence_trim.py` — 42 unit tests (subprocess mocked).
- `tests/integration/test_smm_silence_trim_real.py` — gated `RUN_FFMPEG=1` smoke (lavfi-generated 10s fixture).
