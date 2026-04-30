# Sub-spec 03 — Silence trim + SRT re-time (R2)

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
) -> TrimResult:
    """Cut silence regions from src_video; re-time SRT cues.

    Raises:
        TrimError: ffmpeg failure or SRT misalignment.
    """

@dataclass
class TrimResult:
    removed_total_s: float
    speech_regions: list[tuple[float, float]]   # [(start, end), ...] in original timeline
    new_duration_s: float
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
   - New end = same formula. If the cue spanned a silence region (rare for HeyGen), split or shrink — log a warning.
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
| `silencedetect` removes >50% of duration | Raise `TrimError` (sanity check; threshold likely wrong) |
| ffmpeg concat fails | Raise with stderr |
| SRT cue lands entirely inside silence region | Drop the cue, log warning |
