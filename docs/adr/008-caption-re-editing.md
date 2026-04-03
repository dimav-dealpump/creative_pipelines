# ADR-008: Post-generation caption re-editing via intermediate storage

## Status

Accepted

## Date

2026-04-03

## Context

After a video is fully rendered, the only way to change caption style (font, color, size, position) was to re-render the entire pipeline — including composition, TTS generation, and audio mixing. This wasted significant time when the user only wanted to tweak how captions look.

The pipeline already burns captions as the final step (a separate FFmpeg re-encode pass), meaning the pre-caption video is a natural intermediate that can be preserved.

## Decision

Save the pre-caption video (`_tmp_mixed.mp4`) and word timestamps to `output/.intermediates/<render_id>/` during the initial render, between the `mix_audio` and `burn_subtitles` steps. A new `Stage1Pipeline.reburn_captions()` method loads the intermediate, regenerates the ASS subtitle file with a new `CaptionStyle`, and burns it — skipping composition, TTS, and audio mixing entirely.

Intermediates are cleaned up via two mechanisms:
- **Eager:** On Approve, Reject, or Start New in the UI
- **TTL sweep:** `cleanup_stale_intermediates(max_age_hours=6)` runs at app startup and before each new render, deleting orphaned intermediates

The intermediate is saved *before* `burn_subtitles` so that a failed initial burn can still be retried via the re-edit path.

## Consequences

**Positive:**
- Caption style changes take ~10-15% of full render time (only ASS generation + one FFmpeg re-encode)
- No changes to the TTS, composition, or audio mixing pipeline
- Existing tests continue to pass — the feature is additive
- The intermediate storage module (`src/pipeline/intermediates.py`) is self-contained and reusable

**Negative:**
- Disk usage: each intermediate stores a full copy of the pre-caption video (~50-200MB depending on duration). Mitigated by 6-hour TTL and eager cleanup.
- The `output/.intermediates/` directory is a new convention that tools scanning `output/` must be aware of
- Caption text editing (changing words, not just style) is not supported — would require modifying word timestamps, which is out of scope
