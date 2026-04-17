# ADR-003: Compensate for video/voiceover duration mismatch

**Status:** Accepted

**Date:** 2026-03-27 (updated 2026-03-30)

**Context:** Two issues caused the final phrase of voiceovers to be cut off:

1. **Transition overlap:** Each xfade transition overlaps two clips by `transition_duration` seconds, shortening the composed video. A 20s target with 3 transitions × 0.5s produces an 18.5s video.
2. **TTS duration independence:** ElevenLabs TTS has no duration target — it speaks text at the voice model's natural pace. Per-segment `target_duration` only controls video clip selection. The voiceover may be longer than the composed video, and `-shortest` in `mix_audio` truncated the audio to match the shorter video.

**Decision:** Two-part fix:

1. **Clip overlap compensation** (`stage2.py`, `pipeline_runner.py`): Calculate total transition overlap (`n_transitions × transition_duration`) and distribute it proportionally across segments as extra trim budget in `_prepare_clips()`. Clips are kept slightly longer so the composed video matches the target after xfade overlaps.

2. **Video padding** (`composer.py:mix_audio`, `stage1.py:_mix_audio_with_existing`): When the voiceover audio is longer than the composed video, use ffmpeg `tpad=stop_mode=clone` to freeze the last video frame (+ 0.5s buffer for ffprobe precision). The `-shortest` path is only used when video >= audio. This ensures the full voiceover plays rather than being truncated.

**Consequences:**

- Videos with transitions match the requested duration instead of falling short.
- When voiceover exceeds video duration, the last frame freezes for the remaining seconds — the full voiceover and subtitles play through.
- The 0.5s tpad buffer accounts for ffprobe duration inaccuracies (VBR, container overhead).
- The tpad path requires re-encoding (`libx264 -crf 23`); the non-padded path still uses `-c:v copy`.
- When no transitions are used (`transition=None`), `transition_overlap=0` and clip trimming is unchanged.
- TTS duration is fundamentally independent of segment `target_duration` — if a user changes segment duration on the review step without adjusting the voiceover text, mismatches are expected and handled by tpad.
- With [ADR-005](005-voiceover-driven-duration.md) (voiceover-driven durations), clip selection now targets real voiceover durations, greatly reducing mismatches. tpad remains as a safety net for minor ffprobe precision issues (VBR, container overhead).

## Amendment — 2026-04-16

The `-shortest` flag was removed from `audio_mixer.py:mix_transition_audio()` and `composer.py:mix_audio()`. These call sites had retained the flag as a legacy fallback, but it silently truncated audio when clips were slightly shorter than expected. The tpad freeze-frame mechanism (Decision §2 above) is the authoritative reconciliation path; removing `-shortest` eliminates the competing truncation behavior and prevents frozen-frame artifacts caused by stream length ambiguity.
