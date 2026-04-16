# ADR-011: Post-generation music re-editing via extended intermediate storage

## Status

Accepted

## Date

2026-04-16

## Context

After a video is fully rendered, changing the background music (track, volume, ducking, fade) required a complete re-render — composition, TTS, audio mixing, and caption burning. This was wasteful when the user only wanted to swap or tweak the music.

The pipeline already saved a pre-caption intermediate for caption re-editing (ADR-008). However, that intermediate (`_tmp_mixed.mp4`) includes the voiceover+music audio already mixed in, so it cannot be used to change music independently.

## Decision

Extend the intermediate storage to also save:

1. **Pre-audio video** (`pre_audio.mp4`) — the composed video before any voiceover or music is mixed in. This is either `_tmp_composed.mp4` (silent video) or `_tmp_transition_audio.mp4` (video with transition SFX), depending on whether transition audio was applied.

2. **Voiceover audio** (`voiceover.mp3`) — the raw TTS output before music mixing.

Both new files are optional parameters to `save_intermediate()`, maintaining backward compatibility with intermediates saved before this feature.

A new `Stage1Pipeline.remux_music()` method loads the pre-audio video and voiceover from the intermediate, mixes voiceover with new music settings via `BackgroundMusicMixer`, mixes the resulting audio onto the pre-audio video, and re-burns captions with the current style.

The UI exposes this via an "Edit Music" button on Step 4 (Results page) with the same controls as Step 1 (track selection, volume, ducking, loop, fade). "Edit Music" and "Edit Captions" are mutually exclusive — opening one closes the other.

When the user selects "None" as the track, `remux_music` strips music entirely (voiceover-only audio). The button label changes to "Remove Music" in this case.

## Consequences

**Positive:**
- Music changes skip composition and TTS — only audio mixing + caption burning (~20-30% of full render time)
- Backward-compatible: intermediates without the new files gracefully raise `FileNotFoundError` with a descriptive message
- Same UX pattern as caption re-editing — familiar interaction model
- Music settings sync back to session state after apply, so the form pre-fills correctly on subsequent edits

**Negative:**
- Disk usage increases: each intermediate now stores three video/audio files instead of one (~2x-3x storage per intermediate). Mitigated by the same 6-hour TTL and eager cleanup as ADR-008.
- The pre-audio video includes transition SFX (if any) — music re-editing preserves transition audio but cannot modify it independently. This is correct behavior but the naming `pre_audio.mp4` is slightly misleading (it is "pre-voiceover/music", not "pre-all-audio").
- Captions must be re-burned after music re-mux because the intermediate pipeline goes: mix audio → burn subtitles. This adds a small overhead but ensures captions remain correctly embedded.
