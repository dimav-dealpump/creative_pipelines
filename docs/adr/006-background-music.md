# ADR-006: Background Music

**Status:** Accepted

**Date:** 2026-03-31

**Context:** Videos lacked background music — a common element in ad creatives that fills silence gaps and adds emotional tone. The existing audio pipeline had three layers (voiceover, transition SFX, clip audio) but no music track.

**Decision:**

1. Add background music as a 4th audio layer, mixed in a dedicated pre-processing step between voiceover generation and the existing audio mix.
2. New `BackgroundMusicMixer` module (`src/ffmpeg/music_mixer.py`) handles ducking, looping, volume scaling, and fade in/out via ffmpeg filters (`sidechaincompress`, `afade`, `atrim`, `volume`, `amix`).
3. The mixer outputs a single combined audio file (voiceover + ducked music) that replaces the plain voiceover in the existing pipeline flow — `composer.mix_audio()` and `_mix_audio_with_existing()` remain unchanged.
4. Music files live in `assets/music/` (flat directory, filesystem glob). No database integration.
5. `CreativeBrief` and `RenderBrief` gain 8 fields: `background_music_path`, `music_volume` (default 0.2), `music_fade_in`/`music_fade_out` (default 2.0s), `music_loop` (default True), `music_duck` (default True), `music_trim_start` (default 0.0), `music_trim_end` (default None = end of track).
6. UI exposes track selection (None/Random/specific), volume slider, ducking checkbox, loop checkbox, fade slider, and a trim range slider (select start/end portion of a track) in Step 1 of the wizard.

**Consequences:**

- Videos can include background music with automatic voiceover ducking.
- The default-first workflow is preserved — no music unless the user selects a track.
- Existing audio pipeline code (composer, audio_mixer) required no changes.
- Ducking uses ffmpeg `sidechaincompress` — the voiceover signal triggers volume reduction on the music track.
- The extra mixing step adds ~2-3 seconds to render time for a 30s video.
- Music trim uses `-ss`/`-t` input flags for region extraction. When looping a trimmed sub-region, the `aloop` filter is used instead of `-stream_loop` (which is incompatible with `-t`).
- Future extension to per-segment music requires changing `background_music_path` from `Path | None` to `list[Path] | None`.
