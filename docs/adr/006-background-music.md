# ADR-006: Background Music

**Status:** Accepted

**Date:** 2026-03-31

**Context:** Videos lacked background music — a common element in ad creatives that fills silence gaps and adds emotional tone. The existing audio pipeline had three layers (voiceover, transition SFX, clip audio) but no music track.

**Decision:**

1. Add background music as a 4th audio layer, mixed in a dedicated pre-processing step between voiceover generation and the existing audio mix.
2. New `BackgroundMusicMixer` module (`src/ffmpeg/music_mixer.py`) handles ducking, looping, volume scaling, and fade in/out via ffmpeg filters (`sidechaincompress`, `afade`, `atrim`, `volume`, `amix`).
3. The mixer outputs a single combined audio file (voiceover + ducked music) that replaces the plain voiceover in the existing pipeline flow — `composer.mix_audio()` and `_mix_audio_with_existing()` remain unchanged.
4. Music files live in `assets/music/` (flat directory, filesystem glob). No database integration.
5. `CreativeBrief` and `RenderBrief` gain 6 fields: `background_music_path`, `music_volume` (default 0.2), `music_fade_in`/`music_fade_out` (default 2.0s), `music_loop` (default True), `music_duck` (default True).
6. UI exposes track selection (None/Random/specific), volume slider, ducking checkbox, loop checkbox, and fade slider in Step 1 of the wizard.

**Consequences:**

- Videos can include background music with automatic voiceover ducking.
- The default-first workflow is preserved — no music unless the user selects a track.
- Existing audio pipeline code (composer, audio_mixer) required no changes.
- Ducking uses ffmpeg `sidechaincompress` — the voiceover signal triggers volume reduction on the music track.
- The extra mixing step adds ~2-3 seconds to render time for a 30s video.
- Future extension to per-segment music requires changing `background_music_path` from `Path | None` to `list[Path] | None`.
