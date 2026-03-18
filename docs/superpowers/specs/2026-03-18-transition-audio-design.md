# Transition Audio Design

**Status:** Approved (2026-03-18)

## Summary

Add three audio layers to the video composition pipeline:

1. **Transition SFX** — pre-made sound effects (whoosh, swoosh, impact) positioned at transition timestamps.
2. **SFX trimming & time-stretching** — auto-detect active audio in SFX files, trim silence, stretch/compress to match transition duration within 0.5x–2.0x tolerance.
3. **Clip audio crossfade** — optionally preserve original clip audio and crossfade across transitions (off by default).

All three layers are handled by a new `AudioMixer` class in `src/ffmpeg/audio_mixer.py`, integrated as a pipeline step between clip composition and voiceover mixing.

## AudioMixer Module

**File:** `src/ffmpeg/audio_mixer.py`

**Class:** `AudioMixer`

### Public method

```python
def mix_transition_audio(
    self,
    video: Path,                          # composed video (currently silent)
    clip_paths: list[Path],               # original clips (for extracting audio)
    transitions: list[TransitionEffect],  # transition specs
    clip_durations: list[float],          # duration of each normalized clip
    output: Path,                         # output video with transition audio
    sfx_paths: list[Path] | None = None,  # SFX files (1 or N)
    keep_clip_audio: bool = False,        # enable clip audio crossfade
) -> None
```

Produces a video file with transition audio baked in. If both `sfx_paths` is None and `keep_clip_audio` is False, this method should not be called (the pipeline skips it).

### Internal helpers

- `_trim_silence(sfx_path: Path, output: Path) -> Path` — runs ffmpeg `silenceremove` filter, returns path to trimmed file.
- `_time_stretch(audio_path: Path, target_duration: float, output: Path) -> Path | None` — runs `atempo` filter. Returns None (with warning) if ratio is outside 0.5x–2.0x.
- `_get_audio_duration(path: Path) -> float` — ffprobe helper, returns duration in seconds.
- `_build_sfx_track(prepared_sfx: list[Path | None], offsets: list[float], total_duration: float, output: Path) -> Path` — positions each SFX at its offset using `adelay` + `amix`, produces a single SFX audio track.
- `_build_clip_audio_track(clip_paths: list[Path], clip_durations: list[float], transitions: list[TransitionEffect], output: Path) -> Path` — extracts audio from clips, crossfades adjacent pairs with `acrossfade`, produces a continuous clip audio track.
- `_calculate_offsets(clip_durations: list[float], transitions: list[TransitionEffect]) -> list[float]` — computes transition timestamps using the same accumulation loop as `composer.py:_compose_with_transitions()`: for each pair, `current_duration += clip_durations[i+1] - trans.duration` for real transitions, `current_duration += clip_durations[i+1]` for `TransitionType.NONE`. The offset for each transition is `current_duration` before adding the next clip. Must replicate the composer's exact logic to ensure SFX align with visual transitions.

### SFX file expansion

- 1 SFX file provided → duplicated for all transitions.
- N SFX files provided → N must equal `len(transitions)`. Raises `ValueError` if mismatch. (CLI validates against `len(clips) - 1`; AudioMixer validates against its own `transitions` list length — these are equal when the pipeline broadcasts correctly.)

## SFX Processing Pipeline

### Step 1: Trim silence (`silenceremove` filter)

```bash
ffmpeg -i whoosh.mp3 -af "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-40dB:stop_periods=-1:stop_duration=0.05:stop_threshold=-40dB" trimmed.mp3
```

- `start_periods=1` — remove one leading silence segment (ffmpeg default is 0/disabled, so this must be explicit).
- `start_duration=0.05` / `stop_duration=0.05` — silence must be at least 50ms to count.
- `start_threshold=-40dB` / `stop_threshold=-40dB` — amplitude threshold for silence detection.
- `stop_periods=-1` — remove all trailing silence segments.
- These values are module-level constants with code comments explaining the choices.

**Note:** We use ffmpeg's built-in `silenceremove` filter rather than Python audio libraries (pydub, librosa) to stay consistent with the project's "subprocess over Python libs" approach (see ADR-001). This keeps dependencies minimal and leverages ffmpeg's battle-tested audio processing.

### Step 2: Time-stretch (`atempo` filter)

```bash
ffmpeg -i trimmed.mp3 -af "atempo=1.5" stretched.mp3
```

- Ratio = `transition_duration / trimmed_sfx_duration`.
- Valid range: 0.5x–2.0x (ffmpeg `atempo` native single-pass range).
- Outside range → print warning to stderr, return None. That transition gets no SFX (silent rather than distorted).
- No chaining of multiple `atempo` filters for extreme ratios — YAGNI, and extreme ratios sound bad regardless.

### Step 3: SFX positioning (`adelay` + `amix`)

```bash
ffmpeg -f lavfi -t <total_duration> -i "anullsrc=r=44100:cl=stereo" \
  -i sfx_0.mp3 -i sfx_1.mp3 \
  -filter_complex "[1]adelay=2500|2500[s0];[2]adelay=5800|5800[s1];[0][s0][s1]amix=inputs=3:duration=first" \
  sfx_track.mp3
```

- `anullsrc` creates a silent base track. The `-t` flag is placed before the `-i` (input-level) to limit only the silent base track's duration, not the SFX inputs.
- Each SFX is delayed to its transition's offset. Conversion: `delay_ms = int(offset_seconds * 1000)`.
- `amix` combines all into one track.
- SFX entries that are None (skipped due to ratio) are excluded from the filter graph.

## Clip Audio Crossfade

When `keep_clip_audio=True`:

1. Extract audio from each original clip.
2. If a clip has no audio track, substitute a silent track of matching duration.
3. Crossfade adjacent pairs using `acrossfade`:

```bash
ffmpeg -i clip0_audio.mp3 -i clip1_audio.mp3 \
  -filter_complex "[0:a][1:a]acrossfade=d=1.0:c1=tri:c2=tri[aout]" \
  -map "[aout]" crossfaded.mp3
```

4. Duration (`d=`) matches the corresponding `TransitionEffect.duration`.
5. Curve: `tri` (triangular) for natural-sounding crossfade.
6. Chained pairwise for N>2 clips — same sequential pattern as xfade in `composer.py:_compose_with_transitions()`. For 3 clips: `[a0][a1]acrossfade=d=T0[ax0]; [ax0][a2]acrossfade=d=T1[aout]`. Each intermediate result feeds into the next crossfade, using labeled streams (`[ax0]`, `[ax1]`, etc.).

**Default: off.** Clip audio is stripped as today. The `--keep-clip-audio` flag enables it.

## Final Audio Assembly

When both SFX track and clip audio track exist, they are combined:

```bash
ffmpeg -i video.mp4 -i sfx_track.mp3 -i clip_audio_track.mp3 \
  -filter_complex "[1][2]amix=inputs=2[aout]" \
  -map 0:v -map "[aout]" -c:v copy output.mp4
```

When only one track exists, it's overlaid directly onto the video with `-c:v copy`.

The pipeline's existing `mix_audio()` then overlays TTS voiceover on top of this result.

## Pipeline Integration

### Changes to `RenderBrief`

Two new optional fields:

```python
sfx_paths: list[Path] | None = None    # transition SFX file(s)
keep_clip_audio: bool = False           # enable clip audio crossfade
```

### Changes to `Stage1Pipeline`

Constructor accepts optional `AudioMixer` (same DI pattern as composer/voiceover/captions).

New render flow:

1. Compose clips → `_tmp_composed.mp4` (silent) — unchanged
2. **Mix transition audio** → `_tmp_with_transition_audio.mp4` — NEW (only if sfx_paths or keep_clip_audio)
3. Generate voiceover → `_tmp_voiceover.mp3` — unchanged
4. Generate captions → `_tmp_captions.ass` — unchanged
5. Mix audio (voiceover onto transition audio track) → `_tmp_mixed.mp4` — unchanged
6. Burn subtitles → final output — unchanged

Step 2 is skipped entirely when `sfx_paths is None and not keep_clip_audio` (backward compatible).

**Transition broadcast:** `RenderBrief.transition` is a single `TransitionEffect | None`. The pipeline broadcasts it to a `list[TransitionEffect]` of length `len(clips) - 1` before passing to `AudioMixer` — the same broadcast that `VideoComposer.compose()` already performs internally.

**Clip durations:** AudioMixer runs ffprobe on each normalized clip to get durations. This keeps the composer's interface unchanged.

**Temp file cleanup:** `_tmp_with_transition_audio.mp4` must be added to the `tmp_files` list in `render()` so it is cleaned up on success.

## CLI Changes

### New flag

```
--keep-clip-audio    Preserve and crossfade original clip audio (default: off)
```

`store_true`, default `False`.

### Modified flag

`--transition-audio` changes from single path to `nargs="+"` (one or more paths).

### Validation

- `--transition-audio` without `--transition` → warning "ignored: no --transition specified", continue.
- `--transition-audio` with 1 file → use for all transitions.
- `--transition-audio` with N files → N must equal `len(clips) - 1`. Error: `"transition audio count (N) must match transition count (M)"`, exit 1.
- `--keep-clip-audio` without `--transition` → warning "ignored: no --transition specified", continue.
- All SFX file paths must exist → error if any missing, exit 1.
- Remove the "not yet implemented" message — it's now implemented.

### RenderBrief mapping

- `--transition-audio` → `sfx_paths` (list of Path)
- `--keep-clip-audio` → `keep_clip_audio` (bool)

## Error Handling

| Scenario | Behavior |
|----------|----------|
| SFX file not found | CLI validation error, exit 1 |
| SFX count mismatch (N != transitions) | `ValueError` from AudioMixer |
| atempo ratio outside 0.5x–2.0x | Warning to stderr, SFX skipped for that transition |
| All SFX skipped due to ratio | Warning, render continues (silent transitions) |
| Clip has no audio track | Silent track substituted |
| ffmpeg filter fails | `RuntimeError` wrapped by pipeline's `_run_step()` |

## File Structure

- Create: `src/ffmpeg/audio_mixer.py` — AudioMixer class, silence/stretch constants, helpers
- Modify: `src/pipeline/stage1.py` — add AudioMixer step, RenderBrief fields
- Modify: `src/cli.py` — `--keep-clip-audio` flag, multi-SFX support, remove "not yet implemented"
- Create: `tests/test_audio_mixer.py` — unit + integration tests

## Tests (`tests/test_audio_mixer.py`)

### Unit tests (no ffmpeg needed)

1. **test_atempo_ratio_in_range** — ratio 0.5–2.0 produces valid output path.
2. **test_atempo_ratio_out_of_range** — ratio outside 0.5–2.0 returns None, prints warning.
3. **test_sfx_expansion_single** — 1 SFX file expanded to N copies for N transitions.
4. **test_sfx_expansion_multi** — N SFX files passed through as-is.
5. **test_sfx_count_mismatch** — N SFX files where N != transition count raises ValueError.
6. **test_offset_calculation** — transition offsets from clip durations match expected values.

### Integration tests (`@requires_ffmpeg`)

7. **test_trim_silence** — SFX with trailing silence → trimmed output is shorter.
8. **test_time_stretch** — 1s SFX stretched to 1.5s → ffprobe confirms ~1.5s duration.
9. **test_sfx_overlay** — 2 transitions with SFX → output has audio at correct timestamps.
10. **test_clip_audio_crossfade** — 3 clips with audio → crossfaded track duration matches expected.
11. **test_full_transition_audio** — SFX + clip audio combined → output has audio, correct duration.

### Changes to existing tests

- `tests/test_stage1.py` — add test for render with `sfx_paths` set (mocked AudioMixer), and test that AudioMixer is NOT called when both sfx_paths is None and keep_clip_audio is False.
- `tests/test_cli.py` — add tests for `--keep-clip-audio` flag, multi-SFX validation, SFX count mismatch error.

## Dependencies

No new dependencies. Pure ffmpeg subprocess calls + ffprobe (already required). Consistent with ADR-001.
