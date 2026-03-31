# Background Music — Design Spec

## Goal

Add background music as a 4th audio layer in the video pipeline, with automatic voiceover ducking, looping, fade in/out, and configurable volume.

## Architecture

Background music is mixed with the voiceover in a dedicated pre-processing step **before** the existing audio mix. A new `BackgroundMusicMixer` module (`src/ffmpeg/music_mixer.py`) takes voiceover + music file, applies ducking/looping/fading, and outputs a single combined audio file. The rest of the pipeline sees this combined file as a drop-in replacement for the plain voiceover — no changes to `composer.mix_audio()` or `_mix_audio_with_existing()`.

Music files live in `assets/music/` (flat directory of MP3s, filesystem glob, no database integration).

## Data Model

### CreativeBrief (user-facing input)

New fields:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `background_music_path` | `Path \| None` | `None` | Selected music file path, or None for no music |
| `music_volume` | `float` | `0.2` | Volume relative to voiceover (0.0–1.0) |
| `music_fade_in` | `float` | `2.0` | Fade-in duration in seconds |
| `music_fade_out` | `float` | `2.0` | Fade-out duration in seconds |
| `music_loop` | `bool` | `True` | Loop music if shorter than video; if False, fade out when track ends |
| `music_duck` | `bool` | `True` | Auto-lower music volume when voiceover is playing |

### RenderBrief (internal render contract)

Same fields as above — passed through from CreativeBrief.

## New Module: `src/ffmpeg/music_mixer.py`

### `BackgroundMusicMixer`

Single public method:

```python
def mix_music_with_voiceover(
    self,
    voiceover: Path,
    music: Path,
    output: Path,
    volume: float = 0.2,
    duck: bool = True,
    loop: bool = True,
    fade_in: float = 2.0,
    fade_out: float = 2.0,
) -> Path:
```

### ffmpeg filter chain

1. **Loop/trim:** If `loop=True` and music is shorter than voiceover, use `-stream_loop -1` and trim to voiceover length with `atrim`. If `loop=False`, music plays once and the rest is silence.
2. **Volume:** `volume={volume}` filter scales music amplitude.
3. **Ducking:** If `duck=True`, `sidechaincompress` on the music track with voiceover as sidechain input. Parameters: `threshold=0.02, ratio=6, attack=200ms, release=1000ms`.
4. **Fade in/out:** `afade=t=in:d={fade_in}` at start, `afade=t=out:st={total_dur - fade_out}:d={fade_out}` at end.
5. **Mix:** `amix=inputs=2:duration=longest` to combine voiceover + processed music.

Output: MP3, 44100 Hz.

### Music discovery

```python
def discover_music(music_dir: Path = Path("assets/music")) -> list[Path]:
    """Return sorted list of .mp3 files in the music directory."""
```

Returns empty list if directory doesn't exist or is empty.

## Pipeline Integration

### Stage1Pipeline.render() — new step between voiceover and mix_audio

```
compose → transition audio → voiceover → **mix music** → mix audio → captions → burn subtitles
```

- If `brief.background_music_path` is not None: call `BackgroundMusicMixer.mix_music_with_voiceover()`, producing `_tmp_music_mixed.mp3`.
- Pass combined file (instead of raw voiceover) to `mix_audio` / `_mix_audio_with_existing`.
- If no music: unchanged flow — raw voiceover goes to mix.
- `_tmp_music_mixed.mp3` added to temp file cleanup list.

### Stage2Pipeline and PipelineRunner

Pass music fields from CreativeBrief through to RenderBrief. No mixing logic — just forwarding config.

## UI Changes (Step 1 of Wizard)

Music controls in Step 1, below transition settings:

```
── Background Music ──────────────────
Track:    [None | Random | track1 | track2 | ...]
Volume:   [slider 0-100%] (default 20%)
Ducking:  [checkbox] ✓ (default on)
Loop:     [checkbox] ✓ (default on)
Fade:     [slider 0-5s] (default 2s, applies to both in and out)
```

- "None" selected: volume/ducking/loop/fade controls hidden.
- Specific track selected: `st.audio()` preview player shown.
- "Random": no preview, track chosen at render time via `random.choice(discover_music())`.
- All values persisted in `_save_step1_form()` and read by `_build_brief()`.
- Single fade slider maps to both `music_fade_in` and `music_fade_out` (model supports separate values for future use).

## CLI Changes

New arguments:

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--background-music` | PATH or "random" | None | Music file path, or "random" to pick from `assets/music/` |
| `--music-volume` | float | 0.2 | Volume 0.0–1.0 |
| `--music-no-duck` | flag | False | Disable voiceover ducking |
| `--music-no-loop` | flag | False | Disable looping |
| `--music-fade` | float | 2.0 | Fade in/out duration (seconds) |

When `--background-music random`, CLI calls `discover_music()` and picks randomly.

## Testing

### Unit tests

**`tests/test_music_mixer.py`:**
- Music shorter than voiceover + loop=True → output matches voiceover duration
- Music longer than voiceover → trimmed to voiceover duration
- loop=False → music plays once
- Fade in/out applied (amplitude check on first/last samples)
- Volume scaling
- Ducking reduces music amplitude during voiceover vs silence gaps

**`tests/test_music_discovery.py`:**
- Empty directory → empty list
- Mixed file types → only .mp3 returned, sorted
- Missing directory → empty list

### Integration tests

- `tests/test_stage1.py` — RenderBrief with `background_music_path` triggers music mixing step
- `tests/test_pipeline_runner.py` — music fields pass through CreativeBrief → RenderBrief
- `tests/test_brief_processor.py` — new CreativeBrief fields have correct defaults

### No UI tests

Consistent with current project approach.

## Documentation

- **ADR-006** (`docs/adr/006-background-music.md`): decision record for background music as 4th audio layer
- **ARCHITECTURE.md**: update pipeline flow (12 steps), add `music_mixer.py` module, update field docs, CLI args

## Future Extensions (not in scope)

- Per-segment music selection (model has `background_music_path` singular, could become a list)
- Music tagging/mood matching in asset database
- AI-generated background music
- Separate fade-in/fade-out controls in UI
