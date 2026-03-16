# VideoComposer Design Spec

## Overview

A stateless `VideoComposer` class in `src/ffmpeg/composer.py` that merges multiple video clips into a single video. Clips are first re-encoded to a uniform format (portrait 9:16 for short-form social video), then concatenated using ffmpeg's concat demuxer.

## Public API

```python
class VideoComposer:
    def compose(
        self,
        clips: list[Path],
        output: Path,
        resolution: tuple[int, int] = (1080, 1920),
    ) -> Path:
        """
        Merge clips into a single video at the target resolution.
        Resolution is (width, height) — default is 1080x1920 (portrait/vertical).
        Creates output parent directories if they don't exist.
        Overwrites output file if it already exists.
        Returns the output path.
        """
```

- Stateless: no constructor arguments, no instance state.
- All configuration is passed per-call.
- Single-clip input is valid — the clip is still normalized to the target format.

## Internal Methods

| Method | Purpose |
|--------|---------|
| `_check_ffmpeg()` | Verify ffmpeg is on PATH via `shutil.which`; raise `RuntimeError` if not |
| `_validate_clips(clips)` | Check list is non-empty and all paths exist |
| `_probe_has_audio(clip)` | Use ffprobe to check if clip has an audio stream |
| `_normalize_clip(clip, target_dir, index, resolution)` | Re-encode one clip to uniform format |
| `_concat(normalized_clips, output)` | Write concat.txt and run concat demuxer |

## ffmpeg Invocation Strategy

All ffmpeg/ffprobe calls use `subprocess.run` directly (not the `ffmpeg-python` library). Reasons:
- Full control over flags (e.g., `-y`, `-safe 0`)
- Easier to debug — command lines are logged verbatim
- No extra abstraction layer for straightforward commands

The `ffmpeg-python` library remains in pyproject.toml for potential use by other modules.

### ffprobe usage

Audio stream detection uses:
```
ffprobe -v quiet -print_format json -show_streams <clip>
```
Parse JSON output, check if any stream has `codec_type == "audio"`.

## Normalization Pipeline

Each clip is re-encoded to ensure uniform format before concatenation.

### Video processing

Filter chain applied in order:
1. `fps=30` — normalize frame rate first (avoids scaling extra frames)
2. `scale=W:H:force_original_aspect_ratio=decrease` — fit inside target box
3. `pad=W:H:(ow-iw)/2:(oh-ih)/2` — center with black bars (letterbox/pillarbox)

Video codec settings:
- Codec: `libx264`
- Preset: `medium`
- CRF: `23`
- Pixel format: `yuv420p` (ensures uniform pixel format for concat demuxer)

### Audio processing

- Codec: `aac`
- Sample rate: `44100`
- Channels: stereo (`ac=2`)

### Silent audio for clips without audio

Detection: use `ffprobe` to check stream types (see ffprobe usage above). If no audio stream exists, generate silent audio using `anullsrc` lavfi filter with matching duration.

### Output format

Normalized clips are written to a temporary directory as `clip_000.mp4`, `clip_001.mp4`, etc.

## Concatenation

After normalization, all clips share identical codec/resolution/fps/audio/pixel format.

1. Write `concat.txt` in the temp directory:
   ```
   file 'clip_000.mp4'
   file 'clip_001.mp4'
   file 'clip_002.mp4'
   ```
2. Run: `ffmpeg -y -f concat -safe 0 -i concat.txt -c copy <output>`
3. `-c copy` is safe because all streams are already uniform.
4. `-y` flag overwrites output without prompting.

## Temporary Files

- All intermediate files (normalized clips, concat.txt) go in a `tempfile.TemporaryDirectory`.
- The context manager ensures cleanup on both success and failure.

## Logging

- Uses stdlib `logging` module with logger name `src.ffmpeg.composer`.
- Each step logs:
  - What it's doing (e.g., "Normalizing clip 1/3: /path/to/clip.mp4")
  - Elapsed time after completion (e.g., "Normalized clip 1/3 in 2.3s")
- Top-level `compose()` logs total elapsed time.

## Error Handling

| Scenario | Exception | Message |
|----------|-----------|---------|
| ffmpeg not on PATH | `RuntimeError` | "ffmpeg not found. Install it with: brew install ffmpeg" |
| Empty clips list | `ValueError` | "No clips provided" |
| Clip path doesn't exist | `FileNotFoundError` | "Clip not found: {path}" |
| ffmpeg process fails | `RuntimeError` | Includes stderr from ffmpeg |
| Output parent dir missing | Auto-created | `output.parent.mkdir(parents=True, exist_ok=True)` |

Validation order: check ffmpeg first, then validate clips, then proceed.

## Dependencies

- `ffmpeg` / `ffprobe` — system binaries, must be installed separately
- `pathlib.Path` — for all path handling
- `tempfile` — for temporary directory management
- `subprocess` — for ffmpeg/ffprobe invocation
- `shutil.which` — for ffmpeg detection
- `json` — for parsing ffprobe output

## Test Plan

File: `tests/test_composer.py`

All tests are skipped if ffmpeg is not installed (`pytest.mark.skipif` using `shutil.which`).

### Fixtures

- `dummy_clips(tmp_path)` — generates 3 dummy clips (2s each, 640x480) using ffmpeg lavfi:
  - Red, green, blue color sources
  - Each with silent audio track
  - Command: `ffmpeg -y -f lavfi -i color=c=red:s=640x480:d=2 -f lavfi -i anullsrc=r=44100:cl=stereo -t 2 -c:v libx264 -c:a aac -pix_fmt yuv420p clip_red.mp4`
- `dummy_clip_no_audio(tmp_path)` — generates 1 clip (2s, 640x480) with NO audio track, for testing silent audio injection.

### Test Cases

1. **`test_compose_merges_clips`** — compose 3 clips, assert:
   - Output file exists
   - ffprobe duration is 5.5–6.5s (tolerance accounts for re-encoding frame boundaries)
   - ffprobe output resolution matches target (1080x1920)
2. **`test_compose_clip_without_audio`** — compose a clip that has no audio stream, assert output exists and has both video and audio streams
3. **`test_compose_missing_clip`** — pass nonexistent path, assert `FileNotFoundError`
4. **`test_compose_empty_list`** — pass `[]`, assert `ValueError`
5. **`test_check_ffmpeg_not_found`** — mock `shutil.which` to return `None`, assert `RuntimeError`
