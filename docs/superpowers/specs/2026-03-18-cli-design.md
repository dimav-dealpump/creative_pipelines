# CLI Design

**Status:** Implemented (2026-03-18)

## Summary

`src/cli.py` — argparse-based CLI with two subcommands: `render` (runs Stage1Pipeline) and `test-ffmpeg` (verifies ffmpeg/ffprobe/libass setup). Entry point: `python -m src.cli` or `python -m src`.

## `render` command

```
python -m src.cli render \
  --script "Your voiceover text" \
  --clips assets/clip1.mp4 assets/clip2.mp4 \
  --voice-id 8PPRuSWFeWFHOif8A4dJ \
  --style word_highlight \
  --transition fade \
  --transition-duration 1.0 \
  --transition-audio assets/whoosh.mp3 \
  --resolution 1080x1920 \
  --output output/test_ad.mp4
```

### Arguments

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--script` | yes | — | Voiceover text |
| `--clips` | yes | — | One or more clip paths (nargs="+") |
| `--voice-id` | no | `"default"` | ElevenLabs voice ID |
| `--style` | no | `"bold_white"` | Caption style preset name |
| `--transition` | no | `None` | Transition type name (any TransitionType value) |
| `--transition-duration` | no | `1.0` | Transition duration in seconds |
| `--transition-audio` | no | `None` | Path to transition sound effect file |
| `--resolution` | no | `"1080x1920"` | Output resolution as WxH |
| `--output` | no | `"output/final.mp4"` | Output file path |

### Style mapping

Lowercase string → `CaptionStyle` preset:

| CLI value | Preset |
|-----------|--------|
| `bold_white` | `CaptionStyle.BOLD_WHITE` |
| `yellow_highlight` | `CaptionStyle.YELLOW_HIGHLIGHT` |
| `minimal_clean` | `CaptionStyle.MINIMAL_CLEAN` |
| `word_highlight` | `CaptionStyle.WORD_HIGHLIGHT` |

Unknown style name → print error, exit 1.

### Resolution parsing

`--resolution 1080x1920` → split on `x`, convert to `(int, int)`. Invalid format → print error, exit 1.

### Transition handling

- `--transition` absent → `None` (hard cuts)
- `--transition fade` → `TransitionEffect(name=TransitionType.FADE, duration=<transition-duration>)`
- Unknown transition name → print error, exit 1
- `--transition-duration` without `--transition` → ignored silently
- `--transition-audio` without `--transition` → print warning `"--transition-audio ignored: no --transition specified"`, continue

### Transition audio (future)

`--transition-audio` is accepted and validated (file must exist) but **not yet passed to Stage1Pipeline** — the pipeline doesn't support it yet. When set with a valid `--transition`, print: `"Note: --transition-audio is not yet implemented, ignored"`. This keeps the CLI interface stable for when pipeline support lands.

### Validation (before pipeline runs)

1. All `--clips` paths must exist → `"Error: clip not found: <path>"`, exit 1
2. `--transition-audio` path must exist (if provided) → `"Error: transition audio not found: <path>"`, exit 1
3. `--style` must be a known preset name → `"Error: unknown style '<name>'. Available: bold_white, yellow_highlight, minimal_clean, word_highlight"`, exit 1
4. `--transition` must be a valid TransitionType value → `"Error: unknown transition '<name>'. Available: <list>"`, exit 1
5. `--resolution` must match `<int>x<int>` → `"Error: invalid resolution '<val>'. Use WxH format, e.g. 1080x1920"`, exit 1

### Execution

1. Build `RenderBrief` from parsed args
2. Create `Stage1Pipeline()` (default constructor)
3. Call `pipeline.render(brief)`
4. Print summary:
```
Render complete!
  Output:      output/test_ad.mp4
  Duration:    9.20s
  VO cost:     $0.0012
  Render time: 14.3s
```
5. Exit 0

### Error handling

Wrap `pipeline.render()` in try/except. On any exception: print `"Error: <message>"` to stderr, exit 1. No tracebacks in normal usage.

## `test-ffmpeg` command

```
python -m src.cli test-ffmpeg
```

Runs three checks sequentially. Each prints a status line. Cross-platform (macOS + Linux).

### Check 1: ffmpeg binary

```python
subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
```

- Success → print `"ffmpeg: OK (version X.Y.Z)"` (parse first line of stdout)
- Failure → print `"ffmpeg: FAIL - not found or not executable"`, exit 1

### Check 2: ffprobe binary

```python
subprocess.run(["ffprobe", "-version"], capture_output=True, text=True)
```

- Success → print `"ffprobe: OK (version X.Y.Z)"`
- Failure → print `"ffprobe: FAIL - not found or not executable"`, exit 1

### Check 3: libass support

1. Generate a 3-second solid-color test video via ffmpeg:
```
ffmpeg -y -f lavfi -i color=c=blue:s=1080x1920:d=3 -c:v libx264 -pix_fmt yuv420p <tmp>/test.mp4
```
2. Create a minimal ASS subtitle file (hardcoded string with one dialogue line: "Test subtitle")
3. Try burning subtitles:
```
ffmpeg -y -i <tmp>/test.mp4 -vf ass=<tmp>/test.ass -c:v libx264 -c:a copy <tmp>/test_sub.mp4
```
4. Success → print `"libass: OK"`
5. Failure → print `"libass: FAIL - ffmpeg not compiled with libass support"` and platform-specific install hint:
   - macOS: `"  Install: brew install homebrew-ffmpeg/ffmpeg/ffmpeg"`
   - Linux: `"  Install: sudo apt install libass-dev && rebuild ffmpeg with --enable-libass"`
6. Clean up temp files

All three checks pass → print `"\nAll checks passed!"`, exit 0.
Any check fails → exit 1 after running remaining checks (don't short-circuit, show full status).

## File structure

- `src/cli.py` — main CLI module with `main()`, `build_parser()`, `cmd_render()`, `cmd_test_ffmpeg()`, helpers (`parse_resolution`, `resolve_style`, `resolve_transition`), `STYLE_MAP`, `_MINIMAL_ASS`
- `src/__main__.py` — `from src.cli import main; main()` (enables `python -m src`)
- `tests/test_cli.py` — 10 tests

## Tests (`tests/test_cli.py`)

Test the CLI by calling the internal functions directly and by invoking the argument parser. No subprocess calls to `python -m src.cli` — test the Python functions. 10 tests:

### Unit tests

1. **test_parse_resolution** — `"1080x1920"` → `(1080, 1920)`, `"1920x1080"` → `(1920, 1080)`
2. **test_parse_resolution_invalid** — `"invalid"`, `"1080"`, `"axb"` all raise `ValueError`
3. **test_resolve_style** — all 4 preset names map to correct `CaptionStyle` instances (uses `is` comparison)
4. **test_resolve_style_invalid** — `"nope"` raises `ValueError` matching `"unknown style"`
5. **test_resolve_transition** — `"fade"` → `TransitionType.FADE`, `"wipeleft"` → `WIPELEFT`, `"dissolve"` → `DISSOLVE`
6. **test_resolve_transition_invalid** — `"nonexistent"` raises `ValueError` matching `"unknown transition"`

### Integration tests (argument parser + validation)

7. **test_render_clip_not_found** — nonexistent clip path → stderr contains `"not found"`, `SystemExit(1)`
8. **test_render_invalid_style** — unknown style → stderr contains `"unknown style"`, `SystemExit(1)`
9. **test_render_invalid_transition** — unknown transition → stderr contains `"unknown transition"`, `SystemExit(1)`
10. **test_test_ffmpeg_all_pass** — mock all subprocess calls, verify output contains `"ffmpeg: OK"`, `"ffprobe: OK"`, `"libass: OK"`, `"All checks passed"`

## Dependencies

No new dependencies. Pure argparse + subprocess.
