# Music Trim Selection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Allow users to select a start/end time from a music track in the UI, and use only that portion as background music during rendering.

**Architecture:** Add `music_trim_start` / `music_trim_end` fields to the `CreativeBrief` and `RenderBrief` dataclasses. Pass them through `PipelineRunner` to `BackgroundMusicMixer`, which adjusts the ffmpeg `atrim` filter and looping input flags. The Streamlit UI shows a two-handle range slider when a specific track is selected.

**Tech Stack:** Python dataclasses, ffmpeg (atrim filter, -ss/-t input flags), Streamlit (st.slider with tuple value)

**Spec:** `docs/superpowers/specs/2026-04-01-music-trim-design.md`

---

### Task 1: Add trim parameters to BackgroundMusicMixer

**Files:**
- Modify: `src/ffmpeg/music_mixer.py:50-60` (method signature and filter logic)
- Test: `tests/test_music_mixer.py`

- [ ] **Step 1: Write failing tests for trim_start/trim_end**

Add these tests to `tests/test_music_mixer.py` inside the `TestBackgroundMusicMixer` class:

```python
def test_trim_start_offsets_music(self, tmp_path: Path) -> None:
    """Music with trim_start=2.0 should start from 2s into the track."""
    vo = _make_mp3(tmp_path / "voiceover.mp3", duration=3.0, freq=440)
    music = _make_mp3(tmp_path / "music.mp3", duration=10.0, freq=220)
    output = tmp_path / "mixed.mp3"

    mixer = BackgroundMusicMixer()
    mixer.mix_music_with_voiceover(
        vo, music, output, loop=False, trim_start=2.0,
    )

    assert output.exists()
    dur = _probe_duration(output)
    assert dur >= 2.5
    assert dur <= 4.0

def test_trim_start_and_end(self, tmp_path: Path) -> None:
    """Music trimmed to a sub-region should still produce valid output."""
    vo = _make_mp3(tmp_path / "voiceover.mp3", duration=3.0, freq=440)
    music = _make_mp3(tmp_path / "music.mp3", duration=10.0, freq=220)
    output = tmp_path / "mixed.mp3"

    mixer = BackgroundMusicMixer()
    mixer.mix_music_with_voiceover(
        vo, music, output, loop=False, trim_start=2.0, trim_end=5.0,
    )

    assert output.exists()
    dur = _probe_duration(output)
    assert dur >= 2.5
    assert dur <= 4.0

def test_trim_with_loop(self, tmp_path: Path) -> None:
    """Short trimmed region should loop to fill voiceover duration."""
    vo = _make_mp3(tmp_path / "voiceover.mp3", duration=6.0, freq=440)
    music = _make_mp3(tmp_path / "music.mp3", duration=10.0, freq=220)
    output = tmp_path / "mixed.mp3"

    mixer = BackgroundMusicMixer()
    mixer.mix_music_with_voiceover(
        vo, music, output, loop=True, trim_start=1.0, trim_end=3.0,
    )

    assert output.exists()
    dur = _probe_duration(output)
    assert dur >= 5.5
    assert dur <= 7.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_music_mixer.py::TestBackgroundMusicMixer::test_trim_start_offsets_music tests/test_music_mixer.py::TestBackgroundMusicMixer::test_trim_start_and_end tests/test_music_mixer.py::TestBackgroundMusicMixer::test_trim_with_loop -v`

Expected: FAIL — `mix_music_with_voiceover() got an unexpected keyword argument 'trim_start'`

- [ ] **Step 3: Implement trim_start/trim_end in BackgroundMusicMixer**

In `src/ffmpeg/music_mixer.py`, update the `mix_music_with_voiceover` method signature to add `trim_start` and `trim_end` parameters, then update the input args and filter logic:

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
    trim_start: float = 0.0,
    trim_end: float | None = None,
) -> Path:
```

Update the input-building logic (replacing lines ~74-84). The key change: when `trim_start > 0` or `trim_end` is set, use `-ss` and `-t` flags on the music input to extract only the selected region *before* decoding. This way `-stream_loop` loops only the trimmed region:

```python
# Calculate effective region
eff_end = trim_end if trim_end is not None else music_dur
region_len = eff_end - trim_start

logger.info(
    "Music trim: start=%.1fs, end=%.1fs, region=%.1fs",
    trim_start, eff_end, region_len,
)

# Input 0: voiceover (always)
input_args += ["-i", str(voiceover)]

# Input 1: music — trim with -ss/-t, then optionally loop
music_input: list[str] = []
if trim_start > 0:
    music_input += ["-ss", f"{trim_start:.3f}"]
if loop and region_len < vo_dur:
    music_input += ["-stream_loop", "-1"]
music_input += ["-i", str(music)]
if trim_end is not None or trim_start > 0:
    # -t limits input duration; for looped input limit to vo_dur,
    # for non-looped limit to region length
    if loop:
        music_input_after: list[str] = []  # handled by atrim below
    else:
        music_input_after = []
input_args += music_input
```

Update the `atrim` filter line (replacing the existing `music_filters.append(f"atrim=0:{vo_dur:.3f}")`) — since we already trimmed the input with `-ss`/`-t`, the filter input starts at 0:

```python
# Trim the (possibly looped) music stream to voiceover length
music_filters.append(f"atrim=0:{vo_dur:.3f}")
music_filters.append("asetpts=PTS-STARTPTS")
```

The `atrim=0:{vo_dur}` stays the same because `-ss` already repositions the stream start. The loop input flag now only sees the trimmed region, so looping works correctly on just the selected portion.

Full replacement for the input-building section (lines 74-84):

```python
# Build input args
input_args: list[str] = ["-y"]

# Calculate effective trim region
eff_end = trim_end if trim_end is not None else music_dur
region_len = eff_end - trim_start

logger.info(
    "Music trim: start=%.1fs, end=%.1fs, region=%.1fs",
    trim_start, eff_end, region_len,
)

# Input 0: voiceover (always)
input_args += ["-i", str(voiceover)]

# Input 1: music — use -ss/-t to extract the selected region,
# then optionally -stream_loop to loop that region
music_input_args: list[str] = []
if trim_start > 0:
    music_input_args += ["-ss", f"{trim_start:.3f}"]
if trim_end is not None:
    music_input_args += ["-t", f"{region_len:.3f}"]
if loop and region_len < vo_dur:
    music_input_args += ["-stream_loop", "-1"]
music_input_args += ["-i", str(music)]
input_args += music_input_args
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_music_mixer.py -v`

Expected: All tests PASS (both new and existing).

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/music_mixer.py tests/test_music_mixer.py
git commit -m "feat(music): add trim_start/trim_end to BackgroundMusicMixer"
```

---

### Task 2: Add trim fields to CreativeBrief and RenderBrief

**Files:**
- Modify: `src/pipeline/brief_processor.py:39-78` (CreativeBrief dataclass + validation)
- Modify: `src/pipeline/stage1.py:33-38` (RenderBrief dataclass)
- Test: `tests/test_brief_processor.py`

- [ ] **Step 1: Write failing tests for CreativeBrief validation**

Add to `tests/test_brief_processor.py` inside the `TestCreativeBriefValidation` class:

```python
def test_negative_trim_start_raises(self):
    with pytest.raises(ValueError, match="music_trim_start"):
        CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d", music_trim_start=-1.0,
        )

def test_trim_end_before_start_raises(self):
    with pytest.raises(ValueError, match="music_trim_end"):
        CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
            music_trim_start=5.0, music_trim_end=3.0,
        )

def test_valid_trim_range_accepted(self):
    brief = CreativeBrief(
        hook_text="h", body_text="b", cta_text="c",
        creative_direction="d",
        music_trim_start=10.0, music_trim_end=30.0,
    )
    assert brief.music_trim_start == 10.0
    assert brief.music_trim_end == 30.0

def test_trim_end_none_accepted(self):
    brief = CreativeBrief(
        hook_text="h", body_text="b", cta_text="c",
        creative_direction="d",
        music_trim_start=5.0,
    )
    assert brief.music_trim_start == 5.0
    assert brief.music_trim_end is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py::TestCreativeBriefValidation::test_negative_trim_start_raises tests/test_brief_processor.py::TestCreativeBriefValidation::test_trim_end_before_start_raises -v`

Expected: FAIL — `__init__() got an unexpected keyword argument 'music_trim_start'`

- [ ] **Step 3: Add fields to CreativeBrief**

In `src/pipeline/brief_processor.py`, add two fields to `CreativeBrief` after `music_duck` (line 44):

```python
music_trim_start: float = 0.0
music_trim_end: float | None = None
```

Add validation in `__post_init__` after the `music_fade_out` check (after line 78):

```python
if self.music_trim_start < 0:
    raise ValueError(f"music_trim_start must be non-negative, got {self.music_trim_start}")
if self.music_trim_end is not None and self.music_trim_end <= self.music_trim_start:
    raise ValueError(
        f"music_trim_end must be greater than music_trim_start, "
        f"got start={self.music_trim_start}, end={self.music_trim_end}"
    )
```

- [ ] **Step 4: Add fields to RenderBrief**

In `src/pipeline/stage1.py`, add two fields to `RenderBrief` after `music_duck` (line 38):

```python
music_trim_start: float = 0.0
music_trim_end: float | None = None
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_brief_processor.py -v`

Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/brief_processor.py src/pipeline/stage1.py tests/test_brief_processor.py
git commit -m "feat(music): add music_trim_start/end to CreativeBrief and RenderBrief"
```

---

### Task 3: Wire trim fields through PipelineRunner and Stage1Pipeline

**Files:**
- Modify: `src/ui/pipeline_runner.py:160-176` (pass fields to RenderBrief)
- Modify: `src/pipeline/stage1.py:213-225` (pass fields to mixer call)

- [ ] **Step 1: Pass trim fields in PipelineRunner.prepare_and_render()**

In `src/ui/pipeline_runner.py`, add to the `RenderBrief(...)` constructor call (after `music_duck=brief.music_duck,` on line 175):

```python
music_trim_start=brief.music_trim_start,
music_trim_end=brief.music_trim_end,
```

- [ ] **Step 2: Pass trim fields in Stage1Pipeline.render()**

In `src/pipeline/stage1.py`, update the `self.music_mixer.mix_music_with_voiceover(...)` call (after `fade_out=brief.music_fade_out,` on line 224) to add:

```python
trim_start=brief.music_trim_start,
trim_end=brief.music_trim_end,
```

- [ ] **Step 3: Run existing tests to verify nothing broke**

Run: `pytest tests/test_music_mixer.py tests/test_brief_processor.py -v`

Expected: All PASS.

- [ ] **Step 4: Commit**

```bash
git add src/ui/pipeline_runner.py src/pipeline/stage1.py
git commit -m "feat(music): wire trim fields through PipelineRunner and Stage1Pipeline"
```

---

### Task 4: Add trim slider to Streamlit UI

**Files:**
- Modify: `src/ui/views/generate.py:52-68` (form persistence)
- Modify: `src/ui/views/generate.py:145-163` (_build_brief)
- Modify: `src/ui/views/generate.py:258-295` (music controls in _render_step1)

- [ ] **Step 1: Add trim to form persistence**

In `src/ui/views/generate.py`, update `_save_step1_form()` to include the trim values. Add after `"music_fade"` (line 67):

```python
"music_trim_start": st.session_state.get("music_trim_start", 0.0),
"music_trim_end": st.session_state.get("music_trim_end", None),
```

- [ ] **Step 2: Add trim fields to _build_brief()**

In `_build_brief()`, add after `kwargs["music_duck"]` (line 162):

```python
kwargs["music_trim_start"] = st.session_state.get("music_trim_start", 0.0)
kwargs["music_trim_end"] = st.session_state.get("music_trim_end", None)
```

- [ ] **Step 3: Add trim slider to _render_step1()**

In `_render_step1()`, after the `st.audio(str(preview_path))` line (line 277), add the trim range slider. This requires importing `_probe_duration` from `music_mixer`:

Add to existing import at line 10:
```python
from src.ffmpeg.music_mixer import DEFAULT_MUSIC_DIR, _probe_duration, discover_music
```

Then after `st.audio(str(preview_path))` (line 277), insert:

```python
try:
    track_dur = _probe_duration(preview_path)
    mins = int(track_dur // 60)
    secs = int(track_dur % 60)
    st.caption(f"Track duration: {mins}:{secs:02d}")

    saved_start = float(_form_val("music_trim_start", 0.0))
    saved_end_raw = _form_val("music_trim_end", None)
    saved_end = float(saved_end_raw) if saved_end_raw is not None else track_dur

    # Clamp saved values to track duration
    saved_start = min(saved_start, track_dur)
    saved_end = min(saved_end, track_dur)
    if saved_end <= saved_start:
        saved_end = track_dur

    trim_start, trim_end = st.slider(
        "Use portion (seconds)",
        min_value=0.0,
        max_value=track_dur,
        value=(saved_start, saved_end),
        step=1.0,
        key="music_trim_range",
    )

    # Display formatted times
    def _fmt(s: float) -> str:
        return f"{int(s)//60}:{int(s)%60:02d}"
    st.caption(f"Selected: {_fmt(trim_start)} — {_fmt(trim_end)}")

    # Store as separate keys for _build_brief and form persistence
    st.session_state["music_trim_start"] = trim_start
    st.session_state["music_trim_end"] = trim_end if trim_end < track_dur else None
except Exception:
    pass  # ffprobe not available — skip trim slider
```

- [ ] **Step 4: Reset trim when track changes**

In `_render_step1()`, after the track selectbox (`st.selectbox("Track", ...)` on line 269), add a track-change detector that resets trim values:

```python
# Reset trim if track changed
prev_track = st.session_state.get("_prev_music_track")
if prev_track != current_music:
    st.session_state["music_trim_start"] = 0.0
    st.session_state["music_trim_end"] = None
    form = st.session_state.get("_form")
    if form:
        form["music_trim_start"] = 0.0
        form["music_trim_end"] = None
    st.session_state["_prev_music_track"] = current_music
```

- [ ] **Step 5: Manual test**

Run the Streamlit app and verify:
1. Select a specific music track — trim slider appears with track duration
2. Adjust the slider handles — formatted times update
3. Switch tracks — slider resets to full range
4. Select "None" or "Random" — no trim slider shown
5. Navigate away and back to Step 1 — trim values persist

Run: `streamlit run src/ui/app.py`

- [ ] **Step 6: Commit**

```bash
git add src/ui/views/generate.py
git commit -m "feat(ui): add music trim range slider to generate page"
```

---

### Task 5: Add CLI support for trim parameters

**Files:**
- Modify: `src/cli.py` (add --music-trim-start and --music-trim-end args)

- [ ] **Step 1: Check current CLI music args location**

The music CLI args are in the `render` and `generate` subparser definitions in `src/cli.py`, around lines 237-266.

- [ ] **Step 2: Add CLI arguments**

Add after the `--music-fade` argument (around line 265) in both `render_parser` and `gen_parser`:

```python
parser.add_argument(
    "--music-trim-start", type=float, default=0.0,
    help="Start time in seconds for music trim (default: 0.0).",
)
parser.add_argument(
    "--music-trim-end", type=float, default=None,
    help="End time in seconds for music trim (default: end of track).",
)
```

- [ ] **Step 3: Pass to CreativeBrief/RenderBrief**

In the CLI handler functions, pass the new args wherever `background_music_path` is set. Find the locations where `music_fade_in` / `music_fade_out` are passed and add:

```python
music_trim_start=args.music_trim_start,
music_trim_end=args.music_trim_end,
```

- [ ] **Step 4: Verify CLI help**

Run: `python -m src.cli generate --help`

Expected: `--music-trim-start` and `--music-trim-end` appear in the help output.

- [ ] **Step 5: Commit**

```bash
git add src/cli.py
git commit -m "feat(cli): add --music-trim-start and --music-trim-end arguments"
```

---

### Task 6: End-to-end validation

- [ ] **Step 1: Run all tests**

Run: `pytest tests/test_music_mixer.py tests/test_brief_processor.py -v`

Expected: All PASS.

- [ ] **Step 2: Manual integration test (if ffmpeg available)**

Create a quick script or run via CLI to verify trim works end-to-end:

```bash
python -m src.cli render \
  --background-music assets/music/$(ls assets/music/ | head -1) \
  --music-trim-start 10 \
  --music-trim-end 30 \
  # ... other required args
```

Verify the rendered video uses music starting from 10s into the track.

- [ ] **Step 3: Final commit if any fixups needed**

```bash
git add -u
git commit -m "fix(music): trim integration fixups"
```
