# Music Trim Selection — Design Spec

## Problem

When selecting a background music track, the mixer always starts from the beginning of the file. Users want to pick a specific portion of a song (e.g., 1:21 to 2:00 from a 4:14 track) to use as background music.

## Solution

Add a two-handle range slider in the Streamlit UI that lets users select a start/end time from the music track. Pass these values through the pipeline to the ffmpeg `atrim` filter.

## Data Flow

```
UI (generate.py)
  → music_trim slider → session_state["music_trim_start"], session_state["music_trim_end"]
  → _build_brief() → CreativeBrief.music_trim_start / music_trim_end
  → pipeline_runner.prepare_and_render() → RenderBrief.music_trim_start / music_trim_end
  → BackgroundMusicMixer.mix_music_with_voiceover(trim_start=, trim_end=)
  → ffmpeg atrim={trim_start}:{trim_start + vo_dur} (capped at trim_end)
```

## Changes Per File

### 1. `src/ui/views/generate.py`

- After the `st.audio()` preview (line ~277), probe the track duration and show a range slider:
  ```python
  dur = _probe_duration(preview_path)
  music_start, music_end = st.slider(
      "Use portion",
      min_value=0.0, max_value=dur,
      value=(saved_start or 0.0, saved_end or dur),
      step=1.0, format="%d s",
      key="music_trim",
  )
  ```
- Display formatted times (e.g., "1:21 — 2:00") below the slider for clarity.
- Persist `music_trim_start` and `music_trim_end` in `_save_step1_form()` / `_form_val()`.
- Pass values to `CreativeBrief` in `_build_brief()`.
- Reset trim values when the track selection changes (different track = different duration).

### 2. `src/pipeline/brief_processor.py` — `CreativeBrief` dataclass

Add two fields:
```python
music_trim_start: float = 0.0   # seconds, start of selected region
music_trim_end: float | None = None  # seconds, None = end of track
```

Add validation in `__post_init__`:
- `music_trim_start >= 0`
- If `music_trim_end` is not None: `music_trim_end > music_trim_start`

### 3. `src/pipeline/stage1.py` — `RenderBrief` dataclass

Add matching fields:
```python
music_trim_start: float = 0.0
music_trim_end: float | None = None
```

Pass to `music_mixer.mix_music_with_voiceover()` call (~line 216).

### 4. `src/ui/pipeline_runner.py`

Pass the new fields from `CreativeBrief` to `RenderBrief` in `prepare_and_render()` (~line 170):
```python
music_trim_start=brief.music_trim_start,
music_trim_end=brief.music_trim_end,
```

### 5. `src/ffmpeg/music_mixer.py` — `BackgroundMusicMixer`

Add `trim_start: float = 0.0` and `trim_end: float | None = None` parameters to `mix_music_with_voiceover()`.

Change the filter logic:
- **Current:** `atrim=0:{vo_dur}` — always starts from 0.
- **New:** Calculate the available region length: `region_len = (trim_end or music_dur) - trim_start`. Then:
  - If looping is OFF: `atrim={trim_start}:{min(trim_start + vo_dur, trim_end or music_dur)}`
  - If looping is ON and `region_len < vo_dur`: use `-ss {trim_start} -t {region_len}` on the input with `-stream_loop`, so ffmpeg loops only the selected region. Then `atrim=0:{vo_dur}` on the looped output.
  - If looping is ON and `region_len >= vo_dur`: `atrim={trim_start}:{trim_start + vo_dur}` (no loop needed).

The key insight for looping: ffmpeg's `-stream_loop` loops the entire input. To loop only a sub-region, we must first trim the input with `-ss`/`-t` flags (before decoding), then apply `-stream_loop` on that trimmed input.

## Edge Cases

- **Track changes:** When user selects a different track, reset trim to full duration.
- **"Random" track:** No trim slider shown (track not known until render time). `trim_start=0, trim_end=None`.
- **Selected region shorter than video:** If not looping, music simply ends early (existing fade-out applies). If looping, the region loops.
- **trim_start near the end of track:** Valid — user might want only the last 10 seconds looped.

## Testing

- Unit test `music_mixer.py` with `trim_start`/`trim_end` params — verify ffmpeg command construction.
- Manual test in UI: select a track, adjust slider, render, verify the correct portion plays.
