# Caption System Expansion: New Presets + UI Editor + Centered Styles

## Goal

Expand the caption system with 8 new TikTok/Reels-ready presets (including large centered styles), add a caption customization UI in Step 1, and support box-behind-text styles via new CaptionStyle fields.

## Architecture

The existing `CaptionStyle` dataclass gets 5 new fields (`back_color`, `border_style`, `bold`, `margin_l`, `margin_r`) to unlock opaque-box and safe-zone-aware styles. Eight new presets are added to `CAPTION_PRESETS` — the single source of truth shared by CLI, Stage2, and UI. A "Customize captions" expander in the Step 1 form lets users override any preset value, producing a `CaptionStyle` object that flows directly through `CreativeBrief` → `Stage2`/`PipelineRunner` → `Stage1` → `CaptionGenerator`, bypassing the preset lookup when custom overrides are present.

## Tech Stack

- Python dataclasses (CaptionStyle extension)
- ASS subtitle format (BorderStyle 3 for opaque boxes, alignment numpad)
- Streamlit widgets (sliders, color pickers, expander)

---

## Part 1: CaptionStyle Field Additions

### New fields on `CaptionStyle` (in `src/captions/ass_generator.py`)

```python
@dataclass
class CaptionStyle:
    font_name: str = "Montserrat Bold"
    font_size: int = 48
    primary_color: str = "&H00FFFFFF"
    highlight_color: str | None = None
    outline_color: str = "&H00000000"
    back_color: str = "&H00000000"       # background/box color (ASS BackColour)
    outline_width: int = 3
    border_style: int = 1                 # 1=outline+shadow, 3=opaque box
    shadow_depth: int = 0
    bold: int = 0                         # ASS bold flag (0=normal, -1=bold)
    position: str = "bottom"
    margin_v: int = 350
    margin_l: int = 0                     # left margin for safe zones
    margin_r: int = 0                     # right margin for safe zones
    animation: str = "word"
```

All defaults match current hardcoded values in the ASS output, so this is fully backward compatible.

### ASS generator updates

In `CaptionGenerator.generate()`, replace hardcoded values with style fields:

- `BackColour` line: `&H00000000` → `style.back_color`
- `BorderStyle` value: `1` → `style.border_style`
- `Bold` value: `0` → `style.bold`
- `MarginL` value: `0` → `style.margin_l`
- `MarginR` value: `0` → `style.margin_r`

### ClassVar preset declarations

Add ClassVar declarations for all 8 new presets alongside the existing 4:

```python
BIG_CENTER_WHITE: ClassVar[CaptionStyle]
BIG_CENTER_YELLOW: ClassVar[CaptionStyle]
BIG_CENTER_HIGHLIGHT: ClassVar[CaptionStyle]
TIKTOK_CLASSIC: ClassVar[CaptionStyle]
REELS_BOLD: ClassVar[CaptionStyle]
NEON_POP: ClassVar[CaptionStyle]
MINIMAL_DARK: ClassVar[CaptionStyle]
SUBTITLE_BAR: ClassVar[CaptionStyle]
```

---

## Part 2: New Presets (8 styles)

All added to `CAPTION_PRESETS` dict in `src/captions/ass_generator.py`.

### Large centered styles

**`big_center_white`** — Bold white statement text, centered on screen.
- font_size=64, position="center", margin_v=0, margin_l=60, margin_r=60
- primary_color=`&H00FFFFFF`, outline_color=`&H00000000`, outline_width=4
- bold=-1, border_style=1

**`big_center_yellow`** — Same layout, yellow text for attention.
- font_size=64, position="center", margin_v=0, margin_l=60, margin_r=60
- primary_color=`&H0000FFFF` (yellow in BGR), outline_color=`&H00000000`, outline_width=4
- bold=-1, border_style=1

**`big_center_highlight`** — Centered text with karaoke word highlight.
- font_size=64, position="center", margin_v=0, margin_l=60, margin_r=60
- primary_color=`&H00FFFFFF`, highlight_color=`&H0000FFFF`, outline_width=4
- bold=-1, border_style=1, animation="word"

### Platform-specific styles

**`tiktok_classic`** — Mimics TikTok native auto-captions: white text on semi-transparent black box.
- font_size=48, position="bottom", margin_v=350
- primary_color=`&H00FFFFFF`, outline_width=0
- border_style=3, back_color=`&H80000000` (50% transparent black)
- bold=0

**`reels_bold`** — Instagram Reels chunky style: large white text with heavy shadow.
- font_size=56, position="bottom", margin_v=350
- primary_color=`&H00FFFFFF`, outline_color=`&H00000000`, outline_width=3
- shadow_depth=4, bold=-1, border_style=1

### Trendy/creator styles

**`neon_pop`** — Energetic/techy: cyan text with magenta word highlight.
- font_size=52, position="bottom", margin_v=350
- primary_color=`&H00FFFF00` (cyan BGR), highlight_color=`&H00FF00FF` (magenta BGR)
- outline_color=`&H00000000`, outline_width=3
- border_style=1, animation="word"

**`minimal_dark`** — Luxury/beauty: dark gray text on semi-transparent white box.
- font_size=36, position="bottom", margin_v=350
- primary_color=`&H00404040`, outline_width=0
- border_style=3, back_color=`&H80FFFFFF` (50% transparent white)

**`subtitle_bar`** — Educational/informational: white text on solid dark bar.
- font_size=44, position="bottom", margin_v=350
- primary_color=`&H00FFFFFF`, outline_width=0
- border_style=3, back_color=`&H00333333` (solid dark gray)
- margin_l=40, margin_r=40

---

## Part 3: Color Conversion Helpers

Add to `src/captions/ass_generator.py`:

```python
def rgb_hex_to_ass(hex_color: str) -> str:
    """Convert '#RRGGBB' to ASS '&H00BBGGRR&' format (alpha=00, opaque)."""
    hex_color = hex_color.lstrip("#")
    r, g, b = hex_color[0:2], hex_color[2:4], hex_color[4:6]
    return f"&H00{b}{g}{r}&".upper()

def ass_to_rgb_hex(ass_color: str) -> str:
    """Convert ASS '&HAABBGGRR&' to '#RRGGBB' format (alpha stripped)."""
    inner = ass_color.replace("&H", "").replace("&", "")
    # inner is AABBGGRR — skip alpha (first 2 chars)
    bb, gg, rr = inner[2:4], inner[4:6], inner[6:8]
    return f"#{rr}{gg}{bb}"
```

Used by the Streamlit color pickers — `st.color_picker` returns `#RRGGBB`, CaptionStyle stores `&H00BBGGRR&`.

---

## Part 4: Safe Zone Constants

Add to `src/captions/ass_generator.py`:

```python
SAFE_ZONE = {
    "top": 150,      # px from top edge (status bar, platform UI)
    "bottom": 350,   # px from bottom edge (engagement buttons, swipe zone)
    "left": 60,      # px from left edge
    "right": 60,     # px from right edge
}
```

Used as reference values for presets. Not enforced at runtime — users can override via the editor. All centered presets use `margin_l=SAFE_ZONE["left"]` and `margin_r=SAFE_ZONE["right"]`.

---

## Part 5: Caption Editor UI

### Location

`st.expander("Customize captions")` inside `_render_step1()` in `src/ui/views/generate.py`, after the existing form fields.

### Controls

1. **Font size** — `st.slider("Font size", 12, 80, value=<preset_default>, step=2)`
2. **Position** — `st.select_slider("Position", ["Bottom", "Center", "Top"])`
3. **Text color** — `st.color_picker("Text color", value=<ass_to_rgb_hex(preset.primary_color)>)`
4. **Outline color** — `st.color_picker("Outline color", value=<ass_to_rgb_hex(preset.outline_color)>)`
5. **Outline width** — `st.slider("Outline width", 0, 6)`
6. **Highlight color** — `st.color_picker(...)` — only shown when animation == "word"
7. **Animation** — `st.radio("Animation", ["Word highlight", "None"], horizontal=True)`
8. **Background box** — `st.checkbox("Background box")` → when checked, shows back_color picker and sets `border_style=3`

### Preset loading and override detection

When the user changes the caption style dropdown in the sidebar, the expander controls reset to that preset's values. Override detection: compare each control's current value against the selected preset's field value. If any differ, the style is "custom" — build a `CaptionStyle` object. If all match the preset, use the string key. This is computed at brief-build time in `_build_brief()`, not tracked incrementally.

### Data flow

- No overrides → `CreativeBrief.caption_style` stays as string key (existing path)
- Any override → build `CaptionStyle` from preset + overrides, store in `st.session_state["custom_caption_style"]`
- `CreativeBrief.caption_style` type: `str | CaptionStyle`
- Stage2 validation: `if isinstance(brief.caption_style, CaptionStyle): skip preset lookup`
- PipelineRunner: same isinstance check
- Stage1 already receives CaptionStyle objects — no change needed

### Form persistence

Caption overrides saved to `st.session_state["_form"]` with `caption_*` prefix keys in `_save_step1_form()`. Same pattern as existing form persistence.

---

## Part 6: Pipeline Layer Changes

### `CreativeBrief` (`src/pipeline/brief_processor.py`)

```python
caption_style: str | CaptionStyle = "bold_white"
```

No validation change needed in `__post_init__` — Stage2 handles validation.

### `Stage2Pipeline.render()` (`src/pipeline/stage2.py`)

```python
# Early validation — skip for CaptionStyle objects
if isinstance(brief.caption_style, str) and brief.caption_style not in CAPTION_PRESETS:
    raise ValueError(...)
```

### `Stage2Pipeline._build_render_brief()` (`src/pipeline/stage2.py`)

```python
if isinstance(brief.caption_style, CaptionStyle):
    caption_style = brief.caption_style
else:
    caption_style = CAPTION_PRESETS.get(brief.caption_style)
    if caption_style is None:
        raise ValueError(...)
```

### `PipelineRunner.prepare_and_render()` (`src/ui/pipeline_runner.py`)

Same isinstance pattern as Stage2.

### `Stage1Pipeline` (`src/pipeline/stage1.py`)

No changes — `RenderBrief.caption_style` is already typed as `CaptionStyle`.

### CLI (`src/cli.py`)

No changes needed — CLI passes string keys, validated by Stage2. Update `--caption-style` help text to list new preset names.

---

## Part 7: Testing

### New tests in `tests/test_captions.py`

1. **Preset existence** — All 12 preset keys (4 existing + 8 new) exist in `CAPTION_PRESETS` with valid field values (font_size > 0, position in {"bottom","center","top"}, valid ASS color format).

2. **Color conversion round-trip** — `rgb_hex_to_ass` / `ass_to_rgb_hex`:
   - `"#FFFFFF"` → `"&H00FFFFFF&"` → `"#FFFFFF"`
   - `"#FF0000"` (red) → `"&H000000FF&"` (red in BGR)
   - `"#00FF00"` (green) → `"&H0000FF00&"`
   - `"#0000FF"` (blue) → `"&H00FF0000&"`

3. **New CaptionStyle fields in ASS output** — Generate ASS with `border_style=3`, `back_color`, `bold=-1`, `margin_l=60`, `margin_r=60`. Verify all appear correctly in output.

4. **Box style output** — Generate with `tiktok_classic` preset, verify `BorderStyle: 3` and semi-transparent BackColour in ASS output.

5. **Center alignment output** — Generate with `big_center_white`, verify alignment=5 in style line.

6. **str | CaptionStyle acceptance** — Stage2 and PipelineRunner work with both string keys and CaptionStyle objects. Mock-based tests.

7. **Safe zone constants** — `SAFE_ZONE` dict has 4 keys with positive int values.

---

## Files to modify

| File | Changes |
|---|---|
| `src/captions/ass_generator.py` | Add 5 fields to CaptionStyle, 8 new presets + ClassVars, color helpers, SAFE_ZONE, update generate() |
| `src/pipeline/brief_processor.py` | `caption_style: str \| CaptionStyle` type hint |
| `src/pipeline/stage2.py` | isinstance checks in validation + _build_render_brief() |
| `src/ui/pipeline_runner.py` | isinstance check in prepare_and_render() |
| `src/ui/views/generate.py` | Caption customization expander, form persistence, custom style building |
| `src/cli.py` | Update --caption-style help text |
| `tests/test_captions.py` | Tests per Part 7 |
| `docs/ARCHITECTURE.md` | Document new presets, fields, color helpers, SAFE_ZONE, CaptionStyle direct-pass |
