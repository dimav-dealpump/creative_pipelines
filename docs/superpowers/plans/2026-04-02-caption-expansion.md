# Caption System Expansion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expand the caption system with 8 new TikTok/Reels presets (including large centered styles), a caption customization UI, and box-behind-text support via new CaptionStyle fields.

**Architecture:** CaptionStyle gets 5 new fields (back_color, border_style, bold, margin_l, margin_r). Eight new presets added to CAPTION_PRESETS. A "Customize captions" expander in Step 1 lets users override preset values, producing a CaptionStyle object that bypasses preset lookup. Pipeline layer gets isinstance checks to accept both string keys and CaptionStyle objects.

**Tech Stack:** Python dataclasses, ASS subtitle format, Streamlit widgets (sliders, color pickers, expander)

**Spec:** `docs/superpowers/specs/2026-04-02-caption-expansion-design.md`

---

## File Structure

| File | Responsibility | Action |
|---|---|---|
| `src/captions/ass_generator.py` | CaptionStyle dataclass, presets, ASS generation, color helpers, SAFE_ZONE | Modify |
| `src/pipeline/brief_processor.py` | CreativeBrief dataclass | Modify (type hint) |
| `src/pipeline/stage2.py` | Stage2 validation + render brief building | Modify (isinstance checks) |
| `src/ui/pipeline_runner.py` | UI orchestration layer | Modify (isinstance check) |
| `src/ui/views/generate.py` | Step 1 form + brief builder | Modify (caption expander + custom style) |
| `src/cli.py` | CLI argument help text | Modify (minor) |
| `tests/test_captions.py` | Caption unit tests | Modify (new tests) |
| `docs/ARCHITECTURE.md` | Architecture documentation | Modify |

---

### Task 1: Add New Fields to CaptionStyle + Update ASS Generator

**Files:**
- Modify: `src/captions/ass_generator.py:12-28` (CaptionStyle dataclass)
- Modify: `src/captions/ass_generator.py:119-126` (ASS style line in generate())
- Test: `tests/test_captions.py`

- [ ] **Step 1: Write failing tests for new CaptionStyle fields**

Add to `tests/test_captions.py`:

```python
def test_caption_style_new_field_defaults():
    style = CaptionStyle()
    assert style.back_color == "&H00000000"
    assert style.border_style == 1
    assert style.bold == 0
    assert style.margin_l == 0
    assert style.margin_r == 0


def test_caption_style_custom_new_fields():
    style = CaptionStyle(
        back_color="&H80000000",
        border_style=3,
        bold=-1,
        margin_l=60,
        margin_r=60,
    )
    assert style.back_color == "&H80000000"
    assert style.border_style == 3
    assert style.bold == -1
    assert style.margin_l == 60
    assert style.margin_r == 60
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_captions.py::test_caption_style_new_field_defaults tests/test_captions.py::test_caption_style_custom_new_fields -v`
Expected: FAIL with `TypeError: __init__() got an unexpected keyword argument`

- [ ] **Step 3: Add new fields to CaptionStyle**

In `src/captions/ass_generator.py`, replace the CaptionStyle dataclass (lines 12-27) with:

```python
@dataclass
class CaptionStyle:
    font_name: str = "Montserrat Bold"
    font_size: int = 48
    primary_color: str = "&H00FFFFFF"
    highlight_color: str | None = None
    outline_color: str = "&H00000000"
    back_color: str = "&H00000000"
    outline_width: int = 3
    border_style: int = 1
    shadow_depth: int = 0
    bold: int = 0
    position: str = "bottom"
    margin_v: int = 350
    margin_l: int = 0
    margin_r: int = 0
    animation: str = "word"

    BOLD_WHITE: ClassVar[CaptionStyle]
    YELLOW_HIGHLIGHT: ClassVar[CaptionStyle]
    MINIMAL_CLEAN: ClassVar[CaptionStyle]
    WORD_HIGHLIGHT: ClassVar[CaptionStyle]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_captions.py -v`
Expected: ALL PASS (new tests + all existing tests)

- [ ] **Step 5: Write failing tests for new fields in ASS output**

Add to `tests/test_captions.py`:

```python
def test_generate_border_style_3_in_output():
    ts = _make_timestamps(2)
    style = CaptionStyle(border_style=3, back_color="&H80000000")
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    # BorderStyle field in ASS style line
    assert ",3," in result  # border_style=3
    assert "&H80000000" in result  # back_color visible


def test_generate_bold_in_output():
    ts = _make_timestamps(2)
    style = CaptionStyle(bold=-1)
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    # Bold field is after BackColour in the Style line
    assert ",-1,0,0,0," in result  # bold=-1, italic=0, underline=0, strikeout=0


def test_generate_margins_in_output():
    ts = _make_timestamps(2)
    style = CaptionStyle(margin_l=60, margin_r=60, margin_v=0, position="center")
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    # MarginL, MarginR, MarginV at end of style line
    assert ",60,60,0," in result
```

- [ ] **Step 6: Run tests to verify they fail**

Run: `pytest tests/test_captions.py::test_generate_border_style_3_in_output tests/test_captions.py::test_generate_bold_in_output tests/test_captions.py::test_generate_margins_in_output -v`
Expected: FAIL (hardcoded values still in ASS output)

- [ ] **Step 7: Update ASS generator to use new fields**

In `src/captions/ass_generator.py`, in `CaptionGenerator.generate()`, replace the Style line (around line 119-126):

Replace:
```python
        lines.append(
            f"Style: Default,{style.font_name},{style.font_size},"
            f"{ass_primary},{ass_secondary},"
            f"{style.outline_color},&H00000000,"
            f"0,0,0,0,100,100,0,0,1,"
            f"{style.outline_width},{style.shadow_depth},{alignment},"
            f"0,0,{style.margin_v},1"
        )
```

With:
```python
        lines.append(
            f"Style: Default,{style.font_name},{style.font_size},"
            f"{ass_primary},{ass_secondary},"
            f"{style.outline_color},{style.back_color},"
            f"{style.bold},0,0,0,100,100,0,0,{style.border_style},"
            f"{style.outline_width},{style.shadow_depth},{alignment},"
            f"{style.margin_l},{style.margin_r},{style.margin_v},1"
        )
```

- [ ] **Step 8: Run all tests to verify they pass**

Run: `pytest tests/test_captions.py -v`
Expected: ALL PASS

- [ ] **Step 9: Commit**

```bash
git add src/captions/ass_generator.py tests/test_captions.py
git commit -m "feat(captions): add back_color, border_style, bold, margin_l, margin_r fields to CaptionStyle"
```

---

### Task 2: Add Color Conversion Helpers + SAFE_ZONE Constants

**Files:**
- Modify: `src/captions/ass_generator.py` (add functions + constant after CAPTION_PRESETS)
- Test: `tests/test_captions.py`

- [ ] **Step 1: Write failing tests for color helpers**

Add to `tests/test_captions.py`:

```python
from src.captions.ass_generator import rgb_hex_to_ass, ass_to_rgb_hex, SAFE_ZONE


class TestColorConversion:
    def test_rgb_to_ass_white(self):
        assert rgb_hex_to_ass("#FFFFFF") == "&H00FFFFFF&"

    def test_rgb_to_ass_red(self):
        assert rgb_hex_to_ass("#FF0000") == "&H000000FF&"

    def test_rgb_to_ass_green(self):
        assert rgb_hex_to_ass("#00FF00") == "&H0000FF00&"

    def test_rgb_to_ass_blue(self):
        assert rgb_hex_to_ass("#0000FF") == "&H00FF0000&"

    def test_ass_to_rgb_white(self):
        assert ass_to_rgb_hex("&H00FFFFFF&") == "#FFFFFF"

    def test_ass_to_rgb_red(self):
        assert ass_to_rgb_hex("&H000000FF&") == "#FF0000"

    def test_round_trip(self):
        for hex_color in ("#FF0000", "#00FF00", "#0000FF", "#ABCDEF"):
            assert ass_to_rgb_hex(rgb_hex_to_ass(hex_color)) == hex_color.upper()

    def test_ass_to_rgb_with_alpha(self):
        # Alpha byte is skipped
        assert ass_to_rgb_hex("&H80000000&") == "#000000"


class TestSafeZone:
    def test_safe_zone_keys(self):
        assert set(SAFE_ZONE.keys()) == {"top", "bottom", "left", "right"}

    def test_safe_zone_positive_values(self):
        for key, val in SAFE_ZONE.items():
            assert isinstance(val, int) and val > 0, f"SAFE_ZONE[{key}] must be positive int"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_captions.py::TestColorConversion tests/test_captions.py::TestSafeZone -v`
Expected: FAIL with `ImportError: cannot import name 'rgb_hex_to_ass'`

- [ ] **Step 3: Implement color helpers and SAFE_ZONE**

Add to `src/captions/ass_generator.py` after the `CAPTION_PRESETS` dict:

```python
# Safe zones for 1080x1920 vertical video (TikTok/Meta/Reels)
SAFE_ZONE = {
    "top": 150,      # px from top edge (status bar, platform UI)
    "bottom": 350,   # px from bottom edge (engagement buttons, swipe zone)
    "left": 60,      # px from left edge
    "right": 60,     # px from right edge
}


def rgb_hex_to_ass(hex_color: str) -> str:
    """Convert '#RRGGBB' to ASS '&H00BBGGRR&' format (alpha=00, opaque)."""
    hex_color = hex_color.lstrip("#").upper()
    r, g, b = hex_color[0:2], hex_color[2:4], hex_color[4:6]
    return f"&H00{b}{g}{r}&"


def ass_to_rgb_hex(ass_color: str) -> str:
    """Convert ASS '&HAABBGGRR&' to '#RRGGBB' format (alpha stripped)."""
    inner = ass_color.replace("&H", "").replace("&", "").upper()
    # inner is AABBGGRR — skip alpha (first 2 chars)
    bb, gg, rr = inner[2:4], inner[4:6], inner[6:8]
    return f"#{rr}{gg}{bb}"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_captions.py::TestColorConversion tests/test_captions.py::TestSafeZone -v`
Expected: ALL PASS

- [ ] **Step 5: Run all caption tests**

Run: `pytest tests/test_captions.py -v`
Expected: ALL PASS

- [ ] **Step 6: Commit**

```bash
git add src/captions/ass_generator.py tests/test_captions.py
git commit -m "feat(captions): add RGB/ASS color conversion helpers and SAFE_ZONE constants"
```

---

### Task 3: Add 8 New Caption Presets

**Files:**
- Modify: `src/captions/ass_generator.py:24-52` (ClassVars + preset instances + CAPTION_PRESETS dict)
- Test: `tests/test_captions.py`

- [ ] **Step 1: Write failing tests for new presets**

Add to `tests/test_captions.py`:

```python
import re

_ASS_COLOR_RE = re.compile(r"^&H[0-9A-Fa-f]{8}&$")
_VALID_POSITIONS = {"bottom", "center", "top"}
_NEW_PRESET_KEYS = [
    "big_center_white", "big_center_yellow", "big_center_highlight",
    "tiktok_classic", "reels_bold",
    "neon_pop", "minimal_dark", "subtitle_bar",
]


class TestNewPresets:
    def test_all_new_presets_exist(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        for key in _NEW_PRESET_KEYS:
            assert key in CAPTION_PRESETS, f"Missing preset: {key}"

    def test_total_preset_count(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        assert len(CAPTION_PRESETS) == 12  # 4 existing + 8 new

    def test_all_presets_have_valid_fields(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        for name, style in CAPTION_PRESETS.items():
            assert style.font_size > 0, f"{name}: font_size must be > 0"
            assert style.position in _VALID_POSITIONS, f"{name}: invalid position '{style.position}'"
            assert style.margin_v >= 0, f"{name}: margin_v must be >= 0"
            assert style.margin_l >= 0, f"{name}: margin_l must be >= 0"
            assert style.margin_r >= 0, f"{name}: margin_r must be >= 0"
            assert style.outline_width >= 0, f"{name}: outline_width must be >= 0"
            assert style.border_style in (1, 3), f"{name}: border_style must be 1 or 3"
            assert _ASS_COLOR_RE.match(style.primary_color), f"{name}: invalid primary_color"
            assert _ASS_COLOR_RE.match(style.outline_color), f"{name}: invalid outline_color"
            assert _ASS_COLOR_RE.match(style.back_color), f"{name}: invalid back_color"

    def test_big_center_styles_use_center_position(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        for key in ("big_center_white", "big_center_yellow", "big_center_highlight"):
            assert CAPTION_PRESETS[key].position == "center", f"{key} should be center"

    def test_big_center_styles_have_side_margins(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        for key in ("big_center_white", "big_center_yellow", "big_center_highlight"):
            style = CAPTION_PRESETS[key]
            assert style.margin_l >= 60, f"{key} margin_l too small"
            assert style.margin_r >= 60, f"{key} margin_r too small"

    def test_box_styles_use_border_style_3(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        for key in ("tiktok_classic", "minimal_dark", "subtitle_bar"):
            assert CAPTION_PRESETS[key].border_style == 3, f"{key} should use border_style=3"

    def test_big_center_highlight_has_highlight_color(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        style = CAPTION_PRESETS["big_center_highlight"]
        assert style.highlight_color is not None
        assert _ASS_COLOR_RE.match(style.highlight_color)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_captions.py::TestNewPresets -v`
Expected: FAIL with `AssertionError: Missing preset: big_center_white`

- [ ] **Step 3: Add ClassVar declarations and preset instances**

In `src/captions/ass_generator.py`, add ClassVar declarations inside CaptionStyle (after the existing 4):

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

After the existing 4 preset assignments (after line 45), add:

```python
CaptionStyle.BIG_CENTER_WHITE = CaptionStyle(
    font_size=64,
    position="center",
    margin_v=0,
    margin_l=60,
    margin_r=60,
    outline_width=4,
    bold=-1,
)
CaptionStyle.BIG_CENTER_YELLOW = CaptionStyle(
    font_size=64,
    primary_color="&H0000FFFF",
    position="center",
    margin_v=0,
    margin_l=60,
    margin_r=60,
    outline_width=4,
    bold=-1,
)
CaptionStyle.BIG_CENTER_HIGHLIGHT = CaptionStyle(
    font_size=64,
    highlight_color="&H0000FFFF",
    position="center",
    margin_v=0,
    margin_l=60,
    margin_r=60,
    outline_width=4,
    bold=-1,
)
CaptionStyle.TIKTOK_CLASSIC = CaptionStyle(
    primary_color="&H00FFFFFF",
    outline_width=0,
    border_style=3,
    back_color="&H80000000",
)
CaptionStyle.REELS_BOLD = CaptionStyle(
    font_size=56,
    outline_width=3,
    shadow_depth=4,
    bold=-1,
)
CaptionStyle.NEON_POP = CaptionStyle(
    font_size=52,
    primary_color="&H00FFFF00",
    highlight_color="&H00FF00FF",
    outline_width=3,
)
CaptionStyle.MINIMAL_DARK = CaptionStyle(
    font_size=36,
    primary_color="&H00404040",
    outline_width=0,
    border_style=3,
    back_color="&H80FFFFFF",
)
CaptionStyle.SUBTITLE_BAR = CaptionStyle(
    font_size=44,
    outline_width=0,
    border_style=3,
    back_color="&H00333333",
    margin_l=40,
    margin_r=40,
)
```

Update `CAPTION_PRESETS` to include all 12:

```python
CAPTION_PRESETS: dict[str, CaptionStyle] = {
    "bold_white": CaptionStyle.BOLD_WHITE,
    "yellow_highlight": CaptionStyle.YELLOW_HIGHLIGHT,
    "minimal_clean": CaptionStyle.MINIMAL_CLEAN,
    "word_highlight": CaptionStyle.WORD_HIGHLIGHT,
    "big_center_white": CaptionStyle.BIG_CENTER_WHITE,
    "big_center_yellow": CaptionStyle.BIG_CENTER_YELLOW,
    "big_center_highlight": CaptionStyle.BIG_CENTER_HIGHLIGHT,
    "tiktok_classic": CaptionStyle.TIKTOK_CLASSIC,
    "reels_bold": CaptionStyle.REELS_BOLD,
    "neon_pop": CaptionStyle.NEON_POP,
    "minimal_dark": CaptionStyle.MINIMAL_DARK,
    "subtitle_bar": CaptionStyle.SUBTITLE_BAR,
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_captions.py -v`
Expected: ALL PASS

- [ ] **Step 5: Write integration test for centered style ASS output**

Add to `tests/test_captions.py`:

```python
def test_generate_big_center_white_ass_output():
    ts = _make_timestamps(3)
    gen = CaptionGenerator()
    result = gen.generate(ts, style=CaptionStyle.BIG_CENTER_WHITE)
    # alignment=5 (center), font_size=64, bold=-1, margin_l=60, margin_r=60, margin_v=0
    assert ",64," in result  # font_size
    assert ",5," in result   # alignment (center)
    assert ",-1," in result  # bold
    assert ",60,60,0," in result  # margin_l, margin_r, margin_v


def test_generate_tiktok_classic_ass_output():
    ts = _make_timestamps(3)
    gen = CaptionGenerator()
    result = gen.generate(ts, style=CaptionStyle.TIKTOK_CLASSIC)
    # border_style=3, back_color=&H80000000
    assert ",3," in result  # border_style
    assert "&H80000000" in result  # back_color
```

- [ ] **Step 6: Run new integration tests**

Run: `pytest tests/test_captions.py::test_generate_big_center_white_ass_output tests/test_captions.py::test_generate_tiktok_classic_ass_output -v`
Expected: ALL PASS

- [ ] **Step 7: Run full test suite to check no regressions**

Run: `pytest tests/ -v --timeout=30`
Expected: ALL PASS

- [ ] **Step 8: Commit**

```bash
git add src/captions/ass_generator.py tests/test_captions.py
git commit -m "feat(captions): add 8 new presets — centered, platform, and trendy styles"
```

---

### Task 4: Pipeline Layer — Accept CaptionStyle Objects

**Files:**
- Modify: `src/pipeline/brief_processor.py:113` (type hint)
- Modify: `src/pipeline/stage2.py:106-109,303-306` (isinstance checks)
- Modify: `src/ui/pipeline_runner.py:208-211` (isinstance check)
- Test: `tests/test_captions.py`

- [ ] **Step 1: Write failing tests for str | CaptionStyle acceptance**

Add to `tests/test_captions.py`:

```python
class TestCaptionStylePipelineAcceptance:
    """Verify CreativeBrief accepts both string and CaptionStyle for caption_style."""

    def test_creative_brief_accepts_string(self):
        from src.pipeline.brief_processor import CreativeBrief
        brief = CreativeBrief(hook_text="Test hook", caption_style="bold_white")
        assert brief.caption_style == "bold_white"

    def test_creative_brief_accepts_caption_style_object(self):
        from src.pipeline.brief_processor import CreativeBrief
        style = CaptionStyle(font_size=72, position="center")
        brief = CreativeBrief(hook_text="Test hook", caption_style=style)
        assert isinstance(brief.caption_style, CaptionStyle)
        assert brief.caption_style.font_size == 72
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_captions.py::TestCaptionStylePipelineAcceptance -v`
Expected: The string test passes, the CaptionStyle object test may fail depending on type checking

- [ ] **Step 3: Update CreativeBrief type hint**

In `src/pipeline/brief_processor.py`, add import at the top (after existing imports):

```python
from src.captions.ass_generator import CaptionStyle
```

Change line 113 from:
```python
    caption_style: str = "bold_white"
```
to:
```python
    caption_style: str | CaptionStyle = "bold_white"
```

- [ ] **Step 4: Update Stage2Pipeline validation**

In `src/pipeline/stage2.py`, replace lines 106-110:

From:
```python
        if brief.caption_style not in CAPTION_PRESETS:
            raise ValueError(
                f"Unknown caption_style '{brief.caption_style}'. "
                f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
            )
```

To:
```python
        if isinstance(brief.caption_style, str) and brief.caption_style not in CAPTION_PRESETS:
            raise ValueError(
                f"Unknown caption_style '{brief.caption_style}'. "
                f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
            )
```

Add import at the top of `src/pipeline/stage2.py` (it already imports `CAPTION_PRESETS` from `ass_generator`; also import `CaptionStyle`):

```python
from src.captions.ass_generator import CAPTION_PRESETS, CaptionStyle
```

- [ ] **Step 5: Update Stage2Pipeline._build_render_brief()**

In `src/pipeline/stage2.py`, replace lines 303-308 in `_build_render_brief()`:

From:
```python
        caption_style = CAPTION_PRESETS.get(brief.caption_style)
        if caption_style is None:
            raise ValueError(
                f"Unknown caption_style '{brief.caption_style}'. "
                f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
            )
```

To:
```python
        if isinstance(brief.caption_style, CaptionStyle):
            caption_style = brief.caption_style
        else:
            caption_style = CAPTION_PRESETS.get(brief.caption_style)
            if caption_style is None:
                raise ValueError(
                    f"Unknown caption_style '{brief.caption_style}'. "
                    f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
                )
```

- [ ] **Step 6: Update PipelineRunner.prepare_and_render()**

In `src/ui/pipeline_runner.py`, replace lines 208-213:

From:
```python
            caption_style = CAPTION_PRESETS.get(brief.caption_style)
            if caption_style is None:
                raise ValueError(
                    f"Unknown caption_style '{brief.caption_style}'. "
                    f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
                )
```

To:
```python
            if isinstance(brief.caption_style, CaptionStyle):
                caption_style = brief.caption_style
            else:
                caption_style = CAPTION_PRESETS.get(brief.caption_style)
                if caption_style is None:
                    raise ValueError(
                        f"Unknown caption_style '{brief.caption_style}'. "
                        f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
                    )
```

Add `CaptionStyle` to the import from `ass_generator` at the top of `src/ui/pipeline_runner.py`:

```python
from src.captions.ass_generator import CAPTION_PRESETS, CaptionStyle
```

- [ ] **Step 7: Run tests**

Run: `pytest tests/test_captions.py tests/test_pipeline_runner.py -v`
Expected: ALL PASS

- [ ] **Step 8: Run full test suite**

Run: `pytest tests/ -v --timeout=30`
Expected: ALL PASS

- [ ] **Step 9: Commit**

```bash
git add src/pipeline/brief_processor.py src/pipeline/stage2.py src/ui/pipeline_runner.py tests/test_captions.py
git commit -m "feat(pipeline): accept CaptionStyle objects in CreativeBrief alongside string keys"
```

---

### Task 5: Caption Customization UI in Step 1

**Files:**
- Modify: `src/ui/views/generate.py:14-17` (imports)
- Modify: `src/ui/views/generate.py:56-73` (_save_step1_form)
- Modify: `src/ui/views/generate.py:177-181` (_build_brief caption_style)
- Modify: `src/ui/views/generate.py:362-364` (add expander before "Process Brief" button)
- Test: Manual Streamlit testing (UI widgets can't be unit-tested)

- [ ] **Step 1: Add imports**

In `src/ui/views/generate.py`, add to the imports from `src.ui.pipeline_runner` (line 14-17):

```python
from src.captions.ass_generator import (
    CAPTION_PRESETS, CaptionStyle, rgb_hex_to_ass, ass_to_rgb_hex,
)
```

- [ ] **Step 2: Add caption customization expander in Step 1**

In `src/ui/views/generate.py`, inside `_render_step1()`, add the caption expander right before the `if st.button("Process Brief", ...)` line (before line 364). This goes after the music section:

```python
    # Caption customization
    st.markdown("---")
    st.subheader("Caption Customization")

    # Load the selected preset as baseline
    _preset_key = st.session_state.get("caption_style", "bold_white")
    _preset = CAPTION_PRESETS.get(_preset_key, CaptionStyle.BOLD_WHITE)

    with st.expander("Customize captions"):
        _cap_font_size = st.slider(
            "Font size", 12, 80,
            value=int(_form_val("caption_font_size", _preset.font_size)),
            step=2,
            key="caption_font_size",
        )

        _position_map = {"Bottom": "bottom", "Center": "center", "Top": "top"}
        _position_reverse = {v: k for k, v in _position_map.items()}
        _saved_pos = _form_val("caption_position", _preset.position)
        _pos_display = _position_reverse.get(_saved_pos, "Bottom")
        _cap_position = st.select_slider(
            "Position",
            options=["Bottom", "Center", "Top"],
            value=_pos_display,
            key="caption_position_display",
        )

        _cap_text_color = st.color_picker(
            "Text color",
            value=ass_to_rgb_hex(_form_val("caption_text_color", _preset.primary_color)),
            key="caption_text_color_picker",
        )

        _cap_outline_color = st.color_picker(
            "Outline color",
            value=ass_to_rgb_hex(_form_val("caption_outline_color", _preset.outline_color)),
            key="caption_outline_color_picker",
        )

        _cap_outline_width = st.slider(
            "Outline width", 0, 6,
            value=int(_form_val("caption_outline_width", _preset.outline_width)),
            key="caption_outline_width",
        )

        _anim_options = ["Word highlight", "None"]
        _saved_anim = _form_val("caption_animation", _preset.animation)
        _anim_display = "Word highlight" if _saved_anim == "word" else "None"
        _cap_animation = st.radio(
            "Animation", _anim_options,
            index=_anim_options.index(_anim_display),
            horizontal=True,
            key="caption_animation_radio",
        )

        if _cap_animation == "Word highlight":
            _default_hl = _preset.highlight_color or _preset.primary_color
            _cap_highlight_color = st.color_picker(
                "Highlight color",
                value=ass_to_rgb_hex(_form_val("caption_highlight_color", _default_hl)),
                key="caption_highlight_color_picker",
            )
        else:
            _cap_highlight_color = None

        _cap_use_box = st.checkbox(
            "Background box",
            value=bool(_form_val("caption_use_box", _preset.border_style == 3)),
            key="caption_use_box",
        )
        if _cap_use_box:
            _cap_back_color = st.color_picker(
                "Box color",
                value=ass_to_rgb_hex(_form_val("caption_back_color", _preset.back_color)),
                key="caption_back_color_picker",
            )
        else:
            _cap_back_color = None
```

- [ ] **Step 3: Update _save_step1_form() for caption persistence**

In `src/ui/views/generate.py`, add caption keys to `_save_step1_form()` (inside the dict, after the music keys):

```python
        "caption_font_size": st.session_state.get("caption_font_size"),
        "caption_position": _position_map.get(
            st.session_state.get("caption_position_display", "Bottom"), "bottom"
        ),
        "caption_text_color": rgb_hex_to_ass(
            st.session_state.get("caption_text_color_picker", "#FFFFFF")
        ) if st.session_state.get("caption_text_color_picker") else None,
        "caption_outline_color": rgb_hex_to_ass(
            st.session_state.get("caption_outline_color_picker", "#000000")
        ) if st.session_state.get("caption_outline_color_picker") else None,
        "caption_outline_width": st.session_state.get("caption_outline_width"),
        "caption_animation": "word" if st.session_state.get("caption_animation_radio") == "Word highlight" else "none",
        "caption_highlight_color": rgb_hex_to_ass(
            st.session_state.get("caption_highlight_color_picker", "#FFFF00")
        ) if st.session_state.get("caption_highlight_color_picker") else None,
        "caption_use_box": st.session_state.get("caption_use_box", False),
        "caption_back_color": rgb_hex_to_ass(
            st.session_state.get("caption_back_color_picker", "#000000")
        ) if st.session_state.get("caption_back_color_picker") else None,
```

Note: `_position_map` is defined inside the expander scope. Move it to module level or use inline logic. Simplest: define `_POSITION_MAP` as a module-level constant near the top of the file:

```python
_POSITION_MAP = {"Bottom": "bottom", "Center": "center", "Top": "top"}
_POSITION_REVERSE = {v: k for k, v in _POSITION_MAP.items()}
```

Then reference `_POSITION_MAP` in both the expander and `_save_step1_form()`.

- [ ] **Step 4: Update _build_brief() to build custom CaptionStyle**

In `src/ui/views/generate.py`, replace line 181:

From:
```python
        caption_style=st.session_state.get("caption_style", "bold_white"),
```

To:
```python
        caption_style=_resolve_caption_style(),
```

Add a new helper function before `_build_brief()`:

```python
def _resolve_caption_style() -> str | CaptionStyle:
    """Return preset key if no overrides, or a custom CaptionStyle if user customized."""
    preset_key = st.session_state.get("caption_style", "bold_white")
    preset = CAPTION_PRESETS.get(preset_key, CaptionStyle.BOLD_WHITE)
    form = st.session_state.get("_form", {})

    # Check if any caption override differs from preset
    font_size = form.get("caption_font_size")
    position = form.get("caption_position")
    text_color = form.get("caption_text_color")
    outline_color = form.get("caption_outline_color")
    outline_width = form.get("caption_outline_width")
    animation = form.get("caption_animation")
    highlight_color = form.get("caption_highlight_color")
    use_box = form.get("caption_use_box")
    back_color = form.get("caption_back_color")

    has_override = any([
        font_size is not None and font_size != preset.font_size,
        position is not None and position != preset.position,
        text_color is not None and text_color != preset.primary_color,
        outline_color is not None and outline_color != preset.outline_color,
        outline_width is not None and outline_width != preset.outline_width,
        animation is not None and animation != preset.animation,
        highlight_color is not None and highlight_color != preset.highlight_color,
        use_box is not None and (use_box != (preset.border_style == 3)),
        back_color is not None and use_box and back_color != preset.back_color,
    ])

    if not has_override:
        return preset_key

    return CaptionStyle(
        font_name=preset.font_name,
        font_size=font_size if font_size is not None else preset.font_size,
        primary_color=text_color if text_color is not None else preset.primary_color,
        highlight_color=highlight_color if highlight_color is not None else preset.highlight_color,
        outline_color=outline_color if outline_color is not None else preset.outline_color,
        back_color=back_color if (use_box and back_color is not None) else preset.back_color,
        outline_width=outline_width if outline_width is not None else preset.outline_width,
        border_style=3 if use_box else preset.border_style,
        shadow_depth=preset.shadow_depth,
        bold=preset.bold,
        position=position if position is not None else preset.position,
        margin_v=preset.margin_v,
        margin_l=preset.margin_l,
        margin_r=preset.margin_r,
        animation=animation if animation is not None else preset.animation,
    )
```

- [ ] **Step 5: Run full test suite**

Run: `pytest tests/ -v --timeout=30`
Expected: ALL PASS (no unit tests for Streamlit widgets, but no regressions)

- [ ] **Step 6: Commit**

```bash
git add src/ui/views/generate.py
git commit -m "feat(ui): add caption customization expander with font, position, color, and box controls"
```

---

### Task 6: Update CLI Help Text

**Files:**
- Modify: `src/cli.py` (--caption-style argument)

- [ ] **Step 1: Update CLI help text**

In `src/cli.py`, find the `--caption-style` argument (around line 317) and update the help text:

From:
```python
    gen_parser.add_argument("--caption-style", default="bold_white", help="Caption style preset (default: %(default)s).")
```

To:
```python
    gen_parser.add_argument(
        "--caption-style", default="bold_white",
        help="Caption style preset: bold_white, yellow_highlight, minimal_clean, "
             "word_highlight, big_center_white, big_center_yellow, big_center_highlight, "
             "tiktok_classic, reels_bold, neon_pop, minimal_dark, subtitle_bar "
             "(default: %(default)s).",
    )
```

- [ ] **Step 2: Run full test suite**

Run: `pytest tests/ -v --timeout=30`
Expected: ALL PASS

- [ ] **Step 3: Commit**

```bash
git add src/cli.py
git commit -m "docs(cli): update --caption-style help text with new preset names"
```

---

### Task 7: Update Architecture Docs

**Files:**
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Read current ARCHITECTURE.md captions section**

Read `docs/ARCHITECTURE.md` and find the captions section. Note the current content.

- [ ] **Step 2: Update the captions section**

Add/update the following in the captions section of `docs/ARCHITECTURE.md`:

- Document the 5 new CaptionStyle fields: `back_color`, `border_style`, `bold`, `margin_l`, `margin_r`
- Document the 8 new presets with a brief description of each
- Document `SAFE_ZONE` constants (purpose and values)
- Document `rgb_hex_to_ass()` / `ass_to_rgb_hex()` color conversion helpers
- Document that `CreativeBrief.caption_style` now accepts `str | CaptionStyle`
- Document the caption customization UI expander in Step 1
- Document the override detection flow: preset + overrides → CaptionStyle object → bypasses preset lookup

- [ ] **Step 3: Run full test suite to verify no regressions**

Run: `pytest tests/ -v --timeout=30`
Expected: ALL PASS

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs: update ARCHITECTURE.md with caption expansion — new presets, fields, color helpers, UI editor"
```
