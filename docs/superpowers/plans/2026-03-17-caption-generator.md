# Caption Generator Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CaptionGenerator that produces ASS subtitle files from word-level timestamps with karaoke-style highlighting and configurable styles.

**Architecture:** Single module `src/captions/ass_generator.py` containing `CaptionStyle` dataclass, `CaptionGenerator` class, and three helper functions. Pure string building — no external dependencies. Consumes `WordTimestamp` from the voiceover module.

**Tech Stack:** Python dataclasses, ASS subtitle format, pytest

**Spec:** `docs/superpowers/specs/2026-03-17-caption-generator-design.md`

---

## File Map

| File | Action | Purpose |
|------|--------|---------|
| `src/captions/ass_generator.py` | Create | CaptionStyle, CaptionGenerator, helpers |
| `src/captions/__init__.py` | Modify | Re-export public API |
| `tests/test_captions.py` | Create | 13 tests |

---

### Task 1: Helper functions — `_format_ass_time` and `_position_to_alignment`

**Files:**
- Create: `src/captions/ass_generator.py`
- Create: `tests/test_captions.py`

- [x] **Step 1: Write failing tests for `_format_ass_time` and `_position_to_alignment`**

```python
# tests/test_captions.py
import pytest

from src.captions.ass_generator import _format_ass_time, _position_to_alignment


def test_format_ass_time():
    assert _format_ass_time(0) == "0:00:00.00"
    assert _format_ass_time(1500) == "0:00:01.50"
    assert _format_ass_time(65230) == "0:01:05.23"
    assert _format_ass_time(3661000) == "1:01:01.00"


def test_position_to_alignment_invalid():
    with pytest.raises(ValueError):
        _position_to_alignment("left")
```

- [x] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_captions.py -v`
Expected: FAIL — `ImportError: cannot import name '_format_ass_time'`

- [x] **Step 3: Implement helpers**

```python
# src/captions/ass_generator.py
from __future__ import annotations

from pathlib import Path


def _format_ass_time(ms: int) -> str:
    total_cs = ms // 10
    cc = total_cs % 100
    ss = (ms // 1000) % 60
    mm = (ms // 60000) % 60
    hh = ms // 3600000
    return f"{hh}:{mm:02d}:{ss:02d}.{cc:02d}"


def _position_to_alignment(position: str) -> int:
    mapping = {"bottom": 2, "center": 5, "top": 8}
    if position not in mapping:
        raise ValueError(f"Unknown position: {position!r}. Use 'bottom', 'center', or 'top'.")
    return mapping[position]
```

- [x] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_captions.py -v`
Expected: 2 passed

- [x] **Step 5: Commit**

```bash
git add src/captions/ass_generator.py tests/test_captions.py
git commit -m "feat(captions): add ASS time formatting and position helpers"
```

---

### Task 2: `CaptionStyle` dataclass with presets

**Files:**
- Modify: `src/captions/ass_generator.py`
- Modify: `tests/test_captions.py`

- [x] **Step 1: Write failing tests for CaptionStyle**

```python
# Add to tests/test_captions.py
from src.captions.ass_generator import CaptionStyle


def test_caption_style_defaults():
    style = CaptionStyle()
    assert style.font_name == "Montserrat Bold"
    assert style.font_size == 48
    assert style.primary_color == "&H00FFFFFF"
    assert style.outline_color == "&H00000000"
    assert style.outline_width == 3
    assert style.shadow_depth == 0
    assert style.position == "bottom"
    assert style.margin_v == 60
    assert style.animation == "word"


def test_caption_style_presets():
    assert CaptionStyle.BOLD_WHITE.font_name == "Montserrat Bold"
    assert CaptionStyle.BOLD_WHITE.primary_color == "&H00FFFFFF"

    assert CaptionStyle.YELLOW_HIGHLIGHT.primary_color == "&H0000FFFF"
    assert CaptionStyle.YELLOW_HIGHLIGHT.outline_width == 4
    assert CaptionStyle.YELLOW_HIGHLIGHT.position == "center"
    assert CaptionStyle.YELLOW_HIGHLIGHT.font_size == 52

    assert CaptionStyle.MINIMAL_CLEAN.outline_width == 0
    assert CaptionStyle.MINIMAL_CLEAN.shadow_depth == 0
    assert CaptionStyle.MINIMAL_CLEAN.font_size == 36
    assert CaptionStyle.MINIMAL_CLEAN.margin_v == 40
```

- [x] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_captions.py::test_caption_style_defaults tests/test_captions.py::test_caption_style_presets -v`
Expected: FAIL — `ImportError: cannot import name 'CaptionStyle'`

- [x] **Step 3: Implement CaptionStyle**

Add to `src/captions/ass_generator.py` after the imports:

```python
from dataclasses import dataclass
from typing import ClassVar


@dataclass
class CaptionStyle:
    font_name: str = "Montserrat Bold"
    font_size: int = 48
    primary_color: str = "&H00FFFFFF"
    outline_color: str = "&H00000000"
    outline_width: int = 3
    shadow_depth: int = 0
    position: str = "bottom"
    margin_v: int = 60
    animation: str = "word"

    BOLD_WHITE: ClassVar[CaptionStyle]
    YELLOW_HIGHLIGHT: ClassVar[CaptionStyle]
    MINIMAL_CLEAN: ClassVar[CaptionStyle]


CaptionStyle.BOLD_WHITE = CaptionStyle()
CaptionStyle.YELLOW_HIGHLIGHT = CaptionStyle(
    primary_color="&H0000FFFF",
    outline_width=4,
    position="center",
    font_size=52,
)
CaptionStyle.MINIMAL_CLEAN = CaptionStyle(
    font_size=36,
    outline_width=0,
    shadow_depth=0,
    margin_v=40,
)
```

- [x] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_captions.py -v`
Expected: 4 passed

- [x] **Step 5: Commit**

```bash
git add src/captions/ass_generator.py tests/test_captions.py
git commit -m "feat(captions): add CaptionStyle dataclass with presets"
```

---

### Task 3: `_group_words` helper

**Files:**
- Modify: `src/captions/ass_generator.py`
- Modify: `tests/test_captions.py`

- [x] **Step 1: Write failing tests for `_group_words`**

```python
# Add to tests/test_captions.py
from src.voiceover.elevenlabs_tts import WordTimestamp
from src.captions.ass_generator import _group_words


def _make_timestamps(n: int) -> list[WordTimestamp]:
    """Create n dummy WordTimestamps spaced 100ms apart."""
    return [
        WordTimestamp(word=f"word{i}", start_ms=i * 100, end_ms=(i + 1) * 100)
        for i in range(n)
    ]


def test_group_words_basic():
    ts = _make_timestamps(10)
    groups = _group_words(ts)
    assert len(groups) == 3
    assert len(groups[0]) == 4
    assert len(groups[1]) == 4
    assert len(groups[2]) == 2


def test_group_words_single():
    ts = _make_timestamps(1)
    groups = _group_words(ts)
    assert len(groups) == 1
    assert len(groups[0]) == 1


def test_group_words_exact_multiple():
    ts = _make_timestamps(8)
    groups = _group_words(ts, max_words=4)
    assert len(groups) == 2
    assert len(groups[0]) == 4
    assert len(groups[1]) == 4
```

- [x] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_captions.py::test_group_words_basic -v`
Expected: FAIL — `ImportError: cannot import name '_group_words'`

- [x] **Step 3: Implement `_group_words`**

Add to `src/captions/ass_generator.py` (import `WordTimestamp` at top under `TYPE_CHECKING`):

```python
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.voiceover.elevenlabs_tts import WordTimestamp


def _group_words(
    word_timestamps: list[WordTimestamp],
    max_words: int = 4,
) -> list[list[WordTimestamp]]:
    groups: list[list[WordTimestamp]] = []
    for i in range(0, len(word_timestamps), max_words):
        groups.append(word_timestamps[i : i + max_words])
    return groups
```

Note: `WordTimestamp` is imported at runtime in the function body is not needed — it's only used for type hints. The actual import is under `TYPE_CHECKING`. At runtime, the list just contains objects — no type check performed.

- [x] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_captions.py -v`
Expected: 7 passed

- [x] **Step 5: Commit**

```bash
git add src/captions/ass_generator.py tests/test_captions.py
git commit -m "feat(captions): add word grouping helper"
```

---

### Task 4: `CaptionGenerator.generate()` — ASS output

**Files:**
- Modify: `src/captions/ass_generator.py`
- Modify: `tests/test_captions.py`

- [x] **Step 1: Write failing tests for `generate()`**

```python
# Add to tests/test_captions.py
from src.captions.ass_generator import CaptionGenerator


def test_generate_valid_ass():
    ts = _make_timestamps(5)
    gen = CaptionGenerator()
    result = gen.generate(ts)
    assert "[Script Info]" in result
    assert "[V4+ Styles]" in result
    assert "[Events]" in result
    assert "Dialogue:" in result


def test_generate_karaoke_tags():
    ts = [
        WordTimestamp(word="Hello", start_ms=0, end_ms=300),
        WordTimestamp(word="world", start_ms=350, end_ms=650),
    ]
    gen = CaptionGenerator()
    result = gen.generate(ts)
    # 300ms = 30 centiseconds, 300ms = 30 centiseconds
    assert "{\\k30}Hello" in result
    assert "{\\k30}world" in result


def test_generate_custom_style():
    ts = _make_timestamps(2)
    style = CaptionStyle(font_name="Arial", primary_color="&H000000FF")
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    assert "Arial" in result
    assert "&H000000FF" in result


def test_generate_position_center():
    ts = _make_timestamps(2)
    style = CaptionStyle(position="center")
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    # Center = alignment 5. Check it appears in the Style line.
    # Style line fields: ...Alignment,MarginL,MarginR,MarginV,...
    # With alignment=5: ...5,0,0,60,...
    assert ",5,0,0," in result


def test_generate_empty_timestamps():
    gen = CaptionGenerator()
    result = gen.generate([])
    assert "[Script Info]" in result
    assert "[V4+ Styles]" in result
    assert "[Events]" in result
    assert "Dialogue:" not in result
```

- [x] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_captions.py::test_generate_valid_ass -v`
Expected: FAIL — `ImportError: cannot import name 'CaptionGenerator'`

- [x] **Step 3: Implement `CaptionGenerator.generate()`**

Add to `src/captions/ass_generator.py`:

```python
from pathlib import Path


class CaptionGenerator:
    def generate(
        self,
        word_timestamps: list[WordTimestamp],
        style: CaptionStyle | None = None,
    ) -> str:
        if style is None:
            style = CaptionStyle.BOLD_WHITE

        alignment = _position_to_alignment(style.position)
        groups = _group_words(word_timestamps)

        lines: list[str] = []

        # [Script Info]
        lines.append("[Script Info]")
        lines.append("Title: Creative Pipeline Captions")
        lines.append("ScriptType: v4.00+")
        lines.append("PlayResX: 1080")
        lines.append("PlayResY: 1920")
        lines.append("")

        # [V4+ Styles]
        lines.append("[V4+ Styles]")
        lines.append(
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        )
        lines.append(
            f"Style: Default,{style.font_name},{style.font_size},"
            f"{style.primary_color},{style.primary_color},"
            f"{style.outline_color},&H00000000,"
            f"0,0,0,0,100,100,0,0,1,"
            f"{style.outline_width},{style.shadow_depth},{alignment},"
            f"0,0,{style.margin_v},1"
        )
        lines.append("")

        # [Events]
        lines.append("[Events]")
        lines.append("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text")

        for group in groups:
            start = _format_ass_time(group[0].start_ms)
            end = _format_ass_time(group[-1].end_ms)

            if style.animation == "word":
                text_parts = []
                for wt in group:
                    duration_cs = int((wt.end_ms - wt.start_ms) / 10)
                    text_parts.append(f"{{\\k{duration_cs}}}{wt.word}")
                text = " ".join(text_parts)
            else:
                text = " ".join(wt.word for wt in group)

            lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}")

        return "\n".join(lines) + "\n"
```

- [x] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_captions.py -v`
Expected: 12 passed

- [x] **Step 5: Commit**

```bash
git add src/captions/ass_generator.py tests/test_captions.py
git commit -m "feat(captions): implement CaptionGenerator.generate() with karaoke tags"
```

---

### Task 5: `CaptionGenerator.save()` and module exports

**Files:**
- Modify: `src/captions/ass_generator.py`
- Modify: `src/captions/__init__.py`
- Modify: `tests/test_captions.py`

- [x] **Step 1: Write failing test for `save()`**

```python
# Add to tests/test_captions.py

def test_save_writes_file(tmp_path):
    gen = CaptionGenerator()
    content = gen.generate(_make_timestamps(3))
    out = tmp_path / "subs" / "test.ass"
    result = gen.save(content, out)
    assert result == out
    assert out.exists()
    assert out.read_text(encoding="utf-8") == content
```

- [x] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_captions.py::test_save_writes_file -v`
Expected: FAIL — `AttributeError: 'CaptionGenerator' object has no attribute 'save'`

- [x] **Step 3: Implement `save()` and update `__init__.py`**

Add to `CaptionGenerator` class in `src/captions/ass_generator.py`:

```python
    def save(self, ass_content: str, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(ass_content, encoding="utf-8")
        return output_path
```

Update `src/captions/__init__.py`:

```python
from src.captions.ass_generator import CaptionGenerator, CaptionStyle

__all__ = ["CaptionGenerator", "CaptionStyle"]
```

- [x] **Step 4: Run all tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_captions.py -v`
Expected: 13 passed

- [x] **Step 5: Run full test suite**

Run: `.venv/bin/python -m pytest -v`
Expected: All tests pass (42 existing + 13 new = 55 total)

- [x] **Step 6: Commit**

```bash
git add src/captions/ass_generator.py src/captions/__init__.py tests/test_captions.py
git commit -m "feat(captions): add save() method and module exports"
```

---

### Task 6: Update ARCHITECTURE.md

**Files:**
- Modify: `docs/ARCHITECTURE.md`

- [x] **Step 1: Update the captions section**

In `docs/ARCHITECTURE.md`, replace the captions skeleton section with:

```markdown
### captions

- **Path:** `src/captions/`
- **Status:** Implemented
- **Purpose:** Generate ASS (Advanced SubStation Alpha) subtitle files from word-level timestamps with configurable styles and karaoke-style word highlighting.
- **Key classes:**
  - `CaptionGenerator` — Main class. `generate(word_timestamps, style)` builds a complete ASS subtitle string with karaoke `\k` tags. `save(ass_content, output_path)` writes to file.
  - `CaptionStyle` — Dataclass for styling: font, colors, outline, position, animation mode. Includes presets: `BOLD_WHITE`, `YELLOW_HIGHLIGHT`, `MINIMAL_CLEAN`.
- **Config:** No config needed — pure string building, no external dependencies.
```

Update the Key Files table to add:
```
| `src/captions/ass_generator.py` | CaptionGenerator, CaptionStyle, ASS helpers |
```

Update the Testing section to add:
```
- `src/captions/ass_generator.py` — covered by `tests/test_captions.py`:
  - Unit: CaptionStyle defaults and presets, word grouping, time formatting, position mapping.
  - Integration: ASS output validation, karaoke tags, custom styles, save to file.
```

- [x] **Step 2: Commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs: update architecture with captions module"
```
