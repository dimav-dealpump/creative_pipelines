# Caption Generator Design

**Status:** Implemented (2026-03-17)

## Summary

`CaptionGenerator` in `src/captions/ass_generator.py` — a class that generates ASS (Advanced SubStation Alpha) subtitle content from word-level timestamps, with configurable styles and karaoke-style word highlighting.

## Data Model

```python
@dataclass
class CaptionStyle:
    font_name: str = "Montserrat Bold"
    font_size: int = 48
    primary_color: str = "&H00FFFFFF"    # ASS color format, white
    highlight_color: str | None = None   # karaoke highlight color; None = same as primary
    outline_color: str = "&H00000000"    # black
    outline_width: int = 3
    shadow_depth: int = 0
    position: str = "bottom"             # bottom / center / top
    margin_v: int = 350                  # safe zone for TikTok/Meta ads (above bottom UI)
    animation: str = "word"              # word = highlight current word, karaoke-style
```

Presets are class constants defined after the class body using `ClassVar`:

- `BOLD_WHITE` — defaults (white text, black outline, size 48, bottom, margin_v 350)
- `YELLOW_HIGHLIGHT` — yellow primary (`&H0000FFFF`), outline width 4, bottom position, size 52
- `MINIMAL_CLEAN` — white text, no outline (width 0), no shadow, size 36, bottom
- `WORD_HIGHLIGHT` — white text with yellow highlight (`highlight_color=&H0000FFFF`), outline width 4. Current word turns yellow during karaoke, rest stays white.

Custom styles: users create `CaptionStyle` instances directly with any values. No registry needed.

## Class: CaptionGenerator

### generate()

```python
def generate(
    self,
    word_timestamps: list[WordTimestamp],
    style: CaptionStyle | None = None,
) -> str:
```

Returns a complete ASS subtitle string.

**Flow:**

1. Use `CaptionStyle.BOLD_WHITE` if `style` is `None`.
2. Group words into subtitle lines via `_group_words(word_timestamps)`.
3. Build ASS string with three sections:
   - `[Script Info]` — title, script type, resolution (PlayResX=1080, PlayResY=1920 for vertical video).
   - `[V4+ Styles]` — single style `Default` using values from `CaptionStyle`. Position is encoded via ASS alignment in the style's `Alignment` field.
   - `[Events]` — one `Dialogue` line per word group. Each line spans from first word's `start_ms` to last word's `end_ms`.
4. Return the assembled string.

**Position mapping:**

| position | ASS Alignment | Meaning |
|----------|--------------|---------|
| `"bottom"` | `2` (`\an2`) | Bottom center |
| `"center"` | `5` (`\an5`) | Middle center |
| `"top"` | `8` (`\an8`) | Top center |

**Karaoke tags (animation="word"):**

Uses `\k` (simple karaoke wipe) — not `\K`, `\kf`, or `\ko` variants.

For each word in a dialogue line, prepend `{\kN}` where N is the word's duration in centiseconds: `int((end_ms - start_ms) / 10)`.

Example dialogue text: `{\k29}Black {\k31}Friday {\k28}deals {\k10}are`

**Animation values:** `"word"` is the only currently supported animation mode. Any other value (including `"none"`) emits plain text without `\k` tags. No validation — unknown values are treated as plain text silently.

**ASS time format:** `H:MM:SS.cc` (hours, minutes, seconds, centiseconds).

Decomposition from milliseconds:
```
total_cs = ms // 10
cc = total_cs % 100
ss = (ms // 1000) % 60
mm = (ms // 60000) % 60
hh = ms // 3600000
```

Example: `1500 ms` → `0:00:01.50`, `65230 ms` → `0:01:05.23`.

**ASS Style line format:**

```
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Montserrat Bold,48,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,3,0,2,0,0,350,1
```

Field mapping: `font_name` → Fontname, `font_size` → Fontsize, `primary_color` → PrimaryColour (or SecondaryColour when `highlight_color` is set), `highlight_color` → PrimaryColour (when set; enables karaoke color change), `outline_color` → OutlineColour, `outline_width` → Outline, `shadow_depth` → Shadow, `margin_v` → MarginV, position → Alignment (via `_position_to_alignment`).

**Highlight color logic:** When `highlight_color` is set, ASS PrimaryColour = `highlight_color` and SecondaryColour = `primary_color`. The `\k` karaoke tag transitions each word from SecondaryColour (base) to PrimaryColour (highlight). When `highlight_color` is `None`, both ASS colours equal `primary_color` (no visible color change).

**Empty timestamps:** return a valid ASS string with headers but no `Dialogue` lines.

### save()

```python
def save(self, ass_content: str, output_path: Path) -> Path:
```

1. Create parent directories: `output_path.parent.mkdir(parents=True, exist_ok=True)`.
2. Write `ass_content` to `output_path` with UTF-8 encoding.
3. Return `output_path`.

## Helper Functions

Module-level helpers extracted for testability:

- `_group_words(word_timestamps: list[WordTimestamp], max_words: int = 4) -> list[list[WordTimestamp]]` — splits word timestamps into groups of up to `max_words`. Each group becomes one subtitle event.
- `_format_ass_time(ms: int) -> str` — converts milliseconds to ASS time format `H:MM:SS.cc`.
- `_position_to_alignment(position: str) -> int` — maps position string to ASS alignment number. Raises `ValueError` for unknown position values.

## File Structure

- `src/captions/ass_generator.py` — `CaptionStyle`, `CaptionGenerator`, helper functions
- `src/captions/__init__.py` — re-exports `CaptionGenerator`, `CaptionStyle`
- `tests/test_captions.py` — all tests

## Dependencies

No new dependencies. ASS is a text format — pure string building.

## Tests (`tests/test_captions.py`)

All tests are pure logic — no mocking, no I/O (except `save` which writes to `tmp_path`). Module-private helpers (`_group_words`, `_format_ass_time`, `_position_to_alignment`) are imported directly in tests. 15 tests:

**Unit tests:**
1. **test_caption_style_defaults** — verify default field values
2. **test_caption_style_presets** — `BOLD_WHITE`, `YELLOW_HIGHLIGHT`, `MINIMAL_CLEAN` have expected values
3. **test_group_words_basic** — 10 words grouped into [4, 4, 2]
4. **test_group_words_single** — single word returns one group of one
5. **test_group_words_exact_multiple** — 8 words with max 4 returns [4, 4]
6. **test_format_ass_time** — milliseconds to `H:MM:SS.cc` conversion

**Integration tests:**
7. **test_generate_valid_ass** — output contains `[Script Info]`, `[V4+ Styles]`, `[Events]` sections
8. **test_generate_karaoke_tags** — dialogue lines contain `\k` tags with correct durations
9. **test_generate_custom_style** — custom font name and colors appear in the style line
10. **test_generate_position_center** — center position produces `Alignment: 5`
11. **test_save_writes_file** — writes to `tmp_path`, returns path, content matches
12. **test_generate_empty_timestamps** — returns valid ASS with no dialogue lines
13. **test_position_to_alignment_invalid** — unknown position raises `ValueError`
14. **test_generate_highlight_color** — `highlight_color` produces different PrimaryColour and SecondaryColour in ASS output
15. **test_generate_no_highlight_same_colors** — no `highlight_color` keeps both ASS colours identical
