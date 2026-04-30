# Sub-spec 04 — Pantone cards (port from POC)

**Parent:** `00-architecture.md`
**Module:** `src/smm/overlays/pantone_card.py`
**Replaces:** `scripts/generate_pantone_card.py`

## Goal

Render Pantone-style color cards as PNGs. Used by the compositor as the "back" overlay layer (cards behind the speaker). Keep the existing visual design — porting only.

## Public API

```python
# src/smm/overlays/pantone_card.py

def render_card(
    hex_color: str,
    label: str,
    code: str | None = None,
    size: tuple[int, int] = (1080, 1350),
) -> Image.Image:
    """Render a single Pantone card. Returns RGB PIL image — caller chooses
    whether to save it. Raises ValueError on bad hex.
    """

def render_segment_back_overlay(
    *,
    base: str,
    contrast: str,
    palette: Palette,
    canvas_size: tuple[int, int] = (1080, 1920),
    cards_dir: Path = CARDS_DIR,
    card_size: tuple[int, int] = (380, 530),
) -> Image.Image:
    """Render the base+contrast card pair on a transparent RGBA canvas at the
    positions used in the POC (base left + slight CCW rotation, contrast right
    + slight CW rotation). Reads pre-rendered card PNGs from `cards_dir`; falls
    back to inline `render_card` if a card PNG is missing.

    Raises:
        UnknownColorError: base or contrast not in palette.
    """
```

## Source

Port `scripts/generate_pantone_card.py` (PIL-based, 219 LOC). Keep the visual design (typography, swatch placement, brand-mark styling) byte-identical so existing reel renders match. Refactor for testability:

- Pull palette lookup from `src/smm/pantone.py` (single source of truth, also used by extractor).
- Make canvas size and font paths injectable.
- Drop the CLI shim from the original script — `scripts/generate_pantone_card.py` becomes a 5-line wrapper that calls `render_card`.

## Color source

The SMM canonical palette is `assets/smm/palette.json` (12 curated colors, used by the Brief schema and extractor for strict validation). Keys are slug names matching the POC's HEX dict (`"red"`, `"pink"`, `"black"`, etc.); values are hex strings.

The broader `assets/smm/pantone_colors.json` (~200 colors) is a separate gallery file used only by the standalone `scripts/generate_pantone_card.py` for ad-hoc card rendering — NOT consumed by the SMM pipeline.

## Tests

Bootstrap tests at `tests/test_smm_pantone_card.py`:
- `test_render_card_returns_rgb_image`
- `test_render_card_with_code`
- `test_render_card_invalid_hex_raises`
- `test_render_segment_back_overlay_canvas_and_alpha`
- `test_render_segment_back_overlay_unknown_color_raises`
- `test_render_segment_back_overlay_writes_png`

A visual-regression snapshot test (golden PNG byte-equivalence) is captured in the bootstrap watch list — recommended before sub-spec 5 (Gemini recolor) lands so model recoloring can't silently shift card visuals.

## Out of scope

- New card designs / variations — sub-spec 06 (compositor) can introduce style variants if needed.
- Color-card animation (e.g., subtle scale pulse during a segment) — would belong in compositor's filter graph, not the PIL renderer.
