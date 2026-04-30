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
    color_name: str,
    out_path: Path,
    *,
    rotation_deg: float = 0.0,
    size: tuple[int, int] = (640, 800),
) -> Path:
    """Render a single Pantone card to PNG (RGBA).

    Raises:
        UnknownColorError: color_name not in pantone_colors.json.
    """

def render_segment_back_overlay(
    base_color: str,
    contrast_color: str,
    out_path: Path,
    canvas_size: tuple[int, int] = (1080, 1920),
) -> Path:
    """Render the base+contrast card pair on a transparent canvas at the
    positions used in the POC (base left + slight CCW rotation, contrast
    right + slight CW rotation).
    """
```

## Source

Port `scripts/generate_pantone_card.py` (PIL-based, 219 LOC). Keep the visual design (typography, swatch placement, brand-mark styling) byte-identical so existing reel renders match. Refactor for testability:

- Pull palette lookup from `src/smm/pantone.py` (single source of truth, also used by extractor).
- Make canvas size and font paths injectable.
- Drop the CLI shim from the original script — `scripts/generate_pantone_card.py` becomes a 5-line wrapper that calls `render_card`.

## Color source

`assets/smm/pantone_colors.json` — same file used by extractor for validation. Keys are color names (e.g., `"red"`, `"kentucky-blue"`, `"very_peri"`); values are `{ "hex": "#RRGGBB", "name_display": "Red", "code": "PANTONE 18-1664" }` or similar (existing structure).

## Tests

```
tests/test_pantone_card.py
  - test_render_card_writes_png
  - test_render_card_unknown_color_raises
  - test_render_segment_back_overlay_canvas_size_and_alpha
  - test_render_card_visual_snapshot                # golden image diff
```

Snapshot test uses `assets/smm/test_fixtures/pantone_red_golden.png` to catch accidental visual regressions. Update via `pytest --snapshot-update`.

## Out of scope

- New card designs / variations — sub-spec 06 (compositor) can introduce style variants if needed.
- Color-card animation (e.g., subtle scale pulse during a segment) — would belong in compositor's filter graph, not the PIL renderer.
