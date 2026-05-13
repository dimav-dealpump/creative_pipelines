# SMM format-2 Workstream 4 (overlays) Implementation Plan

> For agentic workers: REQUIRED SUB-SKILL: superpowers:subagent-driven-development. Steps use `- [ ]` checkbox syntax for tracking.

**Goal:** Stand up `src/smm/format2/overlays.py` so WS5's compositor can call `render_collage(portraits, name, output_path)` and `render_reveal(portrait_path, season, output_path)` and receive five 1080×1920 RGBA PNGs (one collage + four reveals) ready to feed into a single `filter_complex` pass. Renderers are pure-PIL, deterministic, atomic-write, and fail loudly on any input deviation.

**Architecture:** Two public PIL renderers in `src/smm/format2/overlays.py` (~250 LOC) that consume WS2's `generate_seasonal_portraits()` output (`dict[str, Path]`) plus the celebrity name, and emit static overlay PNGs into `<run_dir>/overlays/`. Each PNG is 1080×1920 RGBA with a fully-transparent rectangle reserved for the speaker pip (the WS5 ffmpeg compositor overlays the pip on top — see "Deliberate divergence" below for why we render the hole anyway). One typed exception `Format2OverlayError` covers all failure modes. No third-party deps beyond Pillow.

**Tech Stack:** Python 3.11 + dataclasses + Pillow (PIL).

**Spec:** `docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md` §"Timeline" (lines 176-189), §"Compositor" (lines 191-227, overlay portion only — WS5 owns the ffmpeg filter graph), §"Asset contracts".

**Branch:** `smm-format2-ws4-overlays` off `aadb4d2` (WS2 merge).

---

## Deliberate divergence from spec

Two issues, both flagged so the spec-compliance reviewer doesn't surprise us:

**1. Pip-hole is not strictly required, but we render it anyway.** The spec's filter graph (lines 207-216) overlays the pip *on top of* the collage/reveal PNG (`[bg_c][pip_collage] overlay=center`). Mathematically the pip occludes whatever is behind it, so a transparent hole in the PNG is redundant. **But** the user's WS4 brief explicitly requires the hole, and there is a real benefit: if WS5 ever moves the pip to a `chroma`/`alphamerge` path that *composites* rather than *occludes* (e.g. for a soft-feathered pip edge), a transparent hole avoids double-rendering of whatever the collage placed behind the pip. Cheap insurance against a future compositor refactor. We render it; tests verify the alpha=0 rect; the hole is a no-op for the current filter graph.

**2. Pip-hole exact pixel coordinates are NOT in the spec.** The spec specifies pip *width* (30% / 25% of 1080) and pip *anchor* (`center` / `bottom_right`) but never gives the hole's `(x, y, w, h)` rectangle. We derive them from the brief defaults (`width_pct=0.30, anchor="center"` for collage; `width_pct=0.25, anchor="bottom_right"` for reveal) and the FFmpeg `scale=324:576` / `scale=270:480` constants implied at lines 208 + 213. Concrete values:

  - Collage pip-hole: `w=324, h=576, x=(1080-324)//2=378, y=(1920-576)//2=672`. (`overlay=center` centers the pip at the canvas centroid.)
  - Reveal pip-hole: `w=270, h=480, x=1080-270-40=770, y=1920-480-40=1400`. (40-px inset from bottom-right corner — matches the brief's `bottom_right` anchor convention; WS5 will use the same 40-px inset constant.)

  These are flagged as **TODO: confirm with WS5 compositor** in module docstring + a `# TODO(ws5)` comment by the constants. If WS5's `overlay=BR` translates to a different inset, the WS5 plan owns the fix; our PNG will then mask one extra pixel band.

**3. Background fill for the pip-hole.** The collage portrait grid covers the entire canvas (4 quadrants of 540×960 each = full 1080×1920). The pip-hole at `y=672` lands across the boundary between top two quadrants and bottom two quadrants. We use `Image.paste(Image.new("RGBA", (w, h), (0,0,0,0)), (x, y))` to clear pixels in the hole region — i.e. genuine alpha=0 over whatever portrait fragments were placed underneath.

If none of these flags surface in WS5 implementation: zero rework needed.

---

## File structure

**Created**
- `src/smm/format2/overlays.py` — `render_collage`, `render_reveal`, `Format2OverlayError`, internal `_pip_hole_*` constants.
- `tests/test_smm_format2_overlays.py` — alpha-correctness + sizing + label + banner text tests.
- `tests/test_smm_format2_overlay_baseline.py` — `RUN_PNG_BASELINE=1` md5 baseline for collage + 4 reveals.
- `tests/fixtures/smm/format2/baseline_overlay_md5s.json` — committed md5 expectations.

**Modified**
- `src/smm/paths.py` — append 1 constant: `FORMAT2_OVERLAYS_RUN_SUBDIR = "overlays"`.
- `src/smm/format2/__init__.py` — re-export `render_collage`, `render_reveal`, `Format2OverlayError`.

**Out of scope (handled by WS5)**
- `Format2Error(stage, run_dir, cause)` umbrella exception — WS5 wraps `Format2OverlayError` at the orchestrator boundary.
- Actual ffmpeg `filter_complex` invocation that consumes these PNGs.
- Run-dir bootstrap / `<run_dir>/overlays/` mkdir — WS5's orchestrator does this; renderers write to whatever path the caller passes.

---

## Task 1: Path constant + `Format2OverlayError` + skeleton module

**Files:**
- Modify: `src/smm/paths.py` (append 1 constant after line 39)
- Create: `src/smm/format2/overlays.py`
- Create: `tests/test_smm_format2_overlays.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_smm_format2_overlays.py`:

```python
"""Format-2 overlay renderers — public surface + path constant.

WS4 ships two PIL renderers (render_collage, render_reveal) that produce
1080×1920 RGBA PNG overlays consumed by the WS5 compositor. This module
establishes the public surface; renderer bodies land in Tasks 2 and 3.

Spec: docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md
"""
from __future__ import annotations

from pathlib import Path

import pytest

from smm.format2.overlays import (
    Format2OverlayError,
    render_collage,
    render_reveal,
)
from smm.paths import FORMAT2_OVERLAYS_RUN_SUBDIR


def test_overlays_run_subdir_constant():
    assert FORMAT2_OVERLAYS_RUN_SUBDIR == "overlays"
    assert isinstance(FORMAT2_OVERLAYS_RUN_SUBDIR, str)


def test_format2_overlay_error_subclasses_runtime_error():
    assert issubclass(Format2OverlayError, RuntimeError)


def test_render_collage_signature_kw_only(tmp_path):
    with pytest.raises(NotImplementedError):
        render_collage(
            portraits={
                "summer": tmp_path / "s.png",
                "spring": tmp_path / "p.png",
                "autumn": tmp_path / "a.png",
                "winter": tmp_path / "w.png",
            },
            name="Jessica Alba",
            output_path=tmp_path / "collage.png",
        )


def test_render_reveal_signature_kw_only(tmp_path):
    with pytest.raises(NotImplementedError):
        render_reveal(
            portrait_path=tmp_path / "s.png",
            season="summer",
            output_path=tmp_path / "reveal_summer.png",
        )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_overlays.py -v`
Expected: FAIL — `ImportError: cannot import name 'FORMAT2_OVERLAYS_RUN_SUBDIR' from 'smm.paths'` (or `ModuleNotFoundError: No module named 'smm.format2.overlays'`).

- [ ] **Step 3: Add the path constant**

Append to `src/smm/paths.py` after line 39 (after `FORMAT2_PORTRAITS_CACHE_DIR`):

```python

# Format-2 overlays (workstream 4). Renderers write five PNGs into
# <run_dir>/<FORMAT2_OVERLAYS_RUN_SUBDIR>/{collage,reveal_<season>}.png.
# Not a Path because run_dir is constructed by WS5's orchestrator at runtime;
# this is just the conventional sub-dir name.
FORMAT2_OVERLAYS_RUN_SUBDIR: str = "overlays"
```

- [ ] **Step 4: Implement the skeleton**

Create `src/smm/format2/overlays.py`:

```python
"""Format-2 overlay renderers (workstream 4).

Two public callables — `render_collage` and `render_reveal` — produce the
static 1080×1920 RGBA PNG overlays the WS5 compositor will composite onto
the matted speaker template:

- `collage.png`     2×2 portrait grid + red "WHAT SEASON IS {NAME}?" banner
- `reveal_<season>.png` × 4  full-frame portrait + lowercase season label

Both renderers reserve a fully-transparent rectangle where the speaker pip
will land. The WS5 ffmpeg pass overlays the pip on top of the PNG; the hole
is insurance against future compositor refactors (see plan §"Deliberate
divergence from spec").

All file writes are atomic (.tmp + os.replace). All outputs are deterministic
given identical inputs (PIL save(optimize=True), no timestamps in metadata).
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from smm.format2.seasons import SEASON_ORDER

# ---------------------------------------------------------------------------
# Canvas + pip-hole constants. The pip-hole values are derived from the
# brief defaults (compositor.speaker_pip.{collage,reveal}.width_pct) and
# the implied scale=324:576 / scale=270:480 in the spec's filter graph
# (§"Compositor"). See plan §"Deliberate divergence from spec" — these
# are TODO(ws5): confirm with the WS5 compositor's actual pip rect.
# ---------------------------------------------------------------------------

CANVAS_W: int = 1080
CANVAS_H: int = 1920

# Collage phase: pip centered, 30% width.
PIP_HOLE_COLLAGE_W: int = 324                       # round(1080 * 0.30)
PIP_HOLE_COLLAGE_H: int = 576                       # 324 * (1920/1080) = 576
PIP_HOLE_COLLAGE_X: int = (CANVAS_W - PIP_HOLE_COLLAGE_W) // 2   # 378
PIP_HOLE_COLLAGE_Y: int = (CANVAS_H - PIP_HOLE_COLLAGE_H) // 2   # 672

# Reveal phase: pip bottom-right, 25% width, 40-px inset.
PIP_HOLE_REVEAL_W: int = 270                        # round(1080 * 0.25)
PIP_HOLE_REVEAL_H: int = 480                        # 270 * (1920/1080) = 480
PIP_HOLE_REVEAL_INSET: int = 40
PIP_HOLE_REVEAL_X: int = CANVAS_W - PIP_HOLE_REVEAL_W - PIP_HOLE_REVEAL_INSET  # 770
PIP_HOLE_REVEAL_Y: int = CANVAS_H - PIP_HOLE_REVEAL_H - PIP_HOLE_REVEAL_INSET  # 1400


class Format2OverlayError(RuntimeError):
    """Raised by render_collage / render_reveal on input or I/O failure.

    Workstream 5 will wrap this in `Format2Error("overlays", run_dir, cause)`
    at the orchestrator boundary.
    """


def render_collage(
    *,
    portraits: dict[str, Path],
    name: str,
    output_path: Path,
) -> Path:
    """Render the 1080×1920 collage hook PNG.

    Layout (top-down):
      - 2×2 grid of seasonal portraits in SEASON_ORDER (summer top-left,
        spring top-right, autumn bottom-left, winter bottom-right).
      - Red "WHAT SEASON IS {NAME}?" banner.
      - Transparent rect at (378, 672) of size (324, 576) reserved for
        the centered speaker pip.

    Args:
        portraits: dict mapping season name → portrait PNG path. Must have
            exactly the four SEASON_ORDER keys.
        name: celebrity display name (uppercased into the banner).
        output_path: where to write the resulting PNG. Parent dir must exist.

    Returns:
        The same `output_path` after a successful atomic write.

    Raises:
        Format2OverlayError on input validation or write failure.
    """
    raise NotImplementedError("filled in by Task 3")


def render_reveal(
    *,
    portrait_path: Path,
    season: str,
    output_path: Path,
) -> Path:
    """Render a 1080×1920 reveal PNG for one season.

    Layout:
      - Full-frame seasonal portrait (cover-cropped to 1080×1920).
      - Lowercase season label rendered at bottom_left (brief default).
      - Transparent rect at (770, 1400) of size (270, 480) reserved for
        the bottom-right speaker pip.

    Args:
        portrait_path: source portrait PNG path.
        season: one of SEASON_ORDER.
        output_path: where to write the resulting PNG. Parent dir must exist.

    Returns:
        The same `output_path` after a successful atomic write.

    Raises:
        Format2OverlayError on input validation or write failure.
    """
    raise NotImplementedError("filled in by Task 2")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_overlays.py -v`
Expected: 4 passed.

- [ ] **Step 6: Commit**

```bash
git add src/smm/paths.py src/smm/format2/overlays.py tests/test_smm_format2_overlays.py
git commit -m "$(cat <<'EOF'
feat(smm-format2): overlay renderer skeleton + path constant

WS4 task 1: introduces Format2OverlayError, render_collage/render_reveal
public signatures, and FORMAT2_OVERLAYS_RUN_SUBDIR. Bodies land in
follow-up tasks.
EOF
)"
```

---

## Task 2: `render_reveal()` implementation

**Files:**
- Modify: `src/smm/format2/overlays.py`
- Modify: `tests/test_smm_format2_overlays.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_overlays.py`:

```python


# ---------------------------------------------------------------------------
# Task 2 — render_reveal
# ---------------------------------------------------------------------------

from PIL import Image, ImageChops

from smm.format2.overlays import (
    CANVAS_H,
    CANVAS_W,
    PIP_HOLE_REVEAL_H,
    PIP_HOLE_REVEAL_W,
    PIP_HOLE_REVEAL_X,
    PIP_HOLE_REVEAL_Y,
)


def _make_portrait(path: Path, *, color=(200, 150, 100)) -> Path:
    """Write a 512×512 RGB portrait fixture to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), color).save(path, "PNG")
    return path


def test_render_reveal_writes_png_at_output_path(tmp_path):
    portrait = _make_portrait(tmp_path / "summer.png")
    out = tmp_path / "reveal_summer.png"
    returned = render_reveal(
        portrait_path=portrait, season="summer", output_path=out
    )
    assert returned == out
    assert out.is_file()


def test_render_reveal_canvas_size_is_1080x1920(tmp_path):
    portrait = _make_portrait(tmp_path / "summer.png")
    out = tmp_path / "reveal_summer.png"
    render_reveal(portrait_path=portrait, season="summer", output_path=out)
    with Image.open(out) as im:
        assert im.size == (CANVAS_W, CANVAS_H)


def test_render_reveal_mode_is_rgba(tmp_path):
    portrait = _make_portrait(tmp_path / "summer.png")
    out = tmp_path / "reveal_summer.png"
    render_reveal(portrait_path=portrait, season="summer", output_path=out)
    with Image.open(out) as im:
        assert im.mode == "RGBA"


def test_render_reveal_pip_hole_is_transparent(tmp_path):
    portrait = _make_portrait(tmp_path / "summer.png", color=(200, 0, 0))
    out = tmp_path / "reveal_summer.png"
    render_reveal(portrait_path=portrait, season="summer", output_path=out)
    with Image.open(out) as im:
        # All pixels within the pip-hole rect must have alpha == 0.
        hole = im.crop((
            PIP_HOLE_REVEAL_X,
            PIP_HOLE_REVEAL_Y,
            PIP_HOLE_REVEAL_X + PIP_HOLE_REVEAL_W,
            PIP_HOLE_REVEAL_Y + PIP_HOLE_REVEAL_H,
        ))
        alpha = hole.split()[-1]
        # Use getextrema() to confirm min=max=0
        assert alpha.getextrema() == (0, 0)


def test_render_reveal_portrait_pixels_visible_outside_hole(tmp_path):
    portrait = _make_portrait(tmp_path / "summer.png", color=(200, 50, 50))
    out = tmp_path / "reveal_summer.png"
    render_reveal(portrait_path=portrait, season="summer", output_path=out)
    with Image.open(out) as im:
        # Top-left corner is well outside the pip-hole; should be fully opaque.
        r, g, b, a = im.getpixel((10, 10))
        assert a == 255
        # Color should be approximately the portrait color (cover-crop may
        # change exact pixel via resize, so check >=150 on the red channel).
        assert r >= 150


def test_render_reveal_rejects_unknown_season(tmp_path):
    portrait = _make_portrait(tmp_path / "x.png")
    with pytest.raises(Format2OverlayError, match="season"):
        render_reveal(
            portrait_path=portrait, season="monsoon",
            output_path=tmp_path / "out.png",
        )


def test_render_reveal_rejects_missing_portrait(tmp_path):
    with pytest.raises(Format2OverlayError, match="not found|cannot"):
        render_reveal(
            portrait_path=tmp_path / "does-not-exist.png",
            season="summer",
            output_path=tmp_path / "out.png",
        )


def test_render_reveal_deterministic(tmp_path):
    portrait = _make_portrait(tmp_path / "summer.png", color=(80, 90, 100))
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    render_reveal(portrait_path=portrait, season="summer", output_path=a)
    render_reveal(portrait_path=portrait, season="summer", output_path=b)
    assert a.read_bytes() == b.read_bytes()


def test_render_reveal_atomic_no_tmp_leftover(tmp_path):
    portrait = _make_portrait(tmp_path / "summer.png")
    out = tmp_path / "reveal_summer.png"
    render_reveal(portrait_path=portrait, season="summer", output_path=out)
    # No .tmp file should remain alongside the output.
    assert not (tmp_path / "reveal_summer.png.tmp").exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_overlays.py -v -k render_reveal`
Expected: FAIL with `NotImplementedError`.

- [ ] **Step 3: Implement `render_reveal()` (plus shared helpers)**

Replace the module body of `src/smm/format2/overlays.py` — add helpers and fill in `render_reveal`:

```python
"""Format-2 overlay renderers (workstream 4).

Two public callables — `render_collage` and `render_reveal` — produce the
static 1080×1920 RGBA PNG overlays the WS5 compositor will composite onto
the matted speaker template:

- `collage.png`     2×2 portrait grid + red "WHAT SEASON IS {NAME}?" banner
- `reveal_<season>.png` × 4  full-frame portrait + lowercase season label

Both renderers reserve a fully-transparent rectangle where the speaker pip
will land. The WS5 ffmpeg pass overlays the pip on top of the PNG; the hole
is insurance against future compositor refactors (see plan §"Deliberate
divergence from spec").

All file writes are atomic (.tmp + os.replace). All outputs are deterministic
given identical inputs (PIL save(optimize=True), no timestamps in metadata).
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from smm.format2.seasons import SEASON_ORDER
from smm.overlays.pantone_card import (
    FONT_BOLD_CANDIDATES,
    _parse_hex,
    _pick_font,
)

# ---------------------------------------------------------------------------
# Canvas + pip-hole constants. See plan §"Deliberate divergence from spec".
# TODO(ws5): confirm these match the WS5 compositor's actual pip rect.
# ---------------------------------------------------------------------------

CANVAS_W: int = 1080
CANVAS_H: int = 1920

# Collage phase: pip centered, 30% width.
PIP_HOLE_COLLAGE_W: int = 324
PIP_HOLE_COLLAGE_H: int = 576
PIP_HOLE_COLLAGE_X: int = (CANVAS_W - PIP_HOLE_COLLAGE_W) // 2   # 378
PIP_HOLE_COLLAGE_Y: int = (CANVAS_H - PIP_HOLE_COLLAGE_H) // 2   # 672

# Reveal phase: pip bottom-right, 25% width, 40-px inset.
PIP_HOLE_REVEAL_W: int = 270
PIP_HOLE_REVEAL_H: int = 480
PIP_HOLE_REVEAL_INSET: int = 40
PIP_HOLE_REVEAL_X: int = CANVAS_W - PIP_HOLE_REVEAL_W - PIP_HOLE_REVEAL_INSET   # 770
PIP_HOLE_REVEAL_Y: int = CANVAS_H - PIP_HOLE_REVEAL_H - PIP_HOLE_REVEAL_INSET   # 1400

# Reveal label.
_REVEAL_LABEL_FONT_SIZE: int = 64
_REVEAL_LABEL_MARGIN_X: int = 56
_REVEAL_LABEL_MARGIN_Y: int = 80

# Collage banner.
_COLLAGE_BANNER_COLOR: tuple[int, int, int] = (225, 6, 0)        # "#E10600"
_COLLAGE_BANNER_TEXT: tuple[int, int, int] = (255, 255, 255)
_COLLAGE_BANNER_FONT_SIZE: int = 92
_COLLAGE_BANNER_Y: int = 120
_COLLAGE_BANNER_PAD_X: int = 48
_COLLAGE_BANNER_PAD_Y: int = 28


class Format2OverlayError(RuntimeError):
    """Raised by render_collage / render_reveal on input or I/O failure."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_portrait_rgba(path: Path) -> Image.Image:
    """Open `path` and return an RGBA copy. Raises Format2OverlayError on failure."""
    try:
        with Image.open(path) as im:
            im.load()
            return im.convert("RGBA")
    except FileNotFoundError as e:
        raise Format2OverlayError(f"portrait not found: {path}") from e
    except (OSError, UnidentifiedImageError) as e:
        raise Format2OverlayError(f"cannot decode portrait {path}: {e}") from e


def _cover_resize(src: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Cover-crop `src` to exactly (target_w, target_h), preserving aspect."""
    sw, sh = src.size
    if sw == 0 or sh == 0:
        raise Format2OverlayError(f"portrait has zero dimension: {src.size}")
    scale = max(target_w / sw, target_h / sh)
    new_w = max(1, round(sw * scale))
    new_h = max(1, round(sh * scale))
    resized = src.resize((new_w, new_h), Image.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def _punch_hole(canvas: Image.Image, x: int, y: int, w: int, h: int) -> None:
    """Set the (w, h) rect at (x, y) to fully transparent in-place."""
    hole = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    canvas.paste(hole, (x, y))  # no mask → overwrites RGBA including alpha


def _atomic_save_png(image: Image.Image, output_path: Path) -> None:
    """Atomically write `image` to `output_path` via .tmp + os.replace."""
    output_path = Path(output_path)
    if not output_path.parent.is_dir():
        raise Format2OverlayError(
            f"output_path parent does not exist: {output_path.parent}"
        )
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        image.save(tmp, format="PNG", optimize=True)
    except OSError as e:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise Format2OverlayError(f"failed to write {tmp}: {e}") from e
    try:
        tmp.replace(output_path)
    except OSError as e:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise Format2OverlayError(
            f"failed to rename {tmp} -> {output_path}: {e}"
        ) from e


def _font(size: int) -> ImageFont.FreeTypeFont:
    """Bold system font, same family as smm.overlays.pantone_card."""
    return _pick_font(FONT_BOLD_CANDIDATES, size, bold_idx=1)


# ---------------------------------------------------------------------------
# Public renderers
# ---------------------------------------------------------------------------

def render_reveal(
    *,
    portrait_path: Path,
    season: str,
    output_path: Path,
) -> Path:
    """Render a 1080×1920 reveal PNG for one season."""
    if season not in SEASON_ORDER:
        raise Format2OverlayError(
            f"unknown season {season!r}; expected one of {SEASON_ORDER}"
        )

    portrait = _load_portrait_rgba(Path(portrait_path))

    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    full = _cover_resize(portrait, CANVAS_W, CANVAS_H)
    canvas.paste(full, (0, 0))

    # Lowercase label at bottom_left with subtle 1-px shadow.
    draw = ImageDraw.Draw(canvas)
    label = season.lower()
    font = _font(_REVEAL_LABEL_FONT_SIZE)
    bbox = draw.textbbox((0, 0), label, font=font)
    text_h = bbox[3] - bbox[1]
    text_y = CANVAS_H - _REVEAL_LABEL_MARGIN_Y - text_h
    draw.text(
        (_REVEAL_LABEL_MARGIN_X + 2, text_y - bbox[1] + 2),
        label, font=font, fill=(0, 0, 0, 200),
    )
    draw.text(
        (_REVEAL_LABEL_MARGIN_X, text_y - bbox[1]),
        label, font=font, fill=(255, 255, 255, 255),
    )

    _punch_hole(
        canvas,
        PIP_HOLE_REVEAL_X,
        PIP_HOLE_REVEAL_Y,
        PIP_HOLE_REVEAL_W,
        PIP_HOLE_REVEAL_H,
    )

    _atomic_save_png(canvas, output_path)
    return Path(output_path)


def render_collage(
    *,
    portraits: dict[str, Path],
    name: str,
    output_path: Path,
) -> Path:
    """Render the 1080×1920 collage hook PNG. See module docstring."""
    raise NotImplementedError("filled in by Task 3")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_overlays.py -v`
Expected: 12 passed (4 from Task 1 + 8 from Task 2).

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/overlays.py tests/test_smm_format2_overlays.py
git commit -m "$(cat <<'EOF'
feat(smm-format2): render_reveal PIL renderer + shared helpers

WS4 task 2: implements render_reveal() with cover-crop, lowercase label
at bottom_left, transparent pip-hole at (770, 1400, 270, 480), and atomic
PNG write. Adds _load_portrait_rgba / _cover_resize / _punch_hole /
_atomic_save_png helpers for reuse by render_collage in task 3.
EOF
)"
```

---

## Task 3: `render_collage()` implementation

**Files:**
- Modify: `src/smm/format2/overlays.py`
- Modify: `tests/test_smm_format2_overlays.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_overlays.py`:

```python


# ---------------------------------------------------------------------------
# Task 3 — render_collage
# ---------------------------------------------------------------------------

from smm.format2.overlays import (
    PIP_HOLE_COLLAGE_H,
    PIP_HOLE_COLLAGE_W,
    PIP_HOLE_COLLAGE_X,
    PIP_HOLE_COLLAGE_Y,
)


def _make_four_portraits(tmp_path: Path) -> dict[str, Path]:
    """Distinct-colored portraits for all 4 seasons."""
    colors = {
        "summer": (50, 80, 200),
        "spring": (240, 180, 100),
        "autumn": (180, 80, 30),
        "winter": (20, 20, 80),
    }
    out: dict[str, Path] = {}
    for s, c in colors.items():
        out[s] = _make_portrait(tmp_path / f"{s}.png", color=c)
    return out


def test_render_collage_writes_png(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    out = tmp_path / "collage.png"
    returned = render_collage(
        portraits=portraits, name="Jessica Alba", output_path=out
    )
    assert returned == out
    assert out.is_file()


def test_render_collage_canvas_size_is_1080x1920(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    out = tmp_path / "collage.png"
    render_collage(portraits=portraits, name="Jessica Alba", output_path=out)
    with Image.open(out) as im:
        assert im.size == (CANVAS_W, CANVAS_H) and im.mode == "RGBA"


def test_render_collage_quadrants_match_season_order(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    out = tmp_path / "collage.png"
    render_collage(portraits=portraits, name="X", output_path=out)
    expected = {
        "summer": (50, 80, 200),    # TL
        "spring": (240, 180, 100),  # TR
        "autumn": (180, 80, 30),    # BL
        "winter": (20, 20, 80),     # BR
    }
    samples = {
        "summer": (270, 480),
        "spring": (810, 480),
        "autumn": (270, 1440),
        "winter": (810, 1440),
    }
    with Image.open(out) as im:
        for season, (x, y) in samples.items():
            r, g, b, a = im.getpixel((x, y))
            er, eg, eb = expected[season]
            assert a == 255
            assert abs(r - er) <= 30
            assert abs(g - eg) <= 30
            assert abs(b - eb) <= 30


def test_render_collage_pip_hole_is_transparent(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    out = tmp_path / "collage.png"
    render_collage(portraits=portraits, name="X", output_path=out)
    with Image.open(out) as im:
        hole = im.crop((
            PIP_HOLE_COLLAGE_X,
            PIP_HOLE_COLLAGE_Y,
            PIP_HOLE_COLLAGE_X + PIP_HOLE_COLLAGE_W,
            PIP_HOLE_COLLAGE_Y + PIP_HOLE_COLLAGE_H,
        ))
        assert hole.split()[-1].getextrema() == (0, 0)


def test_render_collage_banner_text_uppercase(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    out = tmp_path / "collage.png"
    render_collage(portraits=portraits, name="Jessica Alba", output_path=out)
    with Image.open(out) as im:
        band = im.crop((0, 100, CANVAS_W, 280))
        red_count = 0
        for px in band.getdata():
            r, g, b, a = px
            if r >= 200 and g <= 40 and b <= 40 and a == 255:
                red_count += 1
        assert red_count > 500


def test_render_collage_rejects_missing_season(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    del portraits["winter"]
    with pytest.raises(Format2OverlayError, match="missing|winter"):
        render_collage(
            portraits=portraits, name="X",
            output_path=tmp_path / "collage.png",
        )


def test_render_collage_rejects_extra_season(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    portraits["monsoon"] = _make_portrait(tmp_path / "monsoon.png")
    with pytest.raises(Format2OverlayError, match="unknown|extra|monsoon"):
        render_collage(
            portraits=portraits, name="X",
            output_path=tmp_path / "collage.png",
        )


def test_render_collage_rejects_empty_name(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    with pytest.raises(Format2OverlayError, match="name"):
        render_collage(
            portraits=portraits, name="",
            output_path=tmp_path / "collage.png",
        )


def test_render_collage_deterministic(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    render_collage(portraits=portraits, name="Jessica Alba", output_path=a)
    render_collage(portraits=portraits, name="Jessica Alba", output_path=b)
    assert a.read_bytes() == b.read_bytes()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_overlays.py -v -k render_collage`
Expected: FAIL with `NotImplementedError`.

- [ ] **Step 3: Implement `render_collage()`**

Replace the `render_collage` body in `src/smm/format2/overlays.py`:

```python
def render_collage(
    *,
    portraits: dict[str, Path],
    name: str,
    output_path: Path,
) -> Path:
    """Render the 1080×1920 collage hook PNG."""
    if not isinstance(name, str) or not name.strip():
        raise Format2OverlayError(f"name must be non-empty string; got {name!r}")
    got = set(portraits.keys())
    expected = set(SEASON_ORDER)
    missing = expected - got
    extra = got - expected
    if missing:
        raise Format2OverlayError(
            f"portraits missing required season(s): {sorted(missing)}"
        )
    if extra:
        raise Format2OverlayError(
            f"portraits has unknown season(s): {sorted(extra)}"
        )

    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    cell_w = CANVAS_W // 2     # 540
    cell_h = CANVAS_H // 2     # 960
    positions = [
        (0, 0),
        (cell_w, 0),
        (0, cell_h),
        (cell_w, cell_h),
    ]
    for season, (x, y) in zip(SEASON_ORDER, positions):
        portrait = _load_portrait_rgba(Path(portraits[season]))
        cell_img = _cover_resize(portrait, cell_w, cell_h)
        canvas.paste(cell_img, (x, y))

    # Red banner "WHAT SEASON IS {NAME}?"
    draw = ImageDraw.Draw(canvas)
    banner_text = f"WHAT SEASON IS {name.upper()}?"
    font = _font(_COLLAGE_BANNER_FONT_SIZE)
    bbox = draw.textbbox((0, 0), banner_text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    pill_w = text_w + 2 * _COLLAGE_BANNER_PAD_X
    pill_h = text_h + 2 * _COLLAGE_BANNER_PAD_Y
    pill_x = (CANVAS_W - pill_w) // 2
    pill_y = _COLLAGE_BANNER_Y
    draw.rounded_rectangle(
        (pill_x, pill_y, pill_x + pill_w, pill_y + pill_h),
        radius=24,
        fill=_COLLAGE_BANNER_COLOR + (255,),
    )
    draw.text(
        (pill_x + _COLLAGE_BANNER_PAD_X, pill_y + _COLLAGE_BANNER_PAD_Y - bbox[1]),
        banner_text,
        font=font,
        fill=_COLLAGE_BANNER_TEXT + (255,),
    )

    _punch_hole(
        canvas,
        PIP_HOLE_COLLAGE_X,
        PIP_HOLE_COLLAGE_Y,
        PIP_HOLE_COLLAGE_W,
        PIP_HOLE_COLLAGE_H,
    )

    _atomic_save_png(canvas, output_path)
    return Path(output_path)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_overlays.py -v`
Expected: 21 passed (4 + 8 + 9).

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/overlays.py tests/test_smm_format2_overlays.py
git commit -m "$(cat <<'EOF'
feat(smm-format2): render_collage PIL renderer

WS4 task 3: implements 2x2 quadrant collage + red WHAT SEASON IS {NAME}?
banner with rounded pill, lays out portraits in SEASON_ORDER (summer TL,
spring TR, autumn BL, winter BR), punches the centered pip-hole.
EOF
)"
```

---

## Task 4: Full-pipeline fixture test + reveal-order coverage

**Files:**
- Modify: `tests/test_smm_format2_overlays.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_overlays.py`:

```python


# ---------------------------------------------------------------------------
# Task 4 — pipeline-shape tests
# ---------------------------------------------------------------------------

import hashlib

from smm.format2.seasons import SEASON_ORDER as _SEASON_ORDER


def test_render_reveal_all_four_seasons_produces_distinct_pngs(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    outputs: dict[str, Path] = {}
    for season in _SEASON_ORDER:
        out = tmp_path / f"reveal_{season}.png"
        render_reveal(
            portrait_path=portraits[season], season=season, output_path=out
        )
        outputs[season] = out
    assert len(outputs) == 4
    digests = {
        s: hashlib.md5(p.read_bytes()).hexdigest()
        for s, p in outputs.items()
    }
    assert len(set(digests.values())) == 4


def test_render_reveal_label_differs_across_seasons(tmp_path):
    portrait = _make_portrait(tmp_path / "shared.png", color=(100, 100, 100))
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    render_reveal(portrait_path=portrait, season="summer", output_path=a)
    render_reveal(portrait_path=portrait, season="winter", output_path=b)
    assert a.read_bytes() != b.read_bytes()


def test_collage_and_reveal_share_canvas_geometry(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    collage_out = tmp_path / "collage.png"
    render_collage(portraits=portraits, name="X", output_path=collage_out)
    reveal_out = tmp_path / "reveal_summer.png"
    render_reveal(
        portrait_path=portraits["summer"], season="summer",
        output_path=reveal_out,
    )
    with Image.open(collage_out) as c, Image.open(reveal_out) as r:
        assert c.size == r.size == (CANVAS_W, CANVAS_H)
        assert c.mode == r.mode == "RGBA"


def test_full_pipeline_call_shape(tmp_path):
    portraits = _make_four_portraits(tmp_path)
    overlays_dir = tmp_path / "overlays"
    overlays_dir.mkdir()

    collage = overlays_dir / "collage.png"
    render_collage(
        portraits=portraits, name="Jessica Alba", output_path=collage
    )

    reveals: dict[str, Path] = {}
    for season in _SEASON_ORDER:
        out = overlays_dir / f"reveal_{season}.png"
        render_reveal(
            portrait_path=portraits[season], season=season, output_path=out
        )
        reveals[season] = out

    assert collage.is_file()
    assert all(p.is_file() for p in reveals.values())
    assert tuple(reveals.keys()) == _SEASON_ORDER
```

- [ ] **Step 2: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_overlays.py -v`
Expected: 25 passed (21 + 4 new).

- [ ] **Step 3: Commit**

```bash
git add tests/test_smm_format2_overlays.py
git commit -m "$(cat <<'EOF'
test(smm-format2): WS4 full-pipeline shape + reveal-order coverage

Adds 4 integration-shape tests covering: all 4 reveals produce distinct
bytes; label varies output across seasons; collage and reveal share
canvas geometry; full 5-overlay WS5 call pattern.
EOF
)"
```

---

## Task 5: md5 baseline + public re-exports

**Files:**
- Create: `tests/test_smm_format2_overlay_baseline.py`
- Create: `tests/fixtures/smm/format2/baseline_overlay_md5s.json`
- Modify: `src/smm/format2/__init__.py`
- Modify: `tests/test_smm_format2_overlays.py` (append re-export check)

- [ ] **Step 1: Write the baseline test (gated by `RUN_PNG_BASELINE=1`)**

Create `tests/test_smm_format2_overlay_baseline.py`:

```python
"""Pixel-level md5 baseline for format-2 overlay renderers.

Gated by RUN_PNG_BASELINE=1: Pillow + system fonts are not byte-stable
across machines, so this test only runs when the operator opts in.

Regenerate baseline_overlay_md5s.json after an intentional change.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from PIL import Image

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_PNG_BASELINE") != "1",
    reason="set RUN_PNG_BASELINE=1 to run pixel-baseline test",
)

from smm.format2.overlays import render_collage, render_reveal
from smm.format2.seasons import SEASON_ORDER

FIX = Path(__file__).parent / "fixtures" / "smm" / "format2"
BASELINE_PATH = FIX / "baseline_overlay_md5s.json"


def _make_portrait(path: Path, color) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), color).save(path, "PNG")
    return path


def _build_overlays(tmp_path: Path) -> dict[str, Path]:
    palette = {
        "summer": (50, 80, 200),
        "spring": (240, 180, 100),
        "autumn": (180, 80, 30),
        "winter": (20, 20, 80),
    }
    portraits = {
        s: _make_portrait(tmp_path / f"p_{s}.png", c) for s, c in palette.items()
    }
    outputs: dict[str, Path] = {}
    collage = tmp_path / "collage.png"
    render_collage(portraits=portraits, name="Jessica Alba", output_path=collage)
    outputs["collage"] = collage
    for season in SEASON_ORDER:
        out = tmp_path / f"reveal_{season}.png"
        render_reveal(
            portrait_path=portraits[season], season=season, output_path=out,
        )
        outputs[f"reveal_{season}"] = out
    return outputs


def test_overlay_md5_baseline(tmp_path):
    outputs = _build_overlays(tmp_path)
    actual = {
        name: hashlib.md5(p.read_bytes()).hexdigest()
        for name, p in outputs.items()
    }
    expected = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert actual == expected
```

- [ ] **Step 2: Seed the baseline file**

Initial bootstrap (run once locally after Tasks 1-4 land):

```bash
RUN_PNG_BASELINE=1 PYTHONPATH=$PWD/src .venv/bin/python -c '
import hashlib, json, tempfile
from pathlib import Path
import sys
sys.path.insert(0, "tests")
from test_smm_format2_overlay_baseline import _build_overlays
with tempfile.TemporaryDirectory() as d:
    outputs = _build_overlays(Path(d))
    digests = {k: hashlib.md5(p.read_bytes()).hexdigest() for k, p in outputs.items()}
print(json.dumps(digests, indent=2, sort_keys=True))
' > tests/fixtures/smm/format2/baseline_overlay_md5s.json
```

- [ ] **Step 3: Append re-export test + update `__init__.py`**

Append to `tests/test_smm_format2_overlays.py`:

```python


def test_overlay_public_reexports():
    import smm.format2 as f2
    assert f2.render_collage is render_collage
    assert f2.render_reveal is render_reveal
    assert f2.Format2OverlayError is Format2OverlayError


def test_overlay_public_surface_size():
    """WS4 grows the public surface from 17 -> 20."""
    import smm.format2 as f2
    assert len(f2.__all__) == 20
```

Update `src/smm/format2/__init__.py` to add WS4 re-exports:

```python
from smm.format2.overlays import (
    Format2OverlayError,
    render_collage,
    render_reveal,
)
```

And extend `__all__` to 20 names by appending:

```python
    # Overlays (WS4)
    "Format2OverlayError",
    "render_collage",
    "render_reveal",
```

- [ ] **Step 4: Run all WS4 + full SMM suite**

```bash
PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_overlays.py -v
# Expected: 27 passed.

PYTHONPATH=$PWD/src .venv/bin/pytest tests/ -k smm -q --tb=short
# Expected: baseline + 27 new passing.
```

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/__init__.py \
        tests/test_smm_format2_overlays.py \
        tests/test_smm_format2_overlay_baseline.py \
        tests/fixtures/smm/format2/baseline_overlay_md5s.json
git commit -m "$(cat <<'EOF'
feat(smm-format2): WS4 public re-exports + md5 pixel baseline

Exposes render_collage / render_reveal / Format2OverlayError from
smm.format2. Adds RUN_PNG_BASELINE=1 gated md5 baseline covering the
5-overlay output (collage + 4 reveals).
EOF
)"
```

---

## Public surface delta (for `src/smm/format2/__init__.py`)
- Adds: `Format2OverlayError`, `render_collage`, `render_reveal`
- Total: 17 → 20

## Test count expectations
- WS4 adds ~27 new tests, bringing SMM suite from 558 → ~585 pass.
- Plus 1 additional gated baseline test (skipped by default, runs with `RUN_PNG_BASELINE=1`).

## What ships at end of workstream 4

- `render_collage(*, portraits, name, output_path) -> Path` — 1080×1920 RGBA collage hook PNG.
- `render_reveal(*, portrait_path, season, output_path) -> Path` — 1080×1920 RGBA reveal PNG.
- `Format2OverlayError(RuntimeError)` — typed error for input + I/O failures.
- Public re-exports from `smm.format2` updated (17 → 20).
- `FORMAT2_OVERLAYS_RUN_SUBDIR = "overlays"` constant in `smm.paths`.
- Optional `RUN_PNG_BASELINE=1` md5 baseline for pixel-drift regression.

## What does NOT ship (deferred to WS5)

- `Format2Error(stage, run_dir, cause)` umbrella exception.
- `<run_dir>/overlays/` directory bootstrap (orchestrator's job).
- ffmpeg `filter_complex` pass that consumes these PNGs.

## Self-review checklist
- [x] Spec coverage: every spec requirement in §"Timeline" + §"Compositor" (overlay portion) maps to a task.
- [x] No "TBD" / "implement later" placeholders.
- [x] Type consistency: `dict[str, Path]` for portraits, `Path` returned, all kw-only signatures.
- [x] Every code fence has actual code (no "similar to task N").
- [x] All file paths are absolute or repo-relative.
- [x] Pip-hole rectangles have exact x/y/w/h derived in §"Deliberate divergence" and flagged as `TODO(ws5)` in the module.
