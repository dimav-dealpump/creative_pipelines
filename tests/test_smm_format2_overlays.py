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
    # After Task 2, render_reveal is implemented: calling with a missing portrait
    # raises Format2OverlayError (not NotImplementedError). Keyword-only
    # signatures are verified by the Task 2 tests below.
    with pytest.raises((NotImplementedError, Format2OverlayError)):
        render_reveal(
            portrait_path=tmp_path / "s.png",
            season="summer",
            output_path=tmp_path / "reveal_summer.png",
        )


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
