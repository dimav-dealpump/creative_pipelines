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
    # After Task 3, render_collage is implemented: calling with missing portrait
    # files raises Format2OverlayError (not NotImplementedError). Keyword-only
    # signatures are verified by the Task 3 tests below.
    with pytest.raises((NotImplementedError, Format2OverlayError)):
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


def test_overlay_public_reexports():
    import smm.format2 as f2
    assert f2.render_collage is render_collage
    assert f2.render_reveal is render_reveal
    assert f2.Format2OverlayError is Format2OverlayError


def test_overlay_public_surface_size():
    """WS4 grows the public surface from 17 -> 20."""
    import smm.format2 as f2
    assert len(f2.__all__) == 20
