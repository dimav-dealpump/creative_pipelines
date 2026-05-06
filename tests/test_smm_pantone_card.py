from pathlib import Path

import pytest
from PIL import Image

from smm.overlays.pantone_card import render_card, render_left_card_overlay, render_right_card_overlay
from smm.pantone import load_palette, UnknownColorError


def test_render_card_returns_rgb_image():
    img = render_card("#d01c1f", "Red", size=(540, 675))
    assert img.size == (540, 675)
    assert img.mode == "RGB"


def test_render_card_with_code():
    img = render_card("#d01c1f", "Red", code="18-1664 TPX", size=(540, 675))
    assert img.size == (540, 675)


def test_render_card_invalid_hex_raises():
    with pytest.raises(ValueError):
        render_card("#xyz", "Bad", size=(540, 675))
    with pytest.raises(ValueError):
        render_card("#fff", "ShortHex", size=(540, 675))  # 3-char hex not supported


def test_render_left_card_overlay_canvas_and_alpha(tmp_path):
    """Left-card overlay returns full-canvas RGBA with non-zero alpha (cards visible)."""
    pal = load_palette()
    img = render_left_card_overlay(
        base="red", palette=pal, canvas_size=(1080, 1920),
    )
    assert img.size == (1080, 1920)
    assert img.mode == "RGBA"
    # Alpha channel: at least some opaque pixels (the card region)
    alpha = img.split()[-1]
    assert alpha.getextrema()[1] > 0


def test_render_right_card_overlay_canvas_and_alpha(tmp_path):
    """Right-card overlay returns full-canvas RGBA with non-zero alpha."""
    pal = load_palette()
    img = render_right_card_overlay(
        contrast="black", palette=pal, canvas_size=(1080, 1920),
    )
    assert img.size == (1080, 1920)
    assert img.mode == "RGBA"
    alpha = img.split()[-1]
    assert alpha.getextrema()[1] > 0


def test_render_left_card_overlay_unknown_color_raises():
    """Left-card raises on unknown base color."""
    pal = load_palette()
    with pytest.raises(UnknownColorError):
        render_left_card_overlay(
            base="not_a_color", palette=pal, canvas_size=(1080, 1920),
        )


def test_render_right_card_overlay_unknown_color_raises():
    """Right-card raises on unknown contrast color."""
    pal = load_palette()
    with pytest.raises(UnknownColorError):
        render_right_card_overlay(
            contrast="not_a_color", palette=pal, canvas_size=(1080, 1920),
        )


def test_render_left_card_overlay_writes_png(tmp_path):
    """Left-card overlay can be saved as PNG (smoke)."""
    pal = load_palette()
    img = render_left_card_overlay(
        base="red", palette=pal, canvas_size=(1080, 1920),
    )
    out = tmp_path / "left.png"
    img.save(out)
    assert out.exists() and out.stat().st_size > 0
