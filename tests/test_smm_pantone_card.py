from pathlib import Path

import pytest
from PIL import Image

from smm.overlays.pantone_card import render_card, render_segment_back_overlay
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


def test_render_segment_back_overlay_canvas_and_alpha(tmp_path):
    palette = load_palette()
    img = render_segment_back_overlay(
        base="red", contrast="black", palette=palette,
        canvas_size=(1080, 1920),
    )
    assert img.size == (1080, 1920)
    assert img.mode == "RGBA"
    # Has at least some non-transparent pixels (the cards are on the canvas)
    alpha = img.split()[-1]
    assert alpha.getextrema()[1] > 0


def test_render_segment_back_overlay_unknown_color_raises():
    palette = load_palette()
    with pytest.raises(UnknownColorError):
        render_segment_back_overlay(
            base="chartreuse", contrast="black", palette=palette,
            canvas_size=(1080, 1920),
        )


def test_render_segment_back_overlay_writes_png(tmp_path):
    palette = load_palette()
    img = render_segment_back_overlay(
        base="red", contrast="black", palette=palette,
        canvas_size=(1080, 1920),
    )
    out = tmp_path / "back.png"
    img.save(out)
    assert out.exists()
    reloaded = Image.open(out)
    assert reloaded.size == (1080, 1920)
    assert reloaded.mode == "RGBA"
