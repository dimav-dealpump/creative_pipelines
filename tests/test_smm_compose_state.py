from pathlib import Path

import pytest
from PIL import Image

from smm.overlays.compose_state import (
    StateSpec, render_caption, render_cta, render_models_row,
    render_back_state, render_front_state, compute_model_row_step,
)
from smm.pantone import load_palette


def test_render_caption_alpha_image():
    img = render_caption(base="red", contrast="black", adj="bold",
                         canvas_w=1080, palette=load_palette())
    assert img.mode == "RGBA"
    assert img.size[0] == 1080


def test_render_cta_alpha_image():
    img = render_cta(canvas_w=1080)
    assert img.mode == "RGBA"
    assert img.size[0] == 1080


def test_compute_model_row_step():
    # 4 cutouts of 360 wide with 28% overlap → step=259, total_w=1137
    step, total_w = compute_model_row_step(slot_w=360, n=4, overlap=0.28)
    assert step == 259
    assert total_w == 259 * 3 + 360


def test_render_models_row_zero_models():
    img = render_models_row([], canvas_size=(1080, 1920),
                            slot_w=360, slot_h=540, overlap=0.28, y_offset=20)
    assert img.size == (1080, 1920)
    assert img.mode == "RGBA"


def test_render_models_row_with_cutouts(tmp_path):
    # Create two dummy RGBA cutout PNGs
    cuts = []
    for i in range(2):
        p = tmp_path / f"c{i}.png"
        Image.new("RGBA", (200, 400), (i * 100, 0, 0, 255)).save(p)
        cuts.append(p)
    img = render_models_row(cuts, canvas_size=(1080, 1920),
                            slot_w=360, slot_h=540, overlap=0.28, y_offset=20)
    assert img.size == (1080, 1920)
    # Has visible content
    assert img.split()[-1].getextrema()[1] > 0


def test_render_back_state_segment(tmp_path):
    spec = StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                     base="red", contrast="black", adj="bold")
    img = render_back_state(spec, palette=load_palette(),
                            canvas_size=(1080, 1920))
    assert img.mode == "RGBA"
    assert img.size == (1080, 1920)


def test_render_back_state_outro_is_transparent():
    spec = StateSpec(kind="outro", start_s=27.0, end_s=33.0,
                     base=None, contrast=None, adj=None)
    img = render_back_state(spec, palette=load_palette(),
                            canvas_size=(1080, 1920))
    # All transparent
    assert img.split()[-1].getextrema() == (0, 0)


def test_render_front_state_outro_has_cta():
    spec = StateSpec(kind="outro", start_s=27.0, end_s=33.0,
                     base=None, contrast=None, adj=None)
    img = render_front_state(spec, cutouts=[], palette=load_palette(),
                             canvas_size=(1080, 1920),
                             slot_w=360, slot_h=540, overlap=0.28, y_offset=20)
    # CTA exists → non-transparent pixels exist
    assert img.split()[-1].getextrema()[1] > 0


# ---------------------------------------------------------------------------
# New tests (Task 1: parametrized render_cta)
# ---------------------------------------------------------------------------

def test_render_cta_default_text_unchanged():
    """Calling render_cta() with no args produces a non-empty RGBA image."""
    img = render_cta()
    assert img.mode == "RGBA"
    assert img.size[0] == 1080
    # Non-empty alpha (text was rendered)
    assert img.split()[-1].getextrema()[1] > 0


def test_render_cta_custom_title_subtitle():
    """Custom title/subtitle produce an image with the same dimensions as defaults."""
    default_img = render_cta()
    custom_img = render_cta(title="HELLO", subtitle="WORLD")
    assert custom_img.mode == "RGBA"
    # Same canvas dimensions
    assert custom_img.size == default_img.size
    # Non-empty alpha (text was rendered)
    assert custom_img.split()[-1].getextrema()[1] > 0
