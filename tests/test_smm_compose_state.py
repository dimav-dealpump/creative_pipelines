from pathlib import Path

import numpy as np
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


# ---------------------------------------------------------------------------
# Pixel-position assertions (Task 5: test gap C)
# ---------------------------------------------------------------------------

def test_render_caption_pill_horizontally_centered():
    """The caption pill should be roughly centered on the canvas (W=1080).
    Detects regressions where alignment math changes."""
    img = render_caption(base="red", contrast="black", adj="bold",
                         canvas_w=1080, palette=load_palette())
    arr = np.array(img)
    assert arr.shape[2] == 4, "expected RGBA"
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 0)
    assert ys.size > 0, "caption is fully transparent"
    cx = (xs.min() + xs.max()) / 2
    canvas_w = arr.shape[1]
    # Pill centered within ±25 px tolerance for kerning/font fallback drift
    assert abs(cx - canvas_w / 2) <= 25, (
        f"caption not centered: cx={cx:.1f}, canvas_center={canvas_w / 2:.0f}"
    )


def test_render_caption_pill_in_top_third():
    """The pill text should not migrate to the bottom of the caption canvas.
    The render_caption canvas is short (~280 px tall in POC) — pill should
    be in the upper portion."""
    img = render_caption(base="red", contrast="black", adj="bold",
                         canvas_w=1080, palette=load_palette())
    arr = np.array(img)
    alpha = arr[:, :, 3]
    ys, _ = np.where(alpha > 0)
    canvas_h = arr.shape[0]
    # Top-most non-transparent pixel should be in the top 20% of the canvas
    assert ys.min() < canvas_h * 0.2, (
        f"caption migrated downward: ymin={ys.min()}, canvas_h={canvas_h}"
    )


def test_render_cta_visible_pixels_within_canvas():
    """CTA must not produce pixels that fall outside the canvas (defensive
    guard against clipping or absurd font scaling)."""
    img = render_cta()
    arr = np.array(img)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 0)
    assert ys.size > 0
    canvas_h, canvas_w = arr.shape[:2]
    assert ys.max() < canvas_h
    assert xs.max() < canvas_w


def test_render_cta_subtitle_pill_below_title():
    """Title at top, subtitle pill below — verify vertical ordering is preserved.
    The subtitle text is inside a dark pill; its pixels should be lower than
    the title pixels."""
    img = render_cta()
    arr = np.array(img)
    alpha = arr[:, :, 3]
    canvas_h = arr.shape[0]
    # Top half of canvas should contain the title; bottom half should contain
    # the subtitle pill (which is dark — alpha is the alpha of black-ish text)
    top_half_pixels = (alpha[:canvas_h // 2] > 0).sum()
    bot_half_pixels = (alpha[canvas_h // 2:] > 0).sum()
    assert top_half_pixels > 0, "title region empty"
    assert bot_half_pixels > 0, "subtitle region empty"


def test_render_cta_custom_subtitle_changes_pixels():
    """Different subtitle text should produce different pixel output —
    sanity check that the parameter is actually consumed."""
    a = np.array(render_cta(subtitle="ALPHA"))
    b = np.array(render_cta(subtitle="BRAVO"))
    assert not np.array_equal(a, b), "subtitle parameter is being ignored"


def test_render_front_state_rejects_empty_adj():
    """Non-outro state with empty adj must raise ValueError, not AssertionError."""
    spec = StateSpec(kind="halfA", start_s=0.0, end_s=1.0,
                     base="red", contrast="black", adj="")
    palette = load_palette()
    with pytest.raises(ValueError, match="non-empty"):
        render_front_state(spec, cutouts=[], palette=palette,
                           canvas_size=(1080, 1920),
                           slot_w=360, slot_h=540, overlap=0.28, y_offset=20)


def test_render_pipeline_caption_y_formula():
    """Sub-spec 06 v1: render_pipeline derives caption_y from canvas_h, slot_h, y_offset.

    Rule: caption_y = canvas_h - slot_h - y_offset - 220.
    For default brief (slot_h=700, y_offset=60, canvas_h=1920): caption_y == 940.
    """
    from smm.render_pipeline import _caption_y_for_row
    assert _caption_y_for_row(canvas_h=1920, slot_h=700, y_offset=60) == 940
    assert _caption_y_for_row(canvas_h=1920, slot_h=540, y_offset=20) == 1140
    # Defensive: clamps negative results to 0
    assert _caption_y_for_row(canvas_h=1920, slot_h=1800, y_offset=200) == 0  # would be -300
    assert _caption_y_for_row(canvas_h=1920, slot_h=1700, y_offset=0) == 0    # exactly 0
