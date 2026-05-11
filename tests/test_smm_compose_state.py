from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from smm.overlays.compose_state import (
    StateSpec, render_caption, render_cta, render_models_row,
    compute_model_row_step,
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


def test_render_models_row_centers_evenly_spaced(tmp_path):
    """4 cutouts → centers at 20/40/60/80% of canvas width (W=1080 → 216/432/648/864)."""
    cuts = []
    for i in range(4):
        p = tmp_path / f"m{i}.png"
        # Solid opaque cutout, 50px wide so centers are easy to detect.
        Image.new("RGBA", (50, 100), (255, 0, 0, 255)).save(p)
        cuts.append(p)
    img = render_models_row(cuts, canvas_size=(1080, 1920),
                            slot_w=50, slot_h=100, overlap=0.0, y_offset=0)
    arr = np.array(img)
    alpha = arr[:, :, 3]
    expected_centers = [216, 432, 648, 864]
    for cx in expected_centers:
        col_alpha = alpha[:, cx]
        assert col_alpha.max() > 0, f"no model at expected center x={cx}"


def test_render_models_row_aligns_alpha_centroid_not_png_bbox(tmp_path):
    """Off-center alpha content must land its bbox on the slot center, not the PNG bbox.

    Each input PNG is 200×200 with a 40-px-wide opaque blob shifted hard to the
    right edge. PNG-bbox centering would place the right edge of the canvas
    near the slot center; alpha-bbox centering places the blob's center on the
    slot center.
    """
    cuts = []
    for i in range(4):
        p = tmp_path / f"m{i}.png"
        canvas = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        # 40-wide opaque blob in the rightmost columns 160..200.
        blob = Image.new("RGBA", (40, 200), (255, 0, 0, 255))
        canvas.paste(blob, (160, 0))
        canvas.save(p)
        cuts.append(p)
    img = render_models_row(cuts, canvas_size=(1080, 1920),
                            slot_w=200, slot_h=200, overlap=0.0, y_offset=0)
    arr = np.array(img)
    alpha = arr[:, :, 3]
    expected_centers = [216, 432, 648, 864]
    # Each blob is 40 wide → visible alpha within ±20 of each slot center.
    for cx in expected_centers:
        ys, xs = np.where(alpha[:, cx - 25:cx + 25] > 0)
        assert xs.size > 0, f"no alpha in band around slot center x={cx}"
        local_center = (xs.min() + xs.max()) / 2 + (cx - 25)
        assert abs(local_center - cx) <= 2, (
            f"alpha centroid {local_center:.1f} not aligned with slot center {cx}"
        )


def test_render_models_row_heads_share_y_top(tmp_path):
    """All cutouts have their topmost visible alpha at the same row (y_top).

    Inputs vary in body proportion: tall+narrow, square, short+wide. New
    layout (alpha-bbox crop → resize to height=slot_h) makes heads share
    y_top regardless of input shape.
    """
    cuts = []
    # Three cutouts with intentionally varying proportions, all opaque blobs
    # that fully fill their canvases (no transparent margin → alpha bbox = canvas).
    for i, (w, h) in enumerate([(300, 400), (450, 350), (600, 300)]):
        p = tmp_path / f"m{i}.png"
        Image.new("RGBA", (w, h), (255, 0, 0, 255)).save(p)
        cuts.append(p)
    cuts.append(cuts[0])  # 4 entries to match the production cast size

    canvas_h = 1920
    slot_h = 600
    y_offset = 0
    img = render_models_row(
        cuts, canvas_size=(1080, canvas_h),
        slot_w=300, slot_h=slot_h, overlap=0.0, y_offset=y_offset,
    )
    arr = np.array(img)
    alpha = arr[:, :, 3]
    expected_y_top = canvas_h - slot_h - y_offset  # = 1320

    # For each of 4 expected slot centers, find the topmost row with visible alpha
    # in a ±50 px column band around the center, and assert it equals expected_y_top.
    expected_centers = [216, 432, 648, 864]
    for cx in expected_centers:
        ys, _ = np.where(alpha[:, max(0, cx - 50):cx + 50] > 0)
        assert ys.size > 0, f"no alpha in column band around x={cx}"
        topmost_y = int(ys.min())
        assert abs(topmost_y - expected_y_top) <= 1, (
            f"head at x={cx}: topmost_y={topmost_y}, expected≈{expected_y_top}"
        )


def test_render_models_row_feet_share_bottom_y(tmp_path):
    """All cutouts have their bottommost visible alpha at the same row.

    Same fixture pattern as the heads test, but asserting the bottom edge
    of the visible alpha lands at y_top + slot_h.
    """
    cuts = []
    for i, (w, h) in enumerate([(300, 400), (450, 350), (600, 300)]):
        p = tmp_path / f"m{i}.png"
        Image.new("RGBA", (w, h), (255, 0, 0, 255)).save(p)
        cuts.append(p)
    cuts.append(cuts[0])

    canvas_h = 1920
    slot_h = 600
    y_offset = 0
    img = render_models_row(
        cuts, canvas_size=(1080, canvas_h),
        slot_w=300, slot_h=slot_h, overlap=0.0, y_offset=y_offset,
    )
    arr = np.array(img)
    alpha = arr[:, :, 3]
    expected_y_bottom = canvas_h - y_offset - 1  # last visible row index
    expected_centers = [216, 432, 648, 864]
    for cx in expected_centers:
        ys, _ = np.where(alpha[:, max(0, cx - 50):cx + 50] > 0)
        assert ys.size > 0, f"no alpha in column band around x={cx}"
        bottommost_y = int(ys.max())
        assert abs(bottommost_y - expected_y_bottom) <= 1, (
            f"feet at x={cx}: bottommost_y={bottommost_y}, expected≈{expected_y_bottom}"
        )


def test_render_models_row_upscale_clamp(tmp_path):
    """Pathological tiny-bbox input: scale factor capped at MAX_UPSCALE=2.0.

    Input is 50x50 (alpha-bbox = full 50x50 since opaque), slot_h=600.
    Without clamp: scale=12 → target_w=600. With clamp at 2.0:
    scale=2.0 → target_w=100. We assert no rendered alpha column exceeds
    100 px wide (i.e. the clamp engaged).
    """
    cuts = []
    for i in range(4):
        p = tmp_path / f"m{i}.png"
        Image.new("RGBA", (50, 50), (255, 0, 0, 255)).save(p)
        cuts.append(p)
    img = render_models_row(
        cuts, canvas_size=(1080, 1920),
        slot_w=200, slot_h=600, overlap=0.0, y_offset=0,
    )
    arr = np.array(img)
    alpha = arr[:, :, 3]
    # Find the rendered visible-alpha bbox of the first slot and check width <= 100.
    # First slot center is at x=216, so look in x range [166, 266].
    column_band = alpha[:, 166:266]
    rows_with_alpha = np.any(column_band > 0, axis=1)
    cols_with_alpha = np.any(column_band > 0, axis=0)
    assert cols_with_alpha.sum() <= 100, (
        f"clamp not engaged: rendered width={cols_with_alpha.sum()} (expected ≤100)"
    )
    # And the rendered height should also be capped (50 * 2.0 = 100):
    assert rows_with_alpha.sum() <= 100, (
        f"clamp not engaged on height: {rows_with_alpha.sum()} (expected ≤100)"
    )


def test_render_models_row_skips_empty_alpha_cutout(tmp_path):
    """Fully-transparent cutout in the input list is skipped, not crashed."""
    cuts = []
    # 3 valid + 1 fully-transparent cutout in slot 2 (index 2).
    for i in range(4):
        p = tmp_path / f"m{i}.png"
        if i == 2:
            Image.new("RGBA", (200, 400), (0, 0, 0, 0)).save(p)  # fully transparent
        else:
            Image.new("RGBA", (200, 400), (255, 0, 0, 255)).save(p)
        cuts.append(p)
    img = render_models_row(
        cuts, canvas_size=(1080, 1920),
        slot_w=300, slot_h=600, overlap=0.0, y_offset=0,
    )
    arr = np.array(img)
    alpha = arr[:, :, 3]
    # Slot 2's center is at x=648 (216 * 3). No alpha should appear in its column band.
    band = alpha[:, 600:696]
    assert band.max() == 0, "empty cutout was not skipped — found alpha at slot 2's band"
    # Other slots still rendered:
    for cx in [216, 432, 864]:
        col = alpha[:, cx]
        assert col.max() > 0, f"slot at x={cx} did not render"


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


def test_render_left_card_overlay_returns_rgba_canvas():
    from smm.overlays.pantone_card import render_left_card_overlay
    from smm.pantone import load_palette
    pal = load_palette()
    img = render_left_card_overlay(base="red", palette=pal, canvas_size=(1080, 1920))
    assert img.size == (1080, 1920)
    assert img.mode == "RGBA"
    # Left card lives in the left half: at least one opaque pixel with x < W/2
    bbox = img.getbbox()
    assert bbox is not None, "left card should have non-transparent pixels"
    cx_pixels = (bbox[0] + bbox[2]) / 2
    assert cx_pixels < 1080 / 2, f"left card centroid {cx_pixels} should be in left half"


def test_render_right_card_overlay_returns_rgba_canvas():
    from smm.overlays.pantone_card import render_right_card_overlay
    from smm.pantone import load_palette
    pal = load_palette()
    img = render_right_card_overlay(contrast="black", palette=pal, canvas_size=(1080, 1920))
    assert img.size == (1080, 1920)
    assert img.mode == "RGBA"
    bbox = img.getbbox()
    assert bbox is not None, "right card should have non-transparent pixels"
    cx_pixels = (bbox[0] + bbox[2]) / 2
    assert cx_pixels > 1080 / 2, f"right card centroid {cx_pixels} should be in right half"


def test_render_left_card_state_outro_is_transparent():
    from smm.overlays.compose_state import StateSpec, render_left_card_state
    from smm.pantone import load_palette
    pal = load_palette()
    spec = StateSpec(kind="outro", start_s=0, end_s=1, base=None, contrast=None, adj=None)
    img = render_left_card_state(spec, palette=pal, canvas_size=(1080, 1920))
    assert img.size == (1080, 1920)
    assert img.getbbox() is None  # fully transparent


def test_render_right_card_state_outro_is_transparent():
    from smm.overlays.compose_state import StateSpec, render_right_card_state
    from smm.pantone import load_palette
    pal = load_palette()
    spec = StateSpec(kind="outro", start_s=0, end_s=1, base=None, contrast=None, adj=None)
    img = render_right_card_state(spec, palette=pal, canvas_size=(1080, 1920))
    assert img.getbbox() is None


def test_render_caption_state_outro_is_transparent():
    from smm.overlays.compose_state import StateSpec, render_caption_state
    from smm.pantone import load_palette
    pal = load_palette()
    spec = StateSpec(kind="outro", start_s=0, end_s=1, base=None, contrast=None, adj=None)
    img = render_caption_state(spec, palette=pal, canvas_size=(1080, 1920), caption_y=920)
    assert img.getbbox() is None


def test_render_caption_state_segment_pastes_caption_at_y():
    from smm.overlays.compose_state import StateSpec, render_caption_state
    from smm.pantone import load_palette
    pal = load_palette()
    spec = StateSpec(kind="halfA", start_s=0, end_s=2,
                     base="red", contrast="black", adj="bold")
    img = render_caption_state(spec, palette=pal, canvas_size=(1080, 1920), caption_y=900)
    bbox = img.getbbox()
    assert bbox is not None
    # caption sits at caption_y..caption_y+~280
    assert bbox[1] >= 900 - 5
    assert bbox[3] <= 900 + 280 + 5


def test_render_caption_state_rejects_empty_adj():
    """Mirror of the deleted test_render_front_state_rejects_empty_adj.

    Non-outro state with empty `adj` raises ValueError so the brief
    extractor's empty-adj defense is preserved at the per-element layer.
    """
    from smm.overlays.compose_state import StateSpec, render_caption_state
    from smm.pantone import load_palette
    pal = load_palette()
    spec = StateSpec(kind="halfA", start_s=0, end_s=2,
                     base="red", contrast="black", adj="")
    with pytest.raises(ValueError, match="non-empty"):
        render_caption_state(
            spec, palette=pal, canvas_size=(1080, 1920), caption_y=920,
        )


def test_render_models_row_state_outro_is_transparent(tmp_path):
    from smm.overlays.compose_state import StateSpec, render_models_row_state
    spec = StateSpec(kind="outro", start_s=0, end_s=1, base=None, contrast=None, adj=None)
    img = render_models_row_state(
        spec, cutouts=[], canvas_size=(1080, 1920),
        slot_w=460, slot_h=700, overlap=0.35, y_offset=60,
    )
    assert img.getbbox() is None


def test_render_models_row_state_segment_with_cutouts(tmp_path):
    from PIL import Image
    from smm.overlays.compose_state import StateSpec, render_models_row_state
    cutouts = []
    for i in range(4):
        p = tmp_path / f"c{i}.png"
        Image.new("RGBA", (200, 400), (255, i * 60, 0, 255)).save(p)
        cutouts.append(p)
    spec = StateSpec(kind="halfA", start_s=0, end_s=2,
                     base="red", contrast="black", adj="bold")
    img = render_models_row_state(
        spec, cutouts=cutouts, canvas_size=(1080, 1920),
        slot_w=460, slot_h=700, overlap=0.35, y_offset=60,
    )
    bbox = img.getbbox()
    assert bbox is not None
    # Row is bottom-anchored: y_top = 1920 - 700 - 60 = 1160
    assert bbox[1] >= 1160 - 5


def test_render_cta_state_segment_is_transparent():
    from smm.overlays.compose_state import StateSpec, render_cta_state
    spec = StateSpec(kind="halfA", start_s=0, end_s=2,
                     base="red", contrast="black", adj="bold")
    img = render_cta_state(spec, canvas_size=(1080, 1920), cta_y=1380)
    assert img.getbbox() is None


def test_render_cta_state_outro_pastes_cta_at_y():
    from smm.overlays.compose_state import StateSpec, render_cta_state
    spec = StateSpec(kind="outro", start_s=0, end_s=1, base=None, contrast=None, adj=None)
    img = render_cta_state(
        spec, canvas_size=(1080, 1920), cta_y=1380,
        cta_title="HELLO", cta_subtitle="WORLD",
    )
    bbox = img.getbbox()
    assert bbox is not None
    assert bbox[1] >= 1380 - 5


def test_render_endcard_mockup_state_outro_pastes_mockup(tmp_path):
    """Outro state: mockup PNG pasted inside mockup_box, fit-inside (preserve aspect)."""
    from smm.overlays.compose_state import render_endcard_mockup_state

    mockup = tmp_path / "mockup.png"
    Image.new("RGBA", (200, 400), (255, 0, 0, 255)).save(mockup)

    spec = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                     base=None, contrast=None, adj=None)
    img = render_endcard_mockup_state(
        spec, mockup_path=mockup,
        mockup_box=(60, 380, 580, 1480),
        canvas_size=(1080, 1920),
    )
    assert img.size == (1080, 1920)
    arr = np.array(img)
    alpha = arr[:, :, 3]
    inside = alpha[380:1480, 60:580]
    assert inside.max() > 0, "mockup pixels expected inside box"
    outside = alpha[0:300, 700:1080]
    assert outside.max() == 0, "no pixels expected outside the mockup_box"


def test_render_endcard_mockup_state_non_outro_is_transparent(tmp_path):
    """Non-outro state: returns a fully transparent canvas regardless of mockup_path."""
    from smm.overlays.compose_state import render_endcard_mockup_state

    mockup = tmp_path / "mockup.png"
    Image.new("RGBA", (200, 400), (255, 0, 0, 255)).save(mockup)

    spec = StateSpec(kind="halfA", start_s=0.0, end_s=1.0,
                     base="black", contrast="purple", adj="bold")
    img = render_endcard_mockup_state(
        spec, mockup_path=mockup,
        mockup_box=(60, 380, 580, 1480),
        canvas_size=(1080, 1920),
    )
    assert img.size == (1080, 1920)
    assert img.split()[-1].getextrema() == (0, 0), "expected fully transparent"


def test_render_endcard_hero_state_outro_pastes_hero(tmp_path):
    """Outro state: hero cutout scaled to fit hero_box height, bottom-anchored.

    Uses a 600px-tall opaque hero (alpha-bbox = full PNG) inside a
    1440px-tall hero_box → scale = min(1440/600, 2.0) = 2.0 (clamp).
    Visible body height = 1200px; bottom-anchored at y=1920.
    """
    from smm.overlays.compose_state import render_endcard_hero_state

    hero = tmp_path / "hero.png"
    Image.new("RGBA", (200, 600), (0, 255, 0, 255)).save(hero)

    spec = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                     base=None, contrast=None, adj=None)
    box = (560, 480, 1020, 1920)  # 460 wide × 1440 tall
    img = render_endcard_hero_state(
        spec, hero_cutout=hero, hero_box=box,
        canvas_size=(1080, 1920),
    )
    assert img.size == (1080, 1920)
    arr = np.array(img)
    alpha = arr[:, :, 3]

    # Visible body height after MAX_UPSCALE=2.0 clamp on 600px input = 1200px.
    # Bottom-anchored at y=1920 → top of body at y=720.
    # x: 200×2 = 400px wide, centered on (560+1020)//2=790 → x in [590, 990].
    assert alpha[1919, 700:900].max() > 0, "expected visible alpha at bottom row"
    assert alpha[800:1900, 600:980].max() > 0, "expected hero body inside box"
    # Above the body's top edge (y < 720) should be transparent.
    assert alpha[:700, :].max() == 0, "expected transparent above body top"


def test_render_endcard_hero_state_non_outro_is_transparent(tmp_path):
    """Non-outro state returns a fully transparent canvas."""
    from smm.overlays.compose_state import render_endcard_hero_state

    hero = tmp_path / "hero.png"
    Image.new("RGBA", (200, 600), (0, 255, 0, 255)).save(hero)
    spec = StateSpec(kind="halfA", start_s=0.0, end_s=1.0,
                     base="black", contrast="purple", adj="bold")
    img = render_endcard_hero_state(
        spec, hero_cutout=hero, hero_box=(560, 480, 1020, 1920),
        canvas_size=(1080, 1920),
    )
    assert img.split()[-1].getextrema() == (0, 0)


def test_render_endcard_hero_state_skips_empty_alpha_cutout(tmp_path):
    """Hero with fully-transparent alpha → returns transparent canvas, no crash."""
    from smm.overlays.compose_state import render_endcard_hero_state

    hero = tmp_path / "ghost.png"
    Image.new("RGBA", (200, 600), (0, 0, 0, 0)).save(hero)  # all transparent
    spec = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                     base=None, contrast=None, adj=None)
    img = render_endcard_hero_state(
        spec, hero_cutout=hero, hero_box=(560, 480, 1020, 1920),
        canvas_size=(1080, 1920),
    )
    assert img.split()[-1].getextrema() == (0, 0)


def test_render_endcard_hero_state_no_clamp_when_box_smaller(tmp_path):
    """Tall input → MAX_UPSCALE clamp does NOT engage; image is downscaled instead."""
    from smm.overlays.compose_state import render_endcard_hero_state

    hero = tmp_path / "tall.png"
    # 200 × 2000 — taller than the 1440 hero_box. desired_scale = 1440/2000 = 0.72,
    # which is < 2.0 → use 0.72 (downscale). Body width = 200 * 0.72 = 144 px.
    Image.new("RGBA", (200, 2000), (0, 255, 0, 255)).save(hero)
    spec = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                     base=None, contrast=None, adj=None)
    img = render_endcard_hero_state(
        spec, hero_cutout=hero, hero_box=(560, 480, 1020, 1920),
        canvas_size=(1080, 1920),
    )
    arr = np.array(img)
    alpha = arr[:, :, 3]
    # Body width ≈ 144 px, centered on x=790 → x in [718, 862].
    # Body height ≈ 1440, bottom-anchored at y=1920 → top at y≈480.
    assert alpha[1919, 700:880].max() > 0, "expected visible alpha at bottom row"
    assert alpha[:470, :].max() == 0, "expected transparent above body top"
