import numpy as np
import pytest
from PIL import Image

from smm.overlays.compose_state import (
    render_caption, render_models_row,
    compute_model_row_step,
)
from smm.pantone import load_palette


def test_render_caption_alpha_image():
    img = render_caption(base="red", contrast="black", adj="bold",
                         canvas_w=1080, palette=load_palette())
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


def test_render_caption_long_palette_names_fit_within_frame():
    """ADR-015 multi-word names (e.g. 'sunshine yellow' + 'chocolate brown')
    must not clip at the frame edges. The pill auto-shrinks to fit instead
    of being centered with a negative x (which clipped both sides)."""
    img = render_caption(
        base="sunshine yellow", contrast="chocolate brown", adj="sunny",
        canvas_w=1080, palette=load_palette(),
    )
    arr = np.array(img)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 0)
    assert ys.size > 0, "caption is fully transparent"
    # Drawn pixels must sit strictly inside the strip (not touching either
    # edge column), proving the pill is no longer clipped off-frame.
    assert xs.min() > 0, f"pill clipped at left edge (min x={xs.min()})"
    assert xs.max() < arr.shape[1] - 1, (
        f"pill clipped at right edge (max x={xs.max()}, W={arr.shape[1]})"
    )


def test_render_caption_short_name_still_fits_unchanged():
    """A short curated name fits at full 64px and stays centered — the
    shrink-to-fit path must be a no-op here (byte-stable with old reels)."""
    img = render_caption(base="red", contrast="navy", adj="bold",
                         canvas_w=1080, palette=load_palette())
    arr = np.array(img)
    xs = np.where(arr[:, :, 3] > 0)[1]
    assert xs.min() > 0 and xs.max() < arr.shape[1] - 1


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
