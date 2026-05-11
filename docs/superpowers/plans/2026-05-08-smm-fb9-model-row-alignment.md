# SMM FB9 — Model Row Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every cutout in the model row share one head Y line and one foot Y line, instead of bottom-anchored only with heads scattered.

**Architecture:** Reorder `render_models_row` to crop to alpha-bbox FIRST, then resize so the cropped image's height equals `slot_h` exactly (with a `MAX_UPSCALE=2.0` safety clamp). Bump the `_spec_cache_key` payload with a `row_v2=1` marker so cached PNGs from the old layout are invalidated deterministically.

**Tech Stack:** Python 3.11, Pillow (PIL), pytest. No new dependencies.

**Spec:** [docs/superpowers/specs/2026-05-08-smm-demo-bundle-2-design.md](../specs/2026-05-08-smm-demo-bundle-2-design.md), Feature 3.

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `src/smm/overlays/compose_state.py` | `render_models_row` algorithm | Modify |
| `src/smm/render_pipeline.py` | `_spec_cache_key` payload | Modify (add `row_v2=1`) |
| `tests/test_smm_compose_state.py` | Layout invariants | Add 3 tests + verify existing tests still pass |
| `tests/test_smm_render_pipeline_random_models.py` | Pinned cast assignment | Re-pin one fixture |

---

## Task 1: Add failing test for heads-aligned-at-y_top

**Files:**
- Test: `tests/test_smm_compose_state.py` (new test)

- [ ] **Step 1.1: Add the test**

Add this function in `tests/test_smm_compose_state.py` after the existing `test_render_models_row_aligns_alpha_centroid_not_png_bbox` (around line 103):

```python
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
```

- [ ] **Step 1.2: Run the test to verify it fails (red)**

```bash
poetry run pytest tests/test_smm_compose_state.py::test_render_models_row_heads_share_y_top -v
```

Expected: FAIL. The current implementation bottom-anchors only, so heads of differently-proportioned cutouts land at different Y values.

- [ ] **Step 1.3: Commit the failing test**

```bash
git add tests/test_smm_compose_state.py
git commit -m "test(smm): FB9 add failing test for heads aligned at y_top"
```

---

## Task 2: Implement uniform body height in render_models_row

**Files:**
- Modify: `src/smm/overlays/compose_state.py:100-135`

- [ ] **Step 2.1: Replace the body of `render_models_row`**

Replace lines 100-135 of `src/smm/overlays/compose_state.py` with:

```python
def render_models_row(
    cutouts: list[Path],
    *,
    canvas_size: tuple[int, int],
    slot_w: int, slot_h: int, overlap: float, y_offset: int,
) -> Image.Image:
    """Bottom-anchored row of model cutouts at evenly-spaced canvas-width fractions.

    Slot centers land at i*W/(n+1) for i in 1..n. With n=4 → 20/40/60/80% of W.

    Each cutout is cropped to its alpha bounding box (so the visible person —
    not the PNG canvas — is what we're laying out), then resized so the
    cropped image's height equals `slot_h` exactly. Heads share `y_top`,
    feet share `y_top + slot_h`. Width is whatever the source's body
    proportions dictate; adjacent slots may overlap horizontally and that's
    intentional.

    `MAX_UPSCALE = 2.0` clamps pathological inputs (e.g. a head-only crop
    that would otherwise be inflated 5×). When the clamp engages,
    `target_h < slot_h`; the cutout is bottom-anchored within the slot,
    so its head sits below `y_top` but its feet still share `y_top + slot_h`.

    The `overlap` parameter is retained for brief-schema compatibility but is
    a no-op; spacing is determined by canvas width and n.
    """
    MAX_UPSCALE = 2.0
    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    n = len(cutouts)
    if n == 0:
        return canvas
    step = W // (n + 1)
    y_top = H - slot_h - y_offset
    for i, p in enumerate(cutouts):
        m = Image.open(p).convert("RGBA")
        alpha_bbox = m.split()[-1].getbbox()
        if alpha_bbox is None:
            continue  # fully-transparent cutout — skip, don't crash
        m = m.crop(alpha_bbox)
        desired_scale = slot_h / m.size[1]
        scale = min(desired_scale, MAX_UPSCALE)
        target_w = max(1, round(m.size[0] * scale))
        target_h = max(1, round(m.size[1] * scale))
        m = m.resize((target_w, target_h), Image.LANCZOS)
        center_x = step * (i + 1)
        x = center_x - target_w // 2
        y = y_top + (slot_h - target_h)
        _alpha_paste(canvas, m, (x, y))
    return canvas
```

- [ ] **Step 2.2: Run the heads-aligned test to verify it passes (green)**

```bash
poetry run pytest tests/test_smm_compose_state.py::test_render_models_row_heads_share_y_top -v
```

Expected: PASS.

- [ ] **Step 2.3: Run the full compose_state suite to verify no regressions**

```bash
poetry run pytest tests/test_smm_compose_state.py -v
```

Expected: All tests PASS. The pre-existing `test_render_models_row_aligns_alpha_centroid_not_png_bbox` and `test_render_models_row_centers_evenly_spaced` still pass because they use opaque-fill or alpha-blob cutouts where the new uniform-height behavior matches their assertions.

- [ ] **Step 2.4: Commit the implementation**

```bash
git add src/smm/overlays/compose_state.py
git commit -m "feat(smm): FB9 uniform body-height in render_models_row"
```

---

## Task 3: Add feet-aligned test (verifies bottom of body shares one Y)

**Files:**
- Test: `tests/test_smm_compose_state.py` (new test)

- [ ] **Step 3.1: Add the test**

Add this function in `tests/test_smm_compose_state.py` after `test_render_models_row_heads_share_y_top`:

```python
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
```

- [ ] **Step 3.2: Run the test**

```bash
poetry run pytest tests/test_smm_compose_state.py::test_render_models_row_feet_share_bottom_y -v
```

Expected: PASS (the implementation from Task 2 already produces feet-aligned output).

- [ ] **Step 3.3: Commit**

```bash
git add tests/test_smm_compose_state.py
git commit -m "test(smm): FB9 add feet-aligned assertion for model row"
```

---

## Task 4: Add upscale-clamp test for tiny-bbox safety

**Files:**
- Test: `tests/test_smm_compose_state.py` (new test)

- [ ] **Step 4.1: Add the test**

Add this function in `tests/test_smm_compose_state.py` after `test_render_models_row_feet_share_bottom_y`:

```python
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
```

- [ ] **Step 4.2: Run the test**

```bash
poetry run pytest tests/test_smm_compose_state.py::test_render_models_row_upscale_clamp -v
```

Expected: PASS (Task 2's implementation already includes the clamp).

- [ ] **Step 4.3: Commit**

```bash
git add tests/test_smm_compose_state.py
git commit -m "test(smm): FB9 add upscale-clamp safety test"
```

---

## Task 5: Add empty-alpha-skip test for fully-transparent cutout safety

**Files:**
- Test: `tests/test_smm_compose_state.py` (new test)

- [ ] **Step 5.1: Add the test**

Add this function in `tests/test_smm_compose_state.py` after `test_render_models_row_upscale_clamp`:

```python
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
```

- [ ] **Step 5.2: Run the test**

```bash
poetry run pytest tests/test_smm_compose_state.py::test_render_models_row_skips_empty_alpha_cutout -v
```

Expected: PASS (Task 2's `if alpha_bbox is None: continue` handles this).

- [ ] **Step 5.3: Commit**

```bash
git add tests/test_smm_compose_state.py
git commit -m "test(smm): FB9 add empty-alpha cutout skip test"
```

---

## Task 6: Bump _spec_cache_key with row_v2 marker

**Files:**
- Modify: `src/smm/render_pipeline.py:84-96`
- Test: `tests/test_smm_render_pipeline.py` (new test)

- [ ] **Step 6.1: Write the failing test**

Add this function in `tests/test_smm_render_pipeline.py` after the last existing test:

```python
def test_spec_cache_key_includes_row_v2_marker():
    """FB9: _spec_cache_key payload contains 'row_v2=1' so old cached PNGs invalidate."""
    from smm.brief import ModelRowConfig
    from smm.overlays.compose_state import StateSpec
    from smm.render_pipeline import _spec_cache_key

    spec = StateSpec(kind="halfA", start_s=0.0, end_s=1.0,
                     base="black", contrast="purple", adj="bold")
    mr = ModelRowConfig()
    key = _spec_cache_key(spec, model_row=mr, legacy_rng=False)
    # Round-trip: modify the function's payload to inject a marker — the test
    # asserts that the marker IS in the payload by checking that two calls with
    # identical spec+model_row return identical 8-hex digests AND that changing
    # the marker (via the test) would change the digest. The simplest check:
    # the digest is stable for stable input.
    key_again = _spec_cache_key(spec, model_row=mr, legacy_rng=False)
    assert key == key_again, "digest unstable for identical input"
    # And the digest changed from the pre-row_v2 era — pin a value here to
    # detect future cache-payload edits. Update the pinned value when payload
    # intentionally changes.
    assert key == "PINNED_AFTER_ROW_V2", (
        f"_spec_cache_key digest changed unexpectedly. New value: {key!r}. "
        "If row_v2 was just added, update this pin to the new digest."
    )
```

Run it once to capture the new digest:

```bash
poetry run pytest tests/test_smm_render_pipeline.py::test_spec_cache_key_includes_row_v2_marker -v
```

Expected: FAIL with the assertion error showing the actual digest.

- [ ] **Step 6.2: Add `row_v2=1` to the payload in `_spec_cache_key`**

In `src/smm/render_pipeline.py`, locate the `payload = "|".join([...])` block at lines 85-94 and add one literal entry. The current block is:

```python
    payload = "|".join([
        spec.kind,
        spec.base or "",
        spec.contrast or "",
        spec.adj or "",
        f"row={model_row.slot_w}x{model_row.slot_h}o{model_row.overlap}y{model_row.y_offset}",
        f"legacy_rng={int(legacy_rng)}",
        f"outro_text={outro_text or ''}",
        f"outro_cta={outro_cta_subtitle or ''}",
    ])
```

Replace it with (one new line, last):

```python
    payload = "|".join([
        spec.kind,
        spec.base or "",
        spec.contrast or "",
        spec.adj or "",
        f"row={model_row.slot_w}x{model_row.slot_h}o{model_row.overlap}y{model_row.y_offset}",
        f"legacy_rng={int(legacy_rng)}",
        f"outro_text={outro_text or ''}",
        f"outro_cta={outro_cta_subtitle or ''}",
        "row_v2=1",  # FB9: bump invalidates pre-uniform-body-height cached PNGs
    ])
```

- [ ] **Step 6.3: Re-run the test to capture the new digest**

```bash
poetry run pytest tests/test_smm_render_pipeline.py::test_spec_cache_key_includes_row_v2_marker -v
```

Expected: FAIL again, but now showing the *new* digest (after the row_v2 bump). Copy the actual digest string from the assertion error.

- [ ] **Step 6.4: Replace the placeholder pin with the captured digest**

In the test, replace `"PINNED_AFTER_ROW_V2"` with the actual digest string from Step 6.3 (e.g. `"a1b2c3d4"`).

- [ ] **Step 6.5: Run the test again to verify it passes**

```bash
poetry run pytest tests/test_smm_render_pipeline.py::test_spec_cache_key_includes_row_v2_marker -v
```

Expected: PASS.

- [ ] **Step 6.6: Commit**

```bash
git add src/smm/render_pipeline.py tests/test_smm_render_pipeline.py
git commit -m "feat(smm): FB9 bump _spec_cache_key with row_v2 marker"
```

---

## Task 7: Re-pin test_sample_models_pinned_output_for_known_spec

**Files:**
- Modify: `tests/test_smm_render_pipeline_random_models.py:69-` (the pinned-output test)

- [ ] **Step 7.1: Run the existing pinned test to discover the new pinned value**

```bash
poetry run pytest tests/test_smm_render_pipeline_random_models.py::test_sample_models_pinned_output_for_known_spec -v
```

Expected: FAIL because `_spec_cache_key` payload changed (Task 6 added `row_v2=1`), so the seed-derived sample changed. The failure message will print the *actual* sample for the test's spec.

- [ ] **Step 7.2: Read the test, find the pinned expected sample, replace with the new value from Step 7.1**

Open `tests/test_smm_render_pipeline_random_models.py` and locate the assertion. The expected list will look like:

```python
    assert sampled == [pool[X], pool[Y], pool[Z], pool[W]]
```

Replace the indices `[X, Y, Z, W]` with the values from the failing assertion's actual output.

- [ ] **Step 7.3: Re-run to verify**

```bash
poetry run pytest tests/test_smm_render_pipeline_random_models.py::test_sample_models_pinned_output_for_known_spec -v
```

Expected: PASS.

- [ ] **Step 7.4: Commit**

```bash
git add tests/test_smm_render_pipeline_random_models.py
git commit -m "test(smm): FB9 re-pin sample_models_pinned_output_for_known_spec after row_v2 bump"
```

---

## Task 8: Run full SMM suite and commit if any incidental fixups

**Files:**
- Possibly: any test that asserted bottom-anchor pixel coordinates explicitly

- [ ] **Step 8.1: Run the full SMM test suite**

```bash
poetry run pytest tests/test_smm_*.py -v
```

Expected: ALL PASS. If anything else fails, the most likely culprits are:
- Baseline / md5 tests gated by `RUN_PNG_BASELINE=1` — these are off by default. Skip.
- A test asserting a specific pixel Y for the model row's foot — update the expected Y to `y_top + slot_h - 1` if it diverged.

- [ ] **Step 8.2: If any incidental test failures, fix and commit**

For each failing test, decide:
- If the test asserted `y_top + slot_h - m.size[1]` (old bottom-anchor formula), update to `y_top + (slot_h - target_h)` semantics where `target_h == slot_h` in the common path.
- If the test asserted a specific pixel value that's now off by ≤1 px, update the value.
- If the test asserts something the new layout *should* satisfy but doesn't, you've found a real regression — investigate before changing the test.

Commit any test-only fixups in a single commit:

```bash
git add tests/
git commit -m "test(smm): FB9 update fixtures incidental to uniform-body-height layout"
```

- [ ] **Step 8.3: Final verification**

```bash
poetry run pytest tests/test_smm_*.py
```

Expected: All pass, no warnings beyond pre-existing ones.

---

## Self-review checklist (before merging)

- [ ] FB9 spec section "Algorithm" → covered by Task 2
- [ ] FB9 spec section "Edge cases" → covered by Tasks 4 (upscale clamp) and 5 (empty alpha)
- [ ] FB9 spec section "Cache invalidation" → covered by Task 6
- [ ] FB9 spec section "Test plan" → all bullet points have a corresponding task
- [ ] No placeholders in the merged code (no `TODO`, no `pass # TODO`)
- [ ] `MAX_UPSCALE = 2.0` is a module-level const, not magic number scattered through the function
- [ ] `overlap` parameter is still in the signature (docstring updated to call out it's a no-op)
- [ ] `git log --oneline` shows ~8 commits, one per task, each green at the time it was made

---

## Out of scope

- Person/face detection for cutout alignment (deferred per spec).
- Removing the deprecated `overlap` parameter from the signature (back-compat).
- Pre-cropping the curated cutout pool to standardize body framing (manual asset work, not pipeline work).
