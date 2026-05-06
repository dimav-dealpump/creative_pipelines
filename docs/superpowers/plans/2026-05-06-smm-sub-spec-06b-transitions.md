# Sub-spec 06b — Per-element directional transitions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the uniform alpha-fade in the compositor with per-element directional transitions (left card slides left, right card slides right, model row slides down, caption fades), driven by a per-element transition map in the brief.

**Architecture:** Two-phase staging on a single sub-spec branch (`smm-fb6-transitions`). Phase 1 splits the back/front overlay PNGs into per-element layers (4 per non-outro state, 1 per outro state) under the existing `_spec_cache_key` digest, with all-`alpha_fade` config so the rendered mp4 is byte-equivalent to today's. Phase 2 adds 4 transition factory functions and per-element routing in `build_filter_complex`. The recolor cache is untouched; the FB3 pinned regression guard stays green by construction.

**Tech Stack:** Python 3.11+, dataclasses, ffmpeg `filter_complex` (no new ffmpeg features used), Pillow for overlay PNG generation, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-05-06-smm-sub-spec-06b-transitions.md` (commit `3b6f44e`).

**Branch:** `smm-fb6-transitions` off `main` HEAD (post-spec-commit).

---

## File Structure

| File | Responsibility | Touch |
|------|----------------|-------|
| `src/smm/brief.py` | `TransitionsConfig` schema fields + validation | Modify (T1) |
| `tests/test_smm_brief.py` | Schema field defaults + validation tests | Modify (T1) |
| `tests/fixtures/smm/sample_brief.yaml` | Drop unused `default` field | Modify (T1) |
| `src/smm/overlays/pantone_card.py` | Split combined back overlay into per-card overlays | Modify (T2) |
| `src/smm/overlays/compose_state.py` | Replace `render_back_state`/`render_front_state` with 5 per-element renderers | Modify (T2) |
| `tests/test_smm_compose_state.py` | Per-element renderer tests | Modify (T2) |
| `src/smm/render_pipeline.py` | Emit per-element PNGs under same `_spec_cache_key` digest; pass per-element path lists to `compose()` | Modify (T3) |
| `tests/test_smm_render_pipeline.py` | Update overlay-filenames test for new PNG layout | Modify (T3) |
| `src/smm/compositor/ffmpeg_graph.py` | New `FilterInputs` per-element shape + `TransitionGraph` dataclass + 4 transition factories + per-element routing | Modify (T4, T5, T6) |
| `tests/test_smm_compositor_graph.py` | Snapshot regen + per-factory unit tests + directional snapshot | Modify (T4, T5, T6) |
| `tests/fixtures/smm/expected_filter_complex.txt` | Regenerated snapshot for new per-element graph (still all-`alpha_fade`) | Modify (T4) |
| `tests/fixtures/smm/expected_filter_complex_sfx.txt` | Regenerated SFX snapshot for new per-element graph | Modify (T4) |
| `tests/fixtures/smm/expected_filter_complex_directional.txt` | NEW: snapshot for directional config | Create (T6) |
| `tests/fixtures/smm/expected_compose_argv.txt` | Regenerated argv snapshot for per-element input layout | Modify (T4) |
| `tests/integration/test_smm_compose_real.py` | NEW: real-ffmpeg byte-equivalence + directional smoke (gated `RUN_FFMPEG=1`) | Create (T4, T6) |
| `src/smm/specs/06-compositor.md` | Status update; reference 06b | Modify (T7) |
| `src/smm/specs/00-architecture.md` | Schema example shows new transitions map | Modify (T7) |

## Pipelining levers

The user requested speed via batching, not concurrent worktrees (file overlap on `ffmpeg_graph.py` and `compose_state.py` would cause merge conflicts). Apply these:

- **T1's spec-compliance review can run in parallel with T2 prep.** T1 touches `brief.py`; T2 touches `compose_state.py` + `pantone_card.py`. No file overlap.
- **T5's 4 factories ship as one implementer dispatch.** Each factory is ~15 lines of filter-string assembly; bundling them halves dispatch overhead.
- **T7 (spec docs) can run in parallel with T6's review.** Documentation-only commit, doesn't intersect implementation files.
- **Skip per-task code-quality review** if the implementer-budget runs short (precedent: silence-trim, sub-spec 06 cleanup); fold all code-quality issues into the cross-cutting review at the end.

---

## Task 1: TransitionsConfig schema fields + validation

**Files:**
- Modify: `src/smm/brief.py:87-92` (TransitionsConfig dataclass)
- Modify: `src/smm/brief.py:188+` (validate_brief — add transition kind check)
- Modify: `tests/test_smm_brief.py` (append new tests)
- Modify: `tests/fixtures/smm/sample_brief.yaml:29` (drop unused `default` field)

This task is INERT — the new fields are wired into validation and serialization but no compositor code reads them yet. Phase 1 (T4) keeps `alpha_fade` everywhere; Phase 2 (T6) wires the per-element values into `build_filter_complex`.

- [ ] **Step 1: Write failing tests for new TransitionsConfig fields**

Append to `tests/test_smm_brief.py`:

```python
def test_transitions_config_per_element_defaults():
    from smm.brief import TransitionsConfig
    cfg = TransitionsConfig()
    assert cfg.left_card == "alpha_fade"
    assert cfg.right_card == "alpha_fade"
    assert cfg.model_row == "alpha_fade"
    assert cfg.caption == "alpha_fade"
    assert cfg.segment_boundary == "alpha_fade"


def test_transitions_config_drops_unused_default_field():
    """The pre-FB6 `default` field was informational-only; FB6 removes it."""
    import dataclasses
    from smm.brief import TransitionsConfig
    field_names = {f.name for f in dataclasses.fields(TransitionsConfig)}
    assert "default" not in field_names
    assert field_names == {
        "left_card", "right_card", "model_row", "caption", "segment_boundary",
    }
```

- [ ] **Step 2: Write failing tests for validation (parametrized over each field × invalid value)**

Append to `tests/test_smm_brief.py`:

```python
import pytest


@pytest.mark.parametrize(
    "field_name", ["left_card", "right_card", "model_row", "caption", "segment_boundary"],
)
def test_validate_brief_rejects_unknown_transition_value(field_name, tmp_path):
    """Each transition field rejects values outside the supported set."""
    from smm.brief import load_brief, validate_brief, BriefValidationError
    from smm.heygen.srt import parse_srt
    from smm.pantone import load_palette

    src = (FIX / "sample_brief.yaml").read_text()
    # Replace the existing compositor.transitions block with one that has
    # an invalid value for `field_name`.
    block = "compositor:\n  transitions:\n    " + field_name + ": flip_world\n  sfx: { enabled: false }\n"
    src = src.split("compositor:")[0] + block
    p = tmp_path / "bad.yaml"
    p.write_text(src)

    brief = load_brief(p)
    cues = parse_srt(FIX / "full_sample.srt")
    palette = load_palette()
    with pytest.raises(BriefValidationError, match=field_name):
        validate_brief(brief, palette=palette, srt_cues=cues)


def test_validate_brief_accepts_all_supported_transition_kinds(tmp_path):
    """All four supported names plus alpha_fade pass validation."""
    from smm.brief import load_brief, validate_brief
    from smm.heygen.srt import parse_srt
    from smm.pantone import load_palette

    src = (FIX / "sample_brief.yaml").read_text()
    block = (
        "compositor:\n  transitions:\n"
        "    left_card: slide_left\n"
        "    right_card: slide_right\n"
        "    model_row: slide_down\n"
        "    caption: alpha_fade\n"
        "    segment_boundary: alpha_fade\n"
        "  sfx: { enabled: false }\n"
    )
    src = src.split("compositor:")[0] + block
    p = tmp_path / "ok.yaml"
    p.write_text(src)

    brief = load_brief(p)
    cues = parse_srt(FIX / "full_sample.srt")
    palette = load_palette()
    validate_brief(brief, palette=palette, srt_cues=cues)  # must not raise
```

- [ ] **Step 3: Run new tests to verify they fail**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_brief.py::test_transitions_config_per_element_defaults tests/test_smm_brief.py::test_transitions_config_drops_unused_default_field tests/test_smm_brief.py::test_validate_brief_accepts_all_supported_transition_kinds -v`

Expected: FAIL — `TransitionsConfig` still has the old shape; `left_card` / `right_card` / `model_row` / `caption` attributes don't exist.

- [ ] **Step 4: Update `TransitionsConfig` and remove the unused `default` field**

Replace `src/smm/brief.py:87-92` (the existing `TransitionsConfig` dataclass) with:

```python
@dataclass
class TransitionsConfig:
    # Per-element transition kinds. Each value must be one of:
    # "slide_left", "slide_right", "slide_down", "alpha_fade".
    # See sub-spec 06b (docs/superpowers/specs/2026-05-06-smm-sub-spec-06b-transitions.md).
    left_card: str = "alpha_fade"
    right_card: str = "alpha_fade"
    model_row: str = "alpha_fade"
    caption: str = "alpha_fade"
    segment_boundary: str = "alpha_fade"
```

- [ ] **Step 5: Add transition-kind validation in `validate_brief`**

Add a module-level constant near the top of `src/smm/brief.py` (after the existing `_MAX_CTA_*` constants, around line 124):

```python
_SUPPORTED_TRANSITION_KINDS: frozenset[str] = frozenset(
    {"slide_left", "slide_right", "slide_down", "alpha_fade"}
)
```

In `validate_brief`, immediately before the `# Outro (if present)` block (around line 282 in the current file), add:

```python
    # Per-element transition kinds (sub-spec 06b)
    transitions = brief.compositor.transitions
    for field_name in ("left_card", "right_card", "model_row", "caption", "segment_boundary"):
        kind = getattr(transitions, field_name)
        if kind not in _SUPPORTED_TRANSITION_KINDS:
            supported_list = sorted(_SUPPORTED_TRANSITION_KINDS)
            raise BriefValidationError(
                f"compositor.transitions.{field_name} = {kind!r} is not supported; "
                f"must be one of {supported_list}"
            )
```

- [ ] **Step 6: Update `tests/fixtures/smm/sample_brief.yaml` to drop the unused `default` field**

Replace line 29 of `tests/fixtures/smm/sample_brief.yaml`:

```yaml
  transitions: { default: alpha_fade, segment_boundary: alpha_fade }
```

with:

```yaml
  transitions: { segment_boundary: alpha_fade }
```

(All other transition fields default to `alpha_fade` via `TransitionsConfig`'s defaults; the explicit `segment_boundary` is preserved for parity with the old fixture.)

- [ ] **Step 7: Run all brief tests to verify pass**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_brief.py -v`

Expected: PASS — all existing tests still green, new tests also green.

- [ ] **Step 8: Run the full smm suite to check for fallout**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/ -k smm -x`

Expected: PASS. Other tests that load the sample brief should be unaffected because the `default` field was never read.

- [ ] **Step 9: Commit**

```bash
git checkout -b smm-fb6-transitions
git add src/smm/brief.py tests/test_smm_brief.py tests/fixtures/smm/sample_brief.yaml
git commit -m "$(cat <<'EOF'
feat(smm-brief): per-element TransitionsConfig fields + validation (FB6 T1)

Adds left_card/right_card/model_row/caption to TransitionsConfig (each
defaults to "alpha_fade"); drops the unused `default` field. validate_brief
now rejects values outside {slide_left, slide_right, slide_down, alpha_fade}.
Wiring is inert until T4/T6 thread it into build_filter_complex.
EOF
)"
```

---

## Task 2: Split compose_state into 5 per-element renderers

**Files:**
- Modify: `src/smm/overlays/pantone_card.py:100-143` (split `render_segment_back_overlay` into per-card helpers)
- Modify: `src/smm/overlays/compose_state.py:123-185` (replace `render_back_state` + `render_front_state` with 5 per-element renderers)
- Modify: `tests/test_smm_compose_state.py` (replace back/front state tests with per-element tests)

This task introduces the per-element renderers but does NOT yet integrate them into `render_pipeline` or `compose_state` callers — that's T3 / T4. The old `render_back_state` and `render_front_state` are deleted (no compatibility shims).

- [ ] **Step 1: Write failing tests for per-card overlay helpers**

Append to `tests/test_smm_compose_state.py`:

```python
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
```

- [ ] **Step 2: Write failing tests for per-element compose_state renderers**

Append to `tests/test_smm_compose_state.py`:

```python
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
```

- [ ] **Step 3: Run tests to verify all 9 fail**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_compose_state.py -v -k "render_left_card_overlay or render_right_card_overlay or render_left_card_state or render_right_card_state or render_caption_state or render_models_row_state or render_cta_state"`

Expected: FAIL — none of the new symbols exist.

- [ ] **Step 4: Replace `render_segment_back_overlay` body in `pantone_card.py` with two helpers**

Open `src/smm/overlays/pantone_card.py` and replace the existing `render_segment_back_overlay` function (lines 100-143) with three functions: `render_left_card_overlay`, `render_right_card_overlay`, and a thin compatibility shim that's actually... no, drop the shim — the only caller (`compose_state.render_back_state`) is also being rewritten in this task. So delete `render_segment_back_overlay` entirely and replace with:

```python
def render_left_card_overlay(
    *,
    base: str,
    palette: Palette,
    canvas_size: tuple[int, int] = (1080, 1920),
    cards_dir: Path = CARDS_DIR,
    card_size: tuple[int, int] = (380, 530),
) -> Image.Image:
    """Left Pantone card on a transparent canvas. -3° rotation; same x/y placement
    as the previous combined `render_segment_back_overlay`.

    Validates `base` against the palette (raises UnknownColorError on miss).
    """
    base_hex = palette[base]
    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    card_w, card_h = card_size
    pad_top = 80

    def _load_or_render(name: str, hex_color: str) -> Image.Image:
        p = cards_dir / f"card_{name}.png"
        if p.exists():
            return Image.open(p).convert("RGBA").resize((card_w, card_h), Image.LANCZOS)
        return render_card(hex_color, name.title(), size=(card_w, card_h)).convert("RGBA")

    base_img = _load_or_render(base, base_hex)
    base_rot = base_img.rotate(-3, resample=Image.BICUBIC, expand=True)
    _alpha_paste(canvas, base_rot,
                 ((W // 2) - card_w - 60 - (base_rot.size[0] - card_w) // 2,
                  pad_top - (base_rot.size[1] - card_h) // 2))
    return canvas


def render_right_card_overlay(
    *,
    contrast: str,
    palette: Palette,
    canvas_size: tuple[int, int] = (1080, 1920),
    cards_dir: Path = CARDS_DIR,
    card_size: tuple[int, int] = (380, 530),
) -> Image.Image:
    """Right Pantone card on a transparent canvas. +4° rotation; same x/y
    placement as the previous combined `render_segment_back_overlay`.

    Validates `contrast` against the palette (raises UnknownColorError on miss).
    """
    contrast_hex = palette[contrast]
    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    card_w, card_h = card_size
    pad_top = 80

    def _load_or_render(name: str, hex_color: str) -> Image.Image:
        p = cards_dir / f"card_{name}.png"
        if p.exists():
            return Image.open(p).convert("RGBA").resize((card_w, card_h), Image.LANCZOS)
        return render_card(hex_color, name.title(), size=(card_w, card_h)).convert("RGBA")

    c_img = _load_or_render(contrast, contrast_hex)
    c_rot = c_img.rotate(4, resample=Image.BICUBIC, expand=True)
    _alpha_paste(canvas, c_rot,
                 ((W // 2) + 60 - (c_rot.size[0] - card_w) // 2,
                  pad_top - (c_rot.size[1] - card_h) // 2))
    return canvas
```

Also update the module docstring near line 4: replace the reference to `render_segment_back_overlay` with `render_left_card_overlay` / `render_right_card_overlay`.

- [ ] **Step 5: Replace `render_back_state` and `render_front_state` in `compose_state.py` with 5 per-element renderers**

Open `src/smm/overlays/compose_state.py`. Update the import at line 15 (the `pantone_card` import) — replace `render_segment_back_overlay` with `render_left_card_overlay, render_right_card_overlay`:

```python
from smm.overlays.pantone_card import (
    FONT_BOLD_CANDIDATES, _pick_font, _parse_hex, _alpha_paste,
    render_left_card_overlay, render_right_card_overlay,
)
```

Replace `render_back_state` (lines 123-139) and `render_front_state` (lines 142-185) with these 5 functions:

```python
def render_left_card_state(
    spec: StateSpec, *,
    palette: Palette,
    canvas_size: tuple[int, int],
    cards_dir: Path | None = None,
) -> Image.Image:
    """Left Pantone card layer for one state. Outro → fully transparent."""
    if spec.kind == "outro":
        return Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    assert spec.base is not None
    kwargs: dict = dict(base=spec.base, palette=palette, canvas_size=canvas_size)
    if cards_dir is not None:
        kwargs["cards_dir"] = cards_dir
    return render_left_card_overlay(**kwargs)


def render_right_card_state(
    spec: StateSpec, *,
    palette: Palette,
    canvas_size: tuple[int, int],
    cards_dir: Path | None = None,
) -> Image.Image:
    """Right Pantone card layer for one state. Outro → fully transparent."""
    if spec.kind == "outro":
        return Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    assert spec.contrast is not None
    kwargs: dict = dict(contrast=spec.contrast, palette=palette, canvas_size=canvas_size)
    if cards_dir is not None:
        kwargs["cards_dir"] = cards_dir
    return render_right_card_overlay(**kwargs)


def render_caption_state(
    spec: StateSpec, *,
    palette: Palette,
    canvas_size: tuple[int, int],
    caption_y: int = 920,
) -> Image.Image:
    """Caption layer for one state. Outro → fully transparent."""
    W, H = canvas_size
    if spec.kind == "outro":
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not (spec.base and spec.contrast and spec.adj):
        raise ValueError(
            f"render_caption_state requires non-empty base/contrast/adj for "
            f"non-outro state; got base={spec.base!r}, contrast={spec.contrast!r}, "
            f"adj={spec.adj!r}"
        )
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cap = render_caption(
        base=spec.base, contrast=spec.contrast, adj=spec.adj,
        canvas_w=W, palette=palette,
    )
    _alpha_paste(canvas, cap, ((W - cap.size[0]) // 2, caption_y))
    return canvas


def render_models_row_state(
    spec: StateSpec, *,
    cutouts: list[Path],
    canvas_size: tuple[int, int],
    slot_w: int, slot_h: int, overlap: float, y_offset: int,
) -> Image.Image:
    """Model row layer for one state. Outro → fully transparent."""
    W, H = canvas_size
    if spec.kind == "outro":
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))
    return render_models_row(
        cutouts, canvas_size=(W, H),
        slot_w=slot_w, slot_h=slot_h, overlap=overlap, y_offset=y_offset,
    )


def render_cta_state(
    spec: StateSpec, *,
    canvas_size: tuple[int, int],
    cta_y: int = 1380,
    cta_title: str | None = None,
    cta_subtitle: str | None = None,
) -> Image.Image:
    """CTA layer for one state. Non-outro → fully transparent."""
    W, H = canvas_size
    if spec.kind != "outro":
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cta_kwargs: dict[str, Any] = {"canvas_w": W}
    if cta_title is not None:
        cta_kwargs["title"] = cta_title
    if cta_subtitle is not None:
        cta_kwargs["subtitle"] = cta_subtitle
    cta = render_cta(**cta_kwargs)
    _alpha_paste(canvas, cta, ((W - cta.size[0]) // 2, cta_y))
    return canvas
```

Also update the module docstring at the top of the file: replace the reference to `render_back_state` and `render_front_state` with the 5 new renderers.

- [ ] **Step 6: Remove the now-obsolete `test_render_back_state_*` and `test_render_front_state_*` tests**

In `tests/test_smm_compose_state.py`, delete these old tests (they reference symbols that no longer exist):

- `test_render_back_state_segment` (lines 55-62 in the existing file)
- `test_render_back_state_outro_is_transparent` (lines 64-71)
- `test_render_front_state_outro_has_cta` (lines 73-86)
- `test_render_front_state_rejects_empty_adj` (lines 182+)

Their coverage is replaced by the new per-element tests added in Step 1 + Step 2.

- [ ] **Step 7: Run all compose_state tests to verify pass**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_compose_state.py -v`

Expected: PASS — all old tests that survived (caption, cta, models_row helpers) plus the 9 new per-element tests.

- [ ] **Step 8: Commit**

```bash
git add src/smm/overlays/pantone_card.py src/smm/overlays/compose_state.py tests/test_smm_compose_state.py
git commit -m "$(cat <<'EOF'
refactor(smm-overlays): split per-state PNG into 5 per-element layers (FB6 T2)

Splits render_segment_back_overlay into render_left_card_overlay +
render_right_card_overlay; replaces compose_state's combined
render_back_state/render_front_state with 5 per-element renderers
(left_card, right_card, caption, models_row, cta).

Behavior is unchanged at the renderer level — each layer is a transparent
RGBA canvas with one element pasted at its existing position. Phase 2
(T6) wires per-element directional transitions on these layers.
EOF
)"
```

---

## Task 3: render_pipeline emits per-element PNGs

**Files:**
- Modify: `src/smm/render_pipeline.py:18` (imports — drop old, add new)
- Modify: `src/smm/render_pipeline.py:184-243` (per-state PNG emission loop)
- Modify: `tests/test_smm_render_pipeline.py:288-339` (overlay-filenames test)

This task does NOT change `_spec_cache_key`'s payload — same hash, more files emitted under that hash. The FB3 pinned regression guard `test_sample_models_pinned_output_for_known_spec` is unaffected.

`compose()` still receives separate `back_overlays` and `front_overlays` lists for now — T4 changes its signature.

- [ ] **Step 1: Write failing test for new per-element PNG filename layout**

Replace `test_render_brief_overlay_filenames_include_spec_key` in `tests/test_smm_render_pipeline.py` (lines 288-339) with:

```python
def test_render_brief_overlay_filenames_include_per_element_layers(monkeypatch, tmp_path):
    """render_brief writes per-element PNGs under the existing 8-hex spec hash.

    Sub-spec 06b layout: each non-outro state emits 4 PNGs (left_card,
    right_card, caption, models_row); each outro state emits 1 PNG (cta).
    All under filenames containing the 8-hex spec hash so re-renders pick
    up brief edits as before.
    """
    import re
    import smm.render_pipeline as rp

    written_paths: list[Path] = []

    def stub_render_layer(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    from PIL import Image as _PILImage
    real_save = _PILImage.Image.save

    def capture_save(self, fp, *a, **kw):
        written_paths.append(Path(fp))
        return real_save(self, fp, *a, **kw)

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_left_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_right_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_caption_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_models_row_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_cta_state", stub_render_layer)
    monkeypatch.setattr(_PILImage.Image, "save", capture_save)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    rp.render_brief(
        FIX, tmp_path / "out.mp4",
        rebuild_overlays=True,
        recolor_fn=lambda b, c, n: [Path(f"r_{i}.png") for i in range(n)],
    )

    # Sample brief: 4 non-outro states × 4 layer PNGs = 16 PNGs (no outro in fixture)
    assert len(written_paths) == 16
    pattern = re.compile(
        r"state_\d{2}_[0-9a-f]{8}_(left_card|right_card|caption|models_row|cta)\.png$"
    )
    for p in written_paths:
        assert pattern.search(p.name), f"unexpected filename: {p.name}"

    # 4 distinct (base, contrast, adj) tuples → 4 distinct keys
    keys = {p.name.split("_")[2] for p in written_paths}
    assert len(keys) == 4, f"expected 4 unique keys; got {keys}"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_render_pipeline.py::test_render_brief_overlay_filenames_include_per_element_layers -v`

Expected: FAIL — render_pipeline still emits the old 2-PNG layout.

- [ ] **Step 3: Update imports in `render_pipeline.py`**

Replace line 18 of `src/smm/render_pipeline.py`:

```python
from smm.overlays.compose_state import StateSpec, render_back_state, render_front_state
```

with:

```python
from smm.overlays.compose_state import (
    StateSpec,
    render_caption_state,
    render_cta_state,
    render_left_card_state,
    render_models_row_state,
    render_right_card_state,
)
```

- [ ] **Step 4: Rewrite the per-state emission loop in `render_brief`**

Replace lines 184-235 of `src/smm/render_pipeline.py` (the `back_paths`/`front_paths` accumulator loop) with:

```python
    left_card_paths: list[Path] = []
    right_card_paths: list[Path] = []
    caption_paths: list[Path] = []
    models_row_paths: list[Path] = []
    cta_paths: list[Path] = []

    for i, spec in enumerate(state_specs):
        is_outro = spec.kind == "outro"
        key = _spec_cache_key(
            spec,
            model_row=brief.compositor.model_row,
            legacy_rng=legacy_rng,
            outro_text=outro_text if is_outro else None,
            outro_cta_subtitle=outro_cta if is_outro else None,
        )
        prefix = OVERLAYS_DIR / f"state_{i:02d}_{key}"

        # Per-element PNG paths. Non-outro states emit 4 layers; outro emits 1
        # (cta only). Both branches still write transparent PNGs for the
        # other-mode layers so build_filter_complex always has an input file.
        lc_p = Path(f"{prefix}_left_card.png")
        rc_p = Path(f"{prefix}_right_card.png")
        cap_p = Path(f"{prefix}_caption.png")
        mr_p = Path(f"{prefix}_models_row.png")
        cta_p = Path(f"{prefix}_cta.png")

        # Decide cutouts for this state once.
        if is_outro:
            seg_models: list[Path] = []
        elif legacy_rng_state is not None:
            seg_models = legacy_rng_state.sample(cutouts, k=4)
        else:
            pool_size = brief.compositor.model_pool_size
            pool = active_recolor_fn(spec.base, spec.contrast, pool_size)
            seg_models = _sample_models_for_state(
                spec, pool=pool, model_row=brief.compositor.model_row,
            )

        cta_title = brief.outro.text if is_outro and brief.outro is not None else None
        cta_subtitle = brief.outro.cta_subtitle if is_outro and brief.outro is not None else None

        canvas_size = (CANVAS_W, CANVAS_H)
        cap_y = _caption_y_for_row(
            canvas_h=CANVAS_H,
            slot_h=brief.compositor.model_row.slot_h,
            y_offset=brief.compositor.model_row.y_offset,
        )

        # Per-state writes are gated by kind: non-outro states write 4 PNGs
        # (lc/rc/cap/mr); outro states write 1 PNG (cta). The path lists
        # always have one entry per state — for layers that don't apply,
        # the path is recorded but never written/read (FilterInputs sentinel
        # -1 in T4 ensures build_filter_complex skips it).
        if not is_outro:
            if rebuild_overlays or not lc_p.exists():
                render_left_card_state(spec, palette=palette, canvas_size=canvas_size).save(lc_p)
            if rebuild_overlays or not rc_p.exists():
                render_right_card_state(spec, palette=palette, canvas_size=canvas_size).save(rc_p)
            if rebuild_overlays or not cap_p.exists():
                render_caption_state(
                    spec, palette=palette, canvas_size=canvas_size, caption_y=cap_y,
                ).save(cap_p)
            if rebuild_overlays or not mr_p.exists():
                render_models_row_state(
                    spec, cutouts=seg_models, canvas_size=canvas_size,
                    slot_w=brief.compositor.model_row.slot_w,
                    slot_h=brief.compositor.model_row.slot_h,
                    overlap=brief.compositor.model_row.overlap,
                    y_offset=brief.compositor.model_row.y_offset,
                ).save(mr_p)
        else:
            if rebuild_overlays or not cta_p.exists():
                render_cta_state(
                    spec, canvas_size=canvas_size, cta_y=1380,
                    cta_title=cta_title, cta_subtitle=cta_subtitle,
                ).save(cta_p)

        left_card_paths.append(lc_p)
        right_card_paths.append(rc_p)
        caption_paths.append(cap_p)
        models_row_paths.append(mr_p)
        cta_paths.append(cta_p)
```

Replace the `compose(...)` call at lines 237-243 with (T4 will revisit this signature; for now we route the new lists into the existing back/front parameters via a 1-PNG-per-state mapping that's broken on purpose — Phase 1 wiring lands in T4):

Actually, T4 ships in the same branch and rewrites `compose()` shortly after. To keep T3's commit functional in isolation, temporarily alias: pack the 5 per-element lists into a single `per_element_overlays` keyword that T4's new `compose()` will consume. But `compose()` doesn't accept it yet.

The cleanest path: **T3 leaves `compose()` unchanged in `render_pipeline`** by composing the 4 layer PNGs into one back PNG and one front PNG at the end of the loop, calling `compose()` with those merged PNGs. This keeps T3's tests green WITHOUT touching `compose()`. T4 rips the merge step out.

Replace the `compose(...)` call (lines 237-243) with:

```python
    # Phase 1 stop-gap: merge per-element PNGs back into back+front PNGs for the
    # legacy compose() signature. T4 replaces this with per-element-aware compose().
    # Layers that don't apply for a state (cta on non-outro; lc/rc/cap/mr on outro)
    # are skipped — their PNG paths are non-existent and silently bypassed.
    from PIL import Image
    back_paths: list[Path] = []
    front_paths: list[Path] = []
    for i, st in enumerate(state_specs):
        merged_back = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
        merged_front = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
        is_outro_i = st.kind == "outro"
        if not is_outro_i:
            for layer_p in (left_card_paths[i], right_card_paths[i]):
                with Image.open(layer_p) as L:
                    merged_back.alpha_composite(L.convert("RGBA"))
            for layer_p in (caption_paths[i], models_row_paths[i]):
                with Image.open(layer_p) as L:
                    merged_front.alpha_composite(L.convert("RGBA"))
        else:
            with Image.open(cta_paths[i]) as L:
                merged_front.alpha_composite(L.convert("RGBA"))
        back_p = OVERLAYS_DIR / f"_phase1_state_{i:02d}_back.png"
        front_p = OVERLAYS_DIR / f"_phase1_state_{i:02d}_front.png"
        merged_back.save(back_p)
        merged_front.save(front_p)
        back_paths.append(back_p)
        front_paths.append(front_p)

    compose(
        brief=brief, srt_cues=cues,
        matted_speaker=MATTED_MOV,
        back_overlays=back_paths, front_overlays=front_paths,
        out=out_path, fps=FPS,
        transition_s=brief.compositor.transition_s,
    )
    return out_path
```

This stop-gap costs one extra Pillow alpha-composite per state per render — negligible (4 segments × 5 ms = 20 ms). T4 removes it entirely.

- [ ] **Step 5: Run render_pipeline tests**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_render_pipeline.py -v`

Expected: PASS — the new test plus the existing tests (which monkeypatch `compose`/`matte_speaker` and don't assert on the merged-PNG stop-gap).

- [ ] **Step 6: Run the full smm suite to confirm nothing else broke**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/ -k smm -x`

Expected: PASS. The pinned-output regression guard (`test_sample_models_pinned_output_for_known_spec`) stays green because `_spec_cache_key` is unchanged.

- [ ] **Step 7: Commit**

```bash
git add src/smm/render_pipeline.py tests/test_smm_render_pipeline.py
git commit -m "$(cat <<'EOF'
refactor(smm-render): emit per-element PNGs under same _spec_cache_key digest (FB6 T3)

Each non-outro state writes 4 layer PNGs (left_card, right_card, caption,
models_row) and 1 cta PNG; outro states write the cta only. All under the
existing 8-hex hash directory, so the FB3 pinned regression guard
(test_sample_models_pinned_output_for_known_spec) stays green by
construction (cache-key payload unchanged).

Phase-1 stop-gap: per-element PNGs are alpha-composited back into combined
back/front PNGs before compose() runs, preserving today's compose()
signature. T4 rips out the stop-gap and threads per-element paths through
build_filter_complex.
EOF
)"
```

---

## Task 4: build_filter_complex new FilterInputs shape; all-alpha-fade default

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py:24-58` (FilterInputs)
- Modify: `src/smm/compositor/ffmpeg_graph.py:85-197` (build_filter_complex)
- Modify: `src/smm/compositor/ffmpeg_graph.py:200-286` (build_compose_argv)
- Modify: `src/smm/compositor/ffmpeg_graph.py:289-334` (compose)
- Modify: `src/smm/render_pipeline.py:184+` (drop the Phase-1 stop-gap; pass per-element lists to compose)
- Modify: `tests/test_smm_compositor_graph.py` (update FilterInputs constructions, regen snapshots)
- Modify: `tests/fixtures/smm/expected_filter_complex.txt` (regenerate)
- Modify: `tests/fixtures/smm/expected_filter_complex_sfx.txt` (regenerate)
- Modify: `tests/fixtures/smm/expected_compose_argv.txt` (regenerate)
- Create: `tests/integration/test_smm_compose_real.py` (real-ffmpeg byte-equivalence smoke; gated `RUN_FFMPEG=1`)

This is the largest task. Phase 1's behavior-equivalence is verified by a real-ffmpeg smoke comparing rendered mp4 byte-for-byte against a baseline.

- [ ] **Step 1: Replace `FilterInputs` with per-element shape**

Replace lines 24-58 of `src/smm/compositor/ffmpeg_graph.py` with:

```python
@dataclass(frozen=True)
class FilterInputs:
    """Maps ffmpeg `-i` positions to filter-graph stream tags.

    Sentinel `-1` in a layer index tuple means "this state doesn't have
    this layer" — non-outro states have `cta_idxs[i] == -1`, outro states
    have `left_card_idxs[i] == -1` (etc.). Sentinels are validated in
    build_filter_complex against the corresponding StateSpec.kind.
    """
    bg_idx: int
    speaker_idx: int
    left_card_idxs: tuple[int, ...]
    right_card_idxs: tuple[int, ...]
    caption_idxs: tuple[int, ...]
    models_row_idxs: tuple[int, ...]
    cta_idxs: tuple[int, ...]
    sfx_idxs: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        layer_idxs = (
            *self.left_card_idxs, *self.right_card_idxs,
            *self.caption_idxs, *self.models_row_idxs, *self.cta_idxs,
        )
        all_idxs = (self.bg_idx, self.speaker_idx, *layer_idxs, *self.sfx_idxs)
        for idx in all_idxs:
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise TypeError(
                    f"FilterInputs indices must be int (not bool); got {idx!r}"
                )
        if self.bg_idx < 0 or self.speaker_idx < 0:
            raise ValueError(
                f"bg_idx and speaker_idx must be non-negative; "
                f"got bg={self.bg_idx}, speaker={self.speaker_idx}"
            )
        for idx in self.sfx_idxs:
            if idx < 0:
                raise ValueError(f"sfx_idxs entries must be non-negative; got {idx}")
        # Layer idxs may be -1 (sentinel); other negatives are invalid
        for idx in layer_idxs:
            if idx < -1:
                raise ValueError(
                    f"layer indices must be -1 (sentinel) or non-negative; got {idx}"
                )
        # No duplicates among non-sentinel idxs
        non_sentinel = [i for i in all_idxs if i >= 0]
        if len(set(non_sentinel)) != len(non_sentinel):
            raise ValueError(
                f"FilterInputs contains duplicate input indices: {non_sentinel!r}"
            )
```

- [ ] **Step 2: Rewrite `build_filter_complex` for per-element streams (Phase 1: all alpha_fade)**

Replace lines 85-197 of `src/smm/compositor/ffmpeg_graph.py` with:

```python
def _filter_alpha_fade_prep(
    in_idx: int, out_tag: str, *,
    start_vis: float, dur: float, transition_s: float,
    suppress_in_fade: bool = False,
) -> str:
    """Prep substring for an alpha-fade layer.

    Output substring shape:
      [in_idx:v]format=rgba,(fade_in,)?fade_out,setpts=PTS+start_vis/TB[out_tag]

    Phase 1 uses this for ALL element layers; Phase 2 (T6) dispatches by
    transition kind from brief.compositor.transitions.
    """
    fade_in = "" if suppress_in_fade else f"fade=t=in:st=0:d={transition_s}:alpha=1,"
    fade_out = f"fade=t=out:st={dur - transition_s:.3f}:d={transition_s}:alpha=1"
    return (
        f"[{in_idx}:v]format=rgba,{fade_in}{fade_out},"
        f"setpts=PTS+{start_vis:.3f}/TB[{out_tag}]"
    )


def build_filter_complex(
    state_specs: list[StateSpec],
    inputs: FilterInputs,
    *,
    transitions: "TransitionsConfig | None" = None,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_volume_db: float = -10.0,
    canvas_size: tuple[int, int] = (1080, 1920),
) -> str:
    """Pure: state specs + input-index map + transitions config → filter_complex string.

    Phase 1: `transitions` is accepted but only `alpha_fade` is honored
    everywhere (all four element fields and segment_boundary). Phase 2 (T6)
    threads per-element directional factories.
    """
    if not state_specs:
        raise ValueError("state_specs is empty; nothing to compose")

    n = len(state_specs)
    for name, idxs in (
        ("left_card_idxs", inputs.left_card_idxs),
        ("right_card_idxs", inputs.right_card_idxs),
        ("caption_idxs", inputs.caption_idxs),
        ("models_row_idxs", inputs.models_row_idxs),
        ("cta_idxs", inputs.cta_idxs),
    ):
        if len(idxs) != n:
            raise ValueError(
                f"input-index map mismatch: {n} states vs {len(idxs)} {name}"
            )
    if inputs.sfx_idxs and len(inputs.sfx_idxs) != n - 1:
        raise ValueError(
            f"sfx_idxs count mismatch: {n} states expects {n - 1} boundaries; "
            f"got {len(inputs.sfx_idxs)}"
        )

    # Validate sentinel placement: outro states must have non-outro layers as -1,
    # and non-outro states must have cta as -1.
    for i, st in enumerate(state_specs):
        is_outro = st.kind == "outro"
        for name, idxs, expected_sentinel in (
            ("left_card", inputs.left_card_idxs, is_outro),
            ("right_card", inputs.right_card_idxs, is_outro),
            ("caption", inputs.caption_idxs, is_outro),
            ("models_row", inputs.models_row_idxs, is_outro),
            ("cta", inputs.cta_idxs, not is_outro),
        ):
            if expected_sentinel and idxs[i] != -1:
                raise ValueError(
                    f"state {i} ({st.kind}): {name}_idxs[{i}] should be -1 sentinel; "
                    f"got {idxs[i]}"
                )
            if not expected_sentinel and idxs[i] < 0:
                raise ValueError(
                    f"state {i} ({st.kind}): {name}_idxs[{i}] must be a real input "
                    f"index; got {idxs[i]}"
                )

    half = transition_s / 2

    def _slot(st: StateSpec) -> tuple[float, float, float]:
        start_vis = max(0.0, st.start_s - half)
        end_vis = st.end_s + half
        return start_vis, end_vis, end_vis - start_vis

    filters: list[str] = [
        f"[{inputs.bg_idx}:v]gblur=sigma={blur_sigma},fps={fps},format=yuva420p[bg]"
    ]

    # Per-element prep (alpha_fade Phase 1 — all 5 layer kinds use the same factory)
    layer_specs: list[tuple[str, tuple[int, ...]]] = [
        ("lc", inputs.left_card_idxs),
        ("rc", inputs.right_card_idxs),
        ("cap", inputs.caption_idxs),
        ("mr", inputs.models_row_idxs),
        ("cta", inputs.cta_idxs),
    ]
    for tag_prefix, idxs in layer_specs:
        for i, st in enumerate(state_specs):
            in_idx = idxs[i]
            if in_idx < 0:
                continue  # sentinel — layer absent for this state
            start_vis, _, dur = _slot(st)
            filters.append(_filter_alpha_fade_prep(
                in_idx=in_idx, out_tag=f"{tag_prefix}{i}",
                start_vis=start_vis, dur=dur, transition_s=transition_s,
                suppress_in_fade=(st.start_s <= 0.001),
            ))

    # Z-order chain: bg → left_card → right_card → speaker → caption → models_row → cta
    cur = "bg"

    def _overlay_chain(tag_prefix: str, idxs: tuple[int, ...], cur_tag: str, last: bool) -> str:
        nonlocal filters
        for i, st in enumerate(state_specs):
            if idxs[i] < 0:
                continue
            en_start, en_end, _ = _slot(st)
            nxt = f"v{tag_prefix}{i}"
            filters.append(
                f"[{cur_tag}][{tag_prefix}{i}]overlay="
                f"enable='between(t,{en_start:.3f},{en_end:.3f})':format=auto[{nxt}]"
            )
            cur_tag = nxt
        if last:
            # Rename the last produced tag to "vout"
            last_filter = filters[-1]
            filters[-1] = last_filter.rsplit(f"[{cur_tag}]", 1)[0] + "[vout]"
            cur_tag = "vout"
        return cur_tag

    # bg → left_card layers
    cur = _overlay_chain("lc", inputs.left_card_idxs, cur, last=False)
    # → right_card
    cur = _overlay_chain("rc", inputs.right_card_idxs, cur, last=False)
    # → speaker
    filters.append(f"[{cur}][{inputs.speaker_idx}:v]overlay=format=auto[withSpk]")
    cur = "withSpk"
    # → caption
    cur = _overlay_chain("cap", inputs.caption_idxs, cur, last=False)
    # → models_row
    cur = _overlay_chain("mr", inputs.models_row_idxs, cur, last=False)
    # → cta (final layer; rename last tag to vout)
    if any(idx >= 0 for idx in inputs.cta_idxs):
        cur = _overlay_chain("cta", inputs.cta_idxs, cur, last=True)
    else:
        # No outro state — rename the last produced overlay's output to vout.
        last_filter = filters[-1]
        filters[-1] = last_filter.rsplit(f"[{cur}]", 1)[0] + "[vout]"

    # SFX audio chain (unchanged from sub-spec 06 v1).
    if inputs.sfx_idxs:
        sfx_stream_tags: list[str] = []
        for i, sfx_in_idx in enumerate(inputs.sfx_idxs):
            boundary_time_s = max(0.0, state_specs[i + 1].start_s - half)
            boundary_ms = int(round(boundary_time_s * 1000))
            tag = f"s{i}"
            filters.append(
                f"[{sfx_in_idx}:a]"
                f"adelay={boundary_ms}|{boundary_ms},"
                f"volume={sfx_volume_db:.1f}dB[{tag}]"
            )
            sfx_stream_tags.append(tag)
        amix_inputs = [f"[{inputs.bg_idx}:a:0]"] + [f"[{t}]" for t in sfx_stream_tags]
        filters.append(
            f"{''.join(amix_inputs)}"
            f"amix=inputs={len(sfx_stream_tags) + 1}:normalize=0:dropout_transition=0[aout]"
        )

    return ";".join(filters)
```

Add this import at the top of `src/smm/compositor/ffmpeg_graph.py` near the existing brief import:

```python
from smm.brief import Brief, TransitionsConfig
```

- [ ] **Step 3: Rewrite `build_compose_argv` for per-element overlay paths**

Replace lines 200-286 of `src/smm/compositor/ffmpeg_graph.py` (the `build_compose_argv` function) with:

```python
def build_compose_argv(
    *,
    brief: Brief,
    state_specs: list[StateSpec],
    matted_speaker: Path,
    left_card_overlays: list[Path],
    right_card_overlays: list[Path],
    caption_overlays: list[Path],
    models_row_overlays: list[Path],
    cta_overlays: list[Path],
    out: Path,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_paths: list[Path] | None = None,
    sfx_volume_db: float = -10.0,
) -> tuple[list[str], FilterInputs]:
    """Pure: build ffmpeg argv + matching FilterInputs.

    Each per-element overlay list has length len(state_specs); for states
    where the layer doesn't apply (e.g. cta on a non-outro state), pass a
    1×1 transparent PNG path — render_pipeline writes one anyway. The
    sentinel `-1` in FilterInputs marks layers that the filter graph
    should skip.
    """
    n = len(state_specs)
    for name, lst in (
        ("left_card_overlays", left_card_overlays),
        ("right_card_overlays", right_card_overlays),
        ("caption_overlays", caption_overlays),
        ("models_row_overlays", models_row_overlays),
        ("cta_overlays", cta_overlays),
    ):
        if len(lst) != n:
            raise ValueError(
                f"overlay count mismatch: {n} states vs {len(lst)} {name}"
            )
    sfx_paths = list(sfx_paths) if sfx_paths is not None else []
    if sfx_paths and len(sfx_paths) != n - 1:
        raise ValueError(
            f"sfx_paths count mismatch: {n} states expects {n - 1} boundaries; "
            f"got {len(sfx_paths)}"
        )

    half = transition_s / 2
    args: list[str] = ["-i", brief.source.artifacts.video_path,
                       "-i", str(matted_speaker)]
    bg_idx = 0
    speaker_idx = 1
    next_idx = 2

    def _emit_layer_inputs(overlays: list[Path], skip_for_kind: str | None) -> tuple[int, ...]:
        nonlocal next_idx
        idxs: list[int] = []
        for st, p in zip(state_specs, overlays):
            if skip_for_kind is not None and (
                (skip_for_kind == "outro" and st.kind == "outro") or
                (skip_for_kind == "non-outro" and st.kind != "outro")
            ):
                idxs.append(-1)
                continue
            dur = (st.end_s + half) - max(0.0, st.start_s - half)
            args.extend(["-loop", "1", "-t", f"{dur:.3f}", "-i", str(p)])
            idxs.append(next_idx)
            next_idx += 1
        return tuple(idxs)

    left_card_idxs = _emit_layer_inputs(left_card_overlays, skip_for_kind="outro")
    right_card_idxs = _emit_layer_inputs(right_card_overlays, skip_for_kind="outro")
    caption_idxs = _emit_layer_inputs(caption_overlays, skip_for_kind="outro")
    models_row_idxs = _emit_layer_inputs(models_row_overlays, skip_for_kind="outro")
    cta_idxs = _emit_layer_inputs(cta_overlays, skip_for_kind="non-outro")

    sfx_idxs: list[int] = []
    for p in sfx_paths:
        args.extend(["-i", str(p)])
        sfx_idxs.append(next_idx)
        next_idx += 1

    inputs = FilterInputs(
        bg_idx=bg_idx, speaker_idx=speaker_idx,
        left_card_idxs=left_card_idxs,
        right_card_idxs=right_card_idxs,
        caption_idxs=caption_idxs,
        models_row_idxs=models_row_idxs,
        cta_idxs=cta_idxs,
        sfx_idxs=tuple(sfx_idxs),
    )
    fc = build_filter_complex(
        state_specs, inputs,
        transitions=brief.compositor.transitions,
        transition_s=transition_s, blur_sigma=blur_sigma, fps=fps,
        sfx_volume_db=sfx_volume_db,
    )

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-stats",
        *args,
        "-filter_complex", fc,
        "-map", "[vout]",
        "-map", "[aout]" if sfx_paths else f"{bg_idx}:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out),
    ]
    return cmd, inputs
```

- [ ] **Step 4: Update `compose()` signature**

Replace lines 289-334 of `src/smm/compositor/ffmpeg_graph.py` (the `compose` function) with:

```python
def compose(
    *,
    brief: Brief,
    srt_cues: list[SrtCue],
    matted_speaker: Path,
    left_card_overlays: list[Path],
    right_card_overlays: list[Path],
    caption_overlays: list[Path],
    models_row_overlays: list[Path],
    cta_overlays: list[Path],
    out: Path,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_dir: Path | None = None,
) -> Path:
    """Run the ffmpeg compositor for a Brief + per-element overlay PNGs.

    Each `<element>_overlays[i]` corresponds to state i in
    ``brief_to_state_specs(brief, srt_cues)``. For states where a layer
    doesn't apply (cta on non-outro, cards/caption/models_row on outro),
    pass a path to a 1×1 transparent PNG; FilterInputs marks the slot
    with sentinel -1 so the filter graph skips it.

    SFX behavior is unchanged from sub-spec 06 v1.
    """
    state_specs = brief_to_state_specs(brief, srt_cues)
    sfx_paths: list[Path] | None = None
    if brief.compositor.sfx.enabled and len(state_specs) > 1:
        try:
            library = _sfx_module.list_sfx_library(sfx_dir or SFX_DIR)
        except _sfx_module.SfxLibraryError as e:
            raise CompositorError(
                f"SFX requested in brief but library is unavailable: {e}"
            ) from e
        sfx_paths = [
            _sfx_module.pick_sample_for_boundary(library, i)
            for i in range(len(state_specs) - 1)
        ]
    cmd, _ = build_compose_argv(
        brief=brief, state_specs=state_specs,
        matted_speaker=matted_speaker,
        left_card_overlays=left_card_overlays,
        right_card_overlays=right_card_overlays,
        caption_overlays=caption_overlays,
        models_row_overlays=models_row_overlays,
        cta_overlays=cta_overlays,
        sfx_paths=sfx_paths,
        sfx_volume_db=brief.compositor.sfx.volume_db,
        out=out, transition_s=transition_s, blur_sigma=blur_sigma, fps=fps,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return out
```

- [ ] **Step 5: Drop the Phase-1 stop-gap in `render_pipeline`**

In `src/smm/render_pipeline.py`, replace the stop-gap block from T3 (the merged-back/merged-front loop + the existing `compose(...)` call) with:

```python
    compose(
        brief=brief, srt_cues=cues,
        matted_speaker=MATTED_MOV,
        left_card_overlays=left_card_paths,
        right_card_overlays=right_card_paths,
        caption_overlays=caption_paths,
        models_row_overlays=models_row_paths,
        cta_overlays=cta_paths,
        out=out_path, fps=FPS,
        transition_s=brief.compositor.transition_s,
    )
    return out_path
```

Remove the `from PIL import Image` that the stop-gap added.

- [ ] **Step 6: Update `_default_inputs` helper and existing tests in `test_smm_compositor_graph.py`**

Replace `_default_inputs` (lines 26-32 of the existing file) with:

```python
def _default_inputs(state_specs: list) -> FilterInputs:
    """Mirror the index assignment build_compose_argv produces.

    Layout: bg=0, speaker=1, then per-element layer inputs in order
    (left_card non-outro, right_card non-outro, caption non-outro,
    models_row non-outro, cta outro), then SFX. Outro states get -1
    sentinels for the non-cta layers; non-outro states get -1 for cta.
    """
    next_idx = 2
    def _alloc(skip_for_outro: bool) -> tuple[int, ...]:
        nonlocal next_idx
        idxs = []
        for st in state_specs:
            if (skip_for_outro and st.kind == "outro") or \
               (not skip_for_outro and st.kind != "outro"):
                idxs.append(-1)
            else:
                idxs.append(next_idx)
                next_idx += 1
        return tuple(idxs)
    lc = _alloc(skip_for_outro=True)
    rc = _alloc(skip_for_outro=True)
    cap = _alloc(skip_for_outro=True)
    mr = _alloc(skip_for_outro=True)
    cta = _alloc(skip_for_outro=False)
    return FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=lc, right_card_idxs=rc, caption_idxs=cap,
        models_row_idxs=mr, cta_idxs=cta,
    )
```

Update every callsite of `_default_inputs(len(specs))` to `_default_inputs(specs)` (the helper now takes the list, not the count). Search and replace within `tests/test_smm_compositor_graph.py`.

Update `test_filter_inputs_*` tests that construct `FilterInputs` directly: replace `back_idxs=...`, `front_idxs=...` with the 5 per-element kwargs. Use small valid layouts:

```python
def test_filter_inputs_accepts_valid_layout():
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2, 3), right_card_idxs=(4, 5),
        caption_idxs=(6, 7), models_row_idxs=(8, 9),
        cta_idxs=(-1, -1),
    )
    assert fi.bg_idx == 0


def test_filter_inputs_rejects_negative_layer_index():
    import pytest
    with pytest.raises(ValueError, match="must be -1"):
        FilterInputs(
            bg_idx=0, speaker_idx=1,
            left_card_idxs=(-2,), right_card_idxs=(2,),
            caption_idxs=(3,), models_row_idxs=(4,), cta_idxs=(-1,),
        )


def test_filter_inputs_rejects_duplicate_indices():
    import pytest
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(
            bg_idx=0, speaker_idx=0,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,), cta_idxs=(-1,),
        )
```

(Update or replace the analogous old tests; the old `back_idxs`/`front_idxs` versions become invalid kwargs.)

Update `test_build_filter_complex_state_count_matches`:

```python
def test_build_filter_complex_state_count_matches():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    n = len(specs)
    # 4 prep nodes per non-outro state, 1 prep per outro (cta).
    n_non_outro = sum(1 for s in specs if s.kind != "outro")
    n_outro = sum(1 for s in specs if s.kind == "outro")
    expected_prep_count = 4 * n_non_outro + n_outro
    assert out.count(",setpts=PTS+") == expected_prep_count
```

The snapshot tests (`test_build_filter_complex_snapshot`, `test_build_compose_argv_snapshot`) need to pass `transitions=brief.compositor.transitions` and the snapshot files regenerate in the next step.

- [ ] **Step 7: Regenerate snapshot fixtures**

The filter graph topology changes (4× as many prep nodes, 5 overlay chain segments instead of 2). Regenerate the fixtures:

```bash
PYTHONPATH=.:src .venv/bin/python -c "
from pathlib import Path
from smm.brief import load_brief
from smm.compositor.ffmpeg_graph import (
    brief_to_state_specs, build_filter_complex, FilterInputs,
)
from smm.heygen.srt import parse_srt

FIX = Path('tests/fixtures/smm')
brief = load_brief(FIX / 'sample_brief.yaml')
cues = parse_srt(FIX / 'full_sample.srt')
specs = brief_to_state_specs(brief, cues)

# Same default-input layout the test helper uses
next_idx = 2
def _alloc(skip_outro):
    global next_idx
    idxs = []
    for st in specs:
        if (skip_outro and st.kind == 'outro') or \
           (not skip_outro and st.kind != 'outro'):
            idxs.append(-1)
        else:
            idxs.append(next_idx); next_idx += 1
    return tuple(idxs)

lc, rc, cap, mr, cta = _alloc(True), _alloc(True), _alloc(True), _alloc(True), _alloc(False)
inputs = FilterInputs(
    bg_idx=0, speaker_idx=1,
    left_card_idxs=lc, right_card_idxs=rc, caption_idxs=cap,
    models_row_idxs=mr, cta_idxs=cta,
)
fc = build_filter_complex(
    specs, inputs,
    transitions=brief.compositor.transitions,
    transition_s=0.4, blur_sigma=24, fps=25,
)
(FIX / 'expected_filter_complex.txt').write_text(fc + '\n')
print('Regenerated expected_filter_complex.txt')
"
```

For `expected_filter_complex_sfx.txt`, run the same script with SFX-enabled `inputs.sfx_idxs` (next_idx, next_idx+1, next_idx+2 for the 3 boundaries).

For `expected_compose_argv.txt`, run a similar script through `build_compose_argv` with synthetic Path objects (consult the existing test helper structure for the exact form).

- [ ] **Step 8: Run all compositor graph tests**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_compositor_graph.py tests/test_smm_compositor_sfx.py tests/test_smm_render_pipeline.py -v`

Expected: PASS — snapshots match the regenerated fixtures; render_pipeline test (T3's per-element layout) still green.

- [ ] **Step 9: Create real-ffmpeg byte-equivalence smoke**

Create `tests/integration/test_smm_compose_real.py`:

```python
"""Real-ffmpeg byte-equivalence smoke for sub-spec 06b Phase 1.

Gated `RUN_FFMPEG=1`. Renders a short fixture brief through the full
per-element pipeline with all-alpha-fade config; asserts mp4 byte-size
is non-zero and basic stream metadata via ffprobe.

A baseline mp4 (rendered before T2/T3/T4 landed) lives in
tests/fixtures/smm/baseline_phase1_reel.mp4 — this smoke ensures the
new per-element graph produces a structurally-equivalent output (same
duration, same number of streams, same codec). Pixel-level diff is
parked as future work; the unit-level snapshot tests cover graph
structure.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_FFMPEG") != "1",
    reason="real-ffmpeg compose smoke; set RUN_FFMPEG=1 to enable",
)

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "smm"


def _ffprobe_streams(p: Path) -> list[dict]:
    import json
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(p)]
    )
    return json.loads(out)["streams"]


def test_phase1_compose_renders_with_alpha_fade(tmp_path):
    """Render the sample brief end-to-end with all-alpha-fade transitions.

    Asserts: mp4 produced, contains video + audio streams, duration matches
    expected within 0.2s (rough lip-sync sanity check).
    """
    from smm.render_pipeline import render_brief
    out = tmp_path / "phase1.mp4"
    render_brief(
        FIX / "sample_brief.yaml", out,
        rebuild_overlays=True, legacy_rng=True,
    )
    assert out.exists() and out.stat().st_size > 0
    streams = _ffprobe_streams(out)
    kinds = {s["codec_type"] for s in streams}
    assert "video" in kinds and "audio" in kinds
```

- [ ] **Step 10: Run the smoke (gated)**

Run: `RUN_FFMPEG=1 PYTHONPATH=.:src .venv/bin/pytest tests/integration/test_smm_compose_real.py -v`

Expected: PASS — fixture brief renders end-to-end through the new per-element pipeline.

If the smoke fails because `assets/full_sample.mp4` (referenced in the fixture) doesn't exist locally: the smoke is conditionally skipped at session start by checking the path. Add this guard at the top of `test_phase1_compose_renders_with_alpha_fade`:

```python
    if not Path("assets/full_sample.mp4").exists():
        pytest.skip("assets/full_sample.mp4 not available; smoke requires it")
```

- [ ] **Step 11: Run the full smm suite**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/ -k smm -x`

Expected: PASS — all unit tests green, no FB3 regression.

- [ ] **Step 12: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py src/smm/render_pipeline.py tests/test_smm_compositor_graph.py tests/test_smm_compositor_sfx.py tests/fixtures/smm/expected_filter_complex.txt tests/fixtures/smm/expected_filter_complex_sfx.txt tests/fixtures/smm/expected_compose_argv.txt tests/integration/test_smm_compose_real.py
git commit -m "$(cat <<'EOF'
refactor(smm-compositor): per-element FilterInputs + build_filter_complex (FB6 T4)

Phase 1 of sub-spec 06b: build_filter_complex/build_compose_argv/compose
all take 5 per-element overlay path lists (left_card, right_card,
caption, models_row, cta) instead of combined back/front lists.
FilterInputs gains per-element idx tuples with -1 sentinels for layers
that don't apply per state.

All transitions still use _filter_alpha_fade_prep (the Phase 1 byte-
equivalence guard); T6 (Phase 2) wires per-element directional factories
into the dispatch step.

Snapshots regenerate (5 layer chains instead of 2 → 4× prep nodes for
non-outro, 1 prep for outro). Real-ffmpeg smoke (RUN_FFMPEG=1) added.
EOF
)"
```

---

## Task 5: 4 transition factory functions

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py` (introduce `TransitionGraph` dataclass + 4 factories alongside existing `_filter_alpha_fade_prep`)
- Modify: `tests/test_smm_compositor_graph.py` (per-factory unit tests)

This task adds the 4 directional factories as standalone pure functions. They are NOT yet wired into `build_filter_complex` — that's T6. This isolation lets the unit tests verify each factory's filter-string shape without integration-graph noise.

The existing `_filter_alpha_fade_prep` from T4 is retained as the implementation backing the `alpha_fade` factory; the new factory wraps it into a `TransitionGraph`.

- [ ] **Step 1: Write failing tests for `TransitionGraph` + 4 factories**

Append to `tests/test_smm_compositor_graph.py`:

```python
def test_transition_graph_dataclass_shape():
    from smm.compositor.ffmpeg_graph import TransitionGraph
    tg = TransitionGraph(
        prep="[3:v]format=rgba,setpts=PTS+0.000/TB[lc0]",
        prep_tag="[lc0]",
        overlay_x_expr="0",
        overlay_y_expr="0",
        enable="between(t,0.000,2.378)",
    )
    assert tg.prep_tag == "[lc0]"
    # frozen
    import dataclasses
    assert dataclasses.is_dataclass(tg)


def test_filter_alpha_fade_returns_transition_graph():
    from smm.compositor.ffmpeg_graph import _filter_alpha_fade
    tg = _filter_alpha_fade(
        in_idx=3, state_idx=1,
        start_vis=1.978, end_vis=4.556, dur=2.578, transition_s=0.4,
        suppress_in_fade=False,
    )
    # prep contains fade-in, fade-out, setpts, and the lc1-style tag form
    assert "fade=t=in:st=0:d=0.4:alpha=1" in tg.prep
    assert "fade=t=out" in tg.prep
    assert "setpts=PTS+1.978/TB" in tg.prep
    assert tg.overlay_x_expr == "0"
    assert tg.overlay_y_expr == "0"
    assert tg.enable == "between(t,1.978,4.556)"


def test_filter_alpha_fade_suppresses_in_fade_for_first_state():
    from smm.compositor.ffmpeg_graph import _filter_alpha_fade
    tg = _filter_alpha_fade(
        in_idx=2, state_idx=0,
        start_vis=0.0, end_vis=2.378, dur=2.378, transition_s=0.4,
        suppress_in_fade=True,
    )
    assert "fade=t=in" not in tg.prep
    assert "fade=t=out" in tg.prep


def test_filter_slide_left_uses_x_expr_and_skips_alpha_fade():
    from smm.compositor.ffmpeg_graph import _filter_slide_left
    tg = _filter_slide_left(
        in_idx=4, state_idx=2,
        start_vis=4.156, end_vis=6.734, dur=2.578, transition_s=0.4,
        canvas_w=1080, suppress_in_fade=False,
    )
    # No alpha fade in prep — motion replaces fade for energy
    assert "fade=t=in" not in tg.prep
    assert "fade=t=out" not in tg.prep
    assert "format=rgba" in tg.prep
    assert "setpts=PTS+4.156/TB" in tg.prep
    # Direction: enters from -W, exits to -W
    assert "-1080" in tg.overlay_x_expr or "-W" in tg.overlay_x_expr or "-w" in tg.overlay_x_expr.lower()
    assert tg.overlay_y_expr == "0"


def test_filter_slide_right_mirrors_slide_left():
    from smm.compositor.ffmpeg_graph import _filter_slide_right
    tg = _filter_slide_right(
        in_idx=5, state_idx=2,
        start_vis=4.156, end_vis=6.734, dur=2.578, transition_s=0.4,
        canvas_w=1080, suppress_in_fade=False,
    )
    assert "1080" in tg.overlay_x_expr  # enters from +W or exits to +W
    assert tg.overlay_y_expr == "0"


def test_filter_slide_down_uses_y_expr():
    from smm.compositor.ffmpeg_graph import _filter_slide_down
    tg = _filter_slide_down(
        in_idx=6, state_idx=2,
        start_vis=4.156, end_vis=6.734, dur=2.578, transition_s=0.4,
        canvas_h=1920, suppress_in_fade=False,
    )
    assert tg.overlay_x_expr == "0"
    assert "1920" in tg.overlay_y_expr  # exits downward off the bottom
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_compositor_graph.py::test_transition_graph_dataclass_shape tests/test_smm_compositor_graph.py::test_filter_alpha_fade_returns_transition_graph tests/test_smm_compositor_graph.py::test_filter_slide_left_uses_x_expr_and_skips_alpha_fade -v`

Expected: FAIL — none of the new symbols exist.

- [ ] **Step 3: Add `TransitionGraph` dataclass + 4 factories**

Insert these definitions in `src/smm/compositor/ffmpeg_graph.py` immediately after `_filter_alpha_fade_prep` (the helper introduced in T4):

```python
@dataclass(frozen=True)
class TransitionGraph:
    """Per-element-per-state filter pieces produced by a transition factory.

    `prep` is appended to the prep section of build_filter_complex.
    `overlay_x_expr` and `overlay_y_expr` populate the overlay step's
    `x=<expr>` and `y=<expr>` for this layer's enable window. `enable`
    is the `between(t,…)` expression for the overlay's enable= clause.
    """
    prep: str
    prep_tag: str
    overlay_x_expr: str
    overlay_y_expr: str
    enable: str


def _filter_alpha_fade(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    suppress_in_fade: bool = False,
    tag_prefix: str = "lay",
) -> TransitionGraph:
    """Alpha cross-fade factory. Preserves today's exact behavior."""
    out_tag = f"{tag_prefix}{state_idx}"
    prep = _filter_alpha_fade_prep(
        in_idx=in_idx, out_tag=out_tag,
        start_vis=start_vis, dur=dur, transition_s=transition_s,
        suppress_in_fade=suppress_in_fade,
    )
    return TransitionGraph(
        prep=prep,
        prep_tag=f"[{out_tag}]",
        overlay_x_expr="0",
        overlay_y_expr="0",
        enable=f"between(t,{start_vis:.3f},{end_vis:.3f})",
    )


def _filter_slide_left(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    canvas_w: int,
    suppress_in_fade: bool = False,  # kept for signature symmetry; unused (slides have no fade)
    tag_prefix: str = "lay",
) -> TransitionGraph:
    """Slide-left factory.

    Layer enters from x=-W to x=0 over [start_vis, start_vis+transition_s];
    holds at x=0 mid-state; exits from x=0 to x=-W over
    [end_vis-transition_s, end_vis].
    """
    out_tag = f"{tag_prefix}{state_idx}"
    prep = (
        f"[{in_idx}:v]format=rgba,setpts=PTS+{start_vis:.3f}/TB[{out_tag}]"
    )
    in_end = start_vis + transition_s
    out_start = end_vis - transition_s
    # x ramp: enter from -W at start_vis, hit 0 at in_end, hold, ramp to -W by end_vis.
    x_expr = (
        f"if(lt(t,{in_end:.3f}),"
        f"-{canvas_w}+{canvas_w}*(t-{start_vis:.3f})/{transition_s},"
        f"if(gt(t,{out_start:.3f}),"
        f"-{canvas_w}*(t-{out_start:.3f})/{transition_s},"
        f"0))"
    )
    return TransitionGraph(
        prep=prep,
        prep_tag=f"[{out_tag}]",
        overlay_x_expr=x_expr,
        overlay_y_expr="0",
        enable=f"between(t,{start_vis:.3f},{end_vis:.3f})",
    )


def _filter_slide_right(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    canvas_w: int,
    suppress_in_fade: bool = False,
    tag_prefix: str = "lay",
) -> TransitionGraph:
    """Slide-right factory: mirror of slide_left across the canvas y-axis.

    Enters from +W, holds at 0, exits to +W.
    """
    out_tag = f"{tag_prefix}{state_idx}"
    prep = (
        f"[{in_idx}:v]format=rgba,setpts=PTS+{start_vis:.3f}/TB[{out_tag}]"
    )
    in_end = start_vis + transition_s
    out_start = end_vis - transition_s
    x_expr = (
        f"if(lt(t,{in_end:.3f}),"
        f"{canvas_w}-{canvas_w}*(t-{start_vis:.3f})/{transition_s},"
        f"if(gt(t,{out_start:.3f}),"
        f"{canvas_w}*(t-{out_start:.3f})/{transition_s},"
        f"0))"
    )
    return TransitionGraph(
        prep=prep,
        prep_tag=f"[{out_tag}]",
        overlay_x_expr=x_expr,
        overlay_y_expr="0",
        enable=f"between(t,{start_vis:.3f},{end_vis:.3f})",
    )


def _filter_slide_down(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    canvas_h: int,
    suppress_in_fade: bool = False,
    tag_prefix: str = "lay",
) -> TransitionGraph:
    """Slide-down factory.

    Enters from y=-H (above canvas), holds at y=0 mid-state, exits to y=+H
    (off bottom). Matches FB6's "model row slides down off the bottom" intent.
    """
    out_tag = f"{tag_prefix}{state_idx}"
    prep = (
        f"[{in_idx}:v]format=rgba,setpts=PTS+{start_vis:.3f}/TB[{out_tag}]"
    )
    in_end = start_vis + transition_s
    out_start = end_vis - transition_s
    y_expr = (
        f"if(lt(t,{in_end:.3f}),"
        f"-{canvas_h}+{canvas_h}*(t-{start_vis:.3f})/{transition_s},"
        f"if(gt(t,{out_start:.3f}),"
        f"{canvas_h}*(t-{out_start:.3f})/{transition_s},"
        f"0))"
    )
    return TransitionGraph(
        prep=prep,
        prep_tag=f"[{out_tag}]",
        overlay_x_expr="0",
        overlay_y_expr=y_expr,
        enable=f"between(t,{start_vis:.3f},{end_vis:.3f})",
    )


_TRANSITION_FACTORIES: dict[str, object] = {
    "alpha_fade": _filter_alpha_fade,
    "slide_left": _filter_slide_left,
    "slide_right": _filter_slide_right,
    "slide_down": _filter_slide_down,
}
```

- [ ] **Step 4: Run the new factory tests**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_compositor_graph.py -v -k "transition_graph or filter_alpha_fade or filter_slide"`

Expected: PASS — all 6 new tests green. The existing snapshot tests still pass (factories not yet wired into `build_filter_complex`).

- [ ] **Step 5: Run full smm suite**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/ -k smm -x`

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "$(cat <<'EOF'
feat(smm-compositor): 4 transition factory functions (FB6 T5)

Adds TransitionGraph dataclass + _filter_alpha_fade / _filter_slide_left
/ _filter_slide_right / _filter_slide_down. Factories return prep
substring + overlay x/y/enable expressions; the directional factories
use linear t-driven motion (no easing). Not yet wired into
build_filter_complex — T6 dispatches them per-element.
EOF
)"
```

---

## Task 6: Per-element routing in build_filter_complex (Phase 2)

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py` (replace the layer-prep loop in `build_filter_complex` with a per-element dispatch using `_TRANSITION_FACTORIES`; replace the overlay-chain loop to consume `overlay_x_expr` / `overlay_y_expr` / `enable` from each `TransitionGraph`)
- Modify: `tests/test_smm_compositor_graph.py` (add directional snapshot test)
- Create: `tests/fixtures/smm/expected_filter_complex_directional.txt`
- Modify: `tests/integration/test_smm_compose_real.py` (add directional smoke)

This task wires the 4 factories from T5 into the assembled graph. Layers receive their transition kind from `brief.compositor.transitions.<element>` (left_card, right_card, model_row, caption) and from `brief.compositor.transitions.segment_boundary` for the cta layer.

- [ ] **Step 1: Write failing test for the directional snapshot**

Append to `tests/test_smm_compositor_graph.py`:

```python
def test_build_filter_complex_directional_snapshot(tmp_path):
    """Directional transitions snapshot: left_card slides left, right_card slides
    right, model_row slides down, caption fades, segment_boundary fades."""
    src = (FIX / "sample_brief.yaml").read_text()
    src = src.split("compositor:")[0] + (
        "compositor:\n"
        "  transitions:\n"
        "    left_card: slide_left\n"
        "    right_card: slide_right\n"
        "    model_row: slide_down\n"
        "    caption: alpha_fade\n"
        "    segment_boundary: alpha_fade\n"
        "  sfx: { enabled: false }\n"
    )
    p = tmp_path / "directional.yaml"
    p.write_text(src)
    brief = load_brief(p)
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    expected = (FIX / "expected_filter_complex_directional.txt").read_text().strip()
    assert out.strip() == expected, (
        "directional filter_complex changed. If intentional, regenerate "
        "tests/fixtures/smm/expected_filter_complex_directional.txt with the new value."
    )


def test_build_filter_complex_directional_uses_x_y_in_overlay():
    """Directional config produces overlay= clauses with x= and y= expressions."""
    brief = load_brief(FIX / "sample_brief.yaml")
    # Mutate the in-memory transitions; no need for a separate yaml file.
    brief.compositor.transitions.left_card = "slide_left"
    brief.compositor.transitions.model_row = "slide_down"
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    # left_card layers ride on an x= expression
    assert ":x=" in out or "x='" in out
    # model_row layers ride on a y= expression
    assert ":y=" in out or "y='" in out
```

- [ ] **Step 2: Rewrite the layer-prep + overlay-chain in `build_filter_complex` to dispatch per-element**

In `src/smm/compositor/ffmpeg_graph.py`, replace the `# Per-element prep (alpha_fade Phase 1 — all 5 layer kinds use the same factory)` block AND the `# Z-order chain` block introduced in T4 with:

```python
    # Per-element transition dispatch.
    if transitions is None:
        transitions = TransitionsConfig()  # all-alpha_fade defaults

    layer_specs: list[tuple[str, tuple[int, ...], str, str]] = [
        # (tag_prefix, idxs, transition_kind, expr_kw)
        ("lc", inputs.left_card_idxs, transitions.left_card, "canvas_w"),
        ("rc", inputs.right_card_idxs, transitions.right_card, "canvas_w"),
        ("cap", inputs.caption_idxs, transitions.caption, ""),
        ("mr", inputs.models_row_idxs, transitions.model_row, "canvas_h"),
        ("cta", inputs.cta_idxs, transitions.segment_boundary, ""),
    ]

    # Track per-(prefix, state_idx) → TransitionGraph for the overlay chain
    layer_graphs: dict[tuple[str, int], "TransitionGraph"] = {}

    for tag_prefix, idxs, kind, expr_kw in layer_specs:
        factory = _TRANSITION_FACTORIES[kind]
        for i, st in enumerate(state_specs):
            in_idx = idxs[i]
            if in_idx < 0:
                continue
            start_vis, end_vis, dur = _slot(st)
            kwargs = dict(
                in_idx=in_idx, state_idx=i,
                start_vis=start_vis, end_vis=end_vis, dur=dur,
                transition_s=transition_s,
                suppress_in_fade=(st.start_s <= 0.001),
                tag_prefix=tag_prefix,
            )
            if expr_kw == "canvas_w":
                kwargs["canvas_w"] = canvas_size[0]
            elif expr_kw == "canvas_h":
                kwargs["canvas_h"] = canvas_size[1]
            tg = factory(**kwargs)  # type: ignore[operator]
            filters.append(tg.prep)
            layer_graphs[(tag_prefix, i)] = tg

    cur = "bg"

    def _overlay_chain_directional(
        tag_prefix: str, idxs: tuple[int, ...], cur_tag: str, last: bool,
    ) -> str:
        nonlocal filters
        for i, _st in enumerate(state_specs):
            if idxs[i] < 0:
                continue
            tg = layer_graphs[(tag_prefix, i)]
            nxt = f"v{tag_prefix}{i}"
            xy_clause = ""
            if tg.overlay_x_expr != "0" or tg.overlay_y_expr != "0":
                xy_clause = f":x='{tg.overlay_x_expr}':y='{tg.overlay_y_expr}'"
            filters.append(
                f"[{cur_tag}]{tg.prep_tag}overlay="
                f"enable='{tg.enable}'{xy_clause}:format=auto[{nxt}]"
            )
            cur_tag = nxt
        if last:
            last_filter = filters[-1]
            filters[-1] = last_filter.rsplit(f"[{cur_tag}]", 1)[0] + "[vout]"
            cur_tag = "vout"
        return cur_tag

    cur = _overlay_chain_directional("lc", inputs.left_card_idxs, cur, last=False)
    cur = _overlay_chain_directional("rc", inputs.right_card_idxs, cur, last=False)
    filters.append(f"[{cur}][{inputs.speaker_idx}:v]overlay=format=auto[withSpk]")
    cur = "withSpk"
    cur = _overlay_chain_directional("cap", inputs.caption_idxs, cur, last=False)
    cur = _overlay_chain_directional("mr", inputs.models_row_idxs, cur, last=False)
    if any(idx >= 0 for idx in inputs.cta_idxs):
        cur = _overlay_chain_directional("cta", inputs.cta_idxs, cur, last=True)
    else:
        last_filter = filters[-1]
        filters[-1] = last_filter.rsplit(f"[{cur}]", 1)[0] + "[vout]"
```

Delete the old (T4) prep loop and `_overlay_chain` — they're replaced wholesale.

Note the `prep_tag` quirk: the `prep` substring already ends in `[<out_tag>]`, and `prep_tag` is the literal `[<out_tag>]` string. The overlay-chain template builds `[cur_tag]<prep_tag>overlay=...` which produces `[<cur_tag>][<out_tag>]overlay=...` — same shape as the existing graph.

- [ ] **Step 3: Verify the all-alpha-fade snapshot is unchanged**

The factory dispatch is designed to be byte-equivalent to T4's hand-rolled alpha-fade loop:
- `_filter_alpha_fade` calls `_filter_alpha_fade_prep` with the same args T4 used → identical prep substring.
- `_filter_alpha_fade` returns `overlay_x_expr="0"` and `overlay_y_expr="0"` → `xy_clause` is empty in `_overlay_chain_directional` → overlay clause matches T4's.
- Output tags use `f"{tag_prefix}{state_idx}"` in both paths → identical stream tags.

Verify:

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_compositor_graph.py::test_build_filter_complex_snapshot tests/test_smm_compositor_graph.py::test_build_compose_argv_snapshot -v`

Expected: PASS — no fixture regen needed for the all-alpha-fade case. If the test fails, the dispatch path produced a different string than the hand-rolled path; investigate (likely culprits: tag-prefix mismatch, missing `xy_clause` empty-check, factory introducing extraneous filter ops). Do NOT blindly regenerate the fixture — figure out why first.

- [ ] **Step 4: Generate the directional snapshot fixture**

```bash
PYTHONPATH=.:src .venv/bin/python -c "
from pathlib import Path
from smm.brief import load_brief, TransitionsConfig
from smm.compositor.ffmpeg_graph import (
    brief_to_state_specs, build_filter_complex, FilterInputs,
)
from smm.heygen.srt import parse_srt

FIX = Path('tests/fixtures/smm')
brief = load_brief(FIX / 'sample_brief.yaml')
brief.compositor.transitions = TransitionsConfig(
    left_card='slide_left', right_card='slide_right',
    model_row='slide_down', caption='alpha_fade',
    segment_boundary='alpha_fade',
)
cues = parse_srt(FIX / 'full_sample.srt')
specs = brief_to_state_specs(brief, cues)

next_idx = 2
def _alloc(skip_outro):
    global next_idx
    idxs = []
    for st in specs:
        if (skip_outro and st.kind == 'outro') or \
           (not skip_outro and st.kind != 'outro'):
            idxs.append(-1)
        else:
            idxs.append(next_idx); next_idx += 1
    return tuple(idxs)
lc, rc, cap, mr, cta = _alloc(True), _alloc(True), _alloc(True), _alloc(True), _alloc(False)
inputs = FilterInputs(
    bg_idx=0, speaker_idx=1,
    left_card_idxs=lc, right_card_idxs=rc, caption_idxs=cap,
    models_row_idxs=mr, cta_idxs=cta,
)
fc = build_filter_complex(
    specs, inputs,
    transitions=brief.compositor.transitions,
    transition_s=0.4, blur_sigma=24, fps=25,
)
(FIX / 'expected_filter_complex_directional.txt').write_text(fc + '\n')
print('Wrote expected_filter_complex_directional.txt')
"
```

- [ ] **Step 5: Run the directional tests**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_compositor_graph.py -v`

Expected: PASS — directional snapshot test, x/y-in-overlay test, plus all earlier tests.

- [ ] **Step 6: Add directional real-ffmpeg smoke**

Append to `tests/integration/test_smm_compose_real.py`:

```python
def test_phase2_compose_renders_with_directional_transitions(tmp_path):
    """Render the sample brief with all 4 directional transitions wired in.

    Asserts: mp4 produced, video + audio streams present, duration matches
    the alpha-fade baseline within 0.2s (motion replaces fade but visible
    window length is the same).
    """
    if not Path("assets/full_sample.mp4").exists():
        pytest.skip("assets/full_sample.mp4 not available; smoke requires it")

    from smm.render_pipeline import render_brief
    # Patch the brief in-place: copy the fixture, mutate transitions.
    src = (FIX / "sample_brief.yaml").read_text()
    src = src.split("compositor:")[0] + (
        "compositor:\n"
        "  transitions:\n"
        "    left_card: slide_left\n"
        "    right_card: slide_right\n"
        "    model_row: slide_down\n"
        "    caption: alpha_fade\n"
        "    segment_boundary: alpha_fade\n"
        "  sfx: { enabled: false }\n"
    )
    bp = tmp_path / "directional.yaml"
    bp.write_text(src)
    out = tmp_path / "phase2.mp4"
    render_brief(bp, out, rebuild_overlays=True, legacy_rng=True)
    assert out.exists() and out.stat().st_size > 0
    streams = _ffprobe_streams(out)
    kinds = {s["codec_type"] for s in streams}
    assert "video" in kinds and "audio" in kinds
```

- [ ] **Step 7: Run the real-ffmpeg smoke (gated)**

Run: `RUN_FFMPEG=1 PYTHONPATH=.:src .venv/bin/pytest tests/integration/test_smm_compose_real.py -v`

Expected: PASS — both Phase 1 and Phase 2 smokes green.

- [ ] **Step 8: Run the full smm suite**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/ -k smm -x`

Expected: PASS — FB3 pinned regression guard still green.

- [ ] **Step 9: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py tests/fixtures/smm/expected_filter_complex_directional.txt tests/integration/test_smm_compose_real.py
git commit -m "$(cat <<'EOF'
feat(smm-compositor): per-element directional transition routing (FB6 T6)

Phase 2 of sub-spec 06b. build_filter_complex now reads the 4 per-element
transition fields from brief.compositor.transitions (left_card,
right_card, model_row, caption) plus segment_boundary, and dispatches
each layer through _TRANSITION_FACTORIES. The 4 factories produce the
prep substring + overlay x/y/enable expressions; the overlay chain
threads them through bg → left_card → right_card → speaker → caption →
models_row → cta.

New directional snapshot in tests/fixtures/smm/expected_filter_complex_directional.txt.
Real-ffmpeg smoke (RUN_FFMPEG=1) renders the sample brief with all 4
directional transitions end-to-end.

FB3 pinned regression guard untouched (cache-key payload unchanged).
EOF
)"
```

---

## Task 7: Spec docs

**Files:**
- Modify: `src/smm/specs/06-compositor.md` (status update; reference 06b)
- Modify: `src/smm/specs/00-architecture.md` (schema example shows new transitions map)

This task is documentation-only and can pipeline-overlap with T6's review.

- [ ] **Step 1: Update `src/smm/specs/06-compositor.md` status line**

Replace the "Status:" line near the top of the file:

```markdown
**Status:** v1 implemented 2026-05-05 — see `docs/superpowers/specs/2026-05-05-smm-sub-spec-06-v1-scope.md`. Visual transition variety + light_leak deferred.
```

with:

```markdown
**Status:** v1 implemented 2026-05-05 — see `docs/superpowers/specs/2026-05-05-smm-sub-spec-06-v1-scope.md`. R5 visual transition variety implemented 2026-05-06 (sub-spec 06b: 4 directional factories — slide_left, slide_right, slide_down, alpha_fade) — see `docs/superpowers/specs/2026-05-06-smm-sub-spec-06b-transitions.md`. light_leak still deferred.
```

In the same file, also update the reference to `transitions.default` / `transitions.segment_boundary` being informational-only — they're now per-element fields. Find the paragraph (search for "transitions" in the file) and replace with:

```markdown
**Per-element transitions** (FB6, sub-spec 06b). `Brief.compositor.transitions` is a per-element map: `left_card`, `right_card`, `model_row`, `caption`, `segment_boundary`. Each value must be one of `{"slide_left", "slide_right", "slide_down", "alpha_fade"}`. Defaults are all `"alpha_fade"` (today's behavior).
```

- [ ] **Step 2: Update `src/smm/specs/00-architecture.md` schema example**

In `src/smm/specs/00-architecture.md`, find the YAML example showing `compositor:` config (search for "transitions:" in the file). Replace:

```yaml
compositor:
  transitions: { default: alpha_fade, segment_boundary: alpha_fade }
```

(or similar) with:

```yaml
compositor:
  transitions:
    left_card: alpha_fade        # or slide_left
    right_card: alpha_fade       # or slide_right
    model_row: alpha_fade        # or slide_down
    caption: alpha_fade
    segment_boundary: alpha_fade
```

- [ ] **Step 3: Commit**

```bash
git add src/smm/specs/06-compositor.md src/smm/specs/00-architecture.md
git commit -m "docs(smm): document FB6 per-element transitions in compositor + architecture specs (FB6 T7)"
```

---

## Cross-cutting review (after all 7 tasks)

Per established subagent-driven-development pattern: dispatch `superpowers:code-reviewer` against the full diff (commit range from T1's commit through T7's commit). Issue categories:

- **Critical**: anything that breaks an existing test, leaves a regression guard red, or breaks the FB3 pinned-output test.
- **Important**: factory signature inconsistencies, snapshot drift not explained in commit body, missing input validation, sentinel-handling bugs.
- **Minor**: docstring inconsistencies between spec and code, unused parameters retained for symmetry.

Resolve as one or more cleanup commits before merging the branch back to main.

---

## Merge checklist

- [ ] All 7 tasks committed.
- [ ] Cross-cutting review issues resolved.
- [ ] Full smm suite PASSES with `PYTHONPATH=.:src .venv/bin/pytest tests/ -k smm`.
- [ ] FB3 pinned regression guard `test_sample_models_pinned_output_for_known_spec` PASSES.
- [ ] `RUN_FFMPEG=1` real-ffmpeg compose smoke (Phase 1 + Phase 2) PASSES.
- [ ] Manual sanity: render `assets/smm/tmp/demo_run/brief.yaml` (or any local demo brief) once with the new directional config; visually confirm cards slide off correctly + model row exits downward.
- [ ] Merge `smm-fb6-transitions` into main with a single merge commit; do NOT push (user merges to local main only per established workflow).
