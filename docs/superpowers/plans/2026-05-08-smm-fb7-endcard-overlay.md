# SMM FB7 — End-Card Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the text-only outro CTA with a ШАБЛОН-style end card: speaking avatar in the background, an operator-supplied mobile-mockup PNG on the left half, and one full-body recolored hero cutout (drawn from the same recolored pool used by the last segment) on the right half. The avatar's HeyGen audio carries the CTA copy; we render no text overlays during the outro.

**Architecture:** New `Brief.compositor.endcard` block holds the mockup path + two layout boxes. Two new RGBA layer renderers (`render_endcard_mockup_state`, `render_endcard_hero_state`) replace `render_cta_state`. `FilterInputs` gains two new index channels (`endcard_mockup_idxs`, `endcard_hero_idxs`) and loses `cta_idxs`. The compositor's z-order chain extends to overlay these two new layers above the speaker for outro states. The hero cutout is selected from `recolor_for_segment(last_segment.base, last_segment.contrast, model_pool_size)` using a deterministic seed from the outro state's cache key.

**Tech Stack:** Python 3.11, Pillow (PIL), pytest, ffmpeg-via-subprocess.

**Spec:** [docs/superpowers/specs/2026-05-08-smm-demo-bundle-2-design.md](../specs/2026-05-08-smm-demo-bundle-2-design.md), Feature 1.

**Prerequisite:** FB9 and FB8 plans should be merged first. FB7 touches `_spec_cache_key` (which FB9 also touches) and `Brief.compositor` (which is independent of FB8); merging FB9 first means this plan rebases cleanly.

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `assets/smm/endcard_mockup.png` | Operator-supplied mobile mockup PNG | Create (operator supplies) |
| `src/smm/brief.py` | Schema: `EndcardConfig` + `CompositorConfig.endcard` | Modify |
| `src/smm/overlays/compose_state.py` | Layer renderers | Modify (add 2, remove `render_cta`/`render_cta_state`) |
| `src/smm/render_pipeline.py` | Per-state PNG generation, hero pool selection, cache key | Modify |
| `src/smm/compositor/ffmpeg_graph.py` | `FilterInputs`, `compose()` signature, `build_filter_complex` z-order | Modify |
| `briefs/full_color_combos.yaml` | Example brief | Modify (add `endcard` block) |
| `tests/test_smm_brief.py` | EndcardConfig validation tests | Add ~5 tests |
| `tests/test_smm_compose_state.py` | Layer renderer tests | Add 4, delete CTA tests |
| `tests/test_smm_render_pipeline.py` | Pipeline-level outro behavior tests | Update + add hero tests |
| `tests/test_smm_compositor_graph.py` | filter_complex assertions | Update for new index channels |

---

## Pre-flight: Operator-supplied mockup PNG

**Before any code task:** The operator must place a mobile-mockup PNG at `assets/smm/endcard_mockup.png` (or another path referenced from briefs). It should be:
- A vertical (taller-than-wide) screenshot of a phone screen with the CTA-relevant UI (e.g. quiz form, profile page).
- RGBA or RGB; alpha channel optional but supported.
- Recommended dimensions: ~520 × 1100 px to match the default `mockup_box=(60, 380, 580, 1480)`.

If the asset is missing, validation fails fast and the test suite catches it. Tests use fixture PNGs in `tmp_path`, so the suite runs without the operator-supplied asset.

---

## Task 1: Add EndcardConfig dataclass and CompositorConfig.endcard

**Files:**
- Modify: `src/smm/brief.py:107-122` (`CompositorConfig`)

- [ ] **Step 1.1: Write the failing test**

Append to `tests/test_smm_brief.py`:

```python
def test_endcard_config_defaults_when_omitted():
    """When 'compositor.endcard' is omitted from yaml, EndcardConfig has None mockup_path
    and the default boxes."""
    import yaml
    from smm.brief import load_brief
    brief_yaml = """
source:
  heygen: {avatar_id: "a", voice_id: "v", engine: "v3"}
  artifacts: {video_path: "/tmp/v.mp4", srt_path: "/tmp/v.srt"}
segments: []
compositor: {}
"""
    p = "/tmp/_test_endcard_defaults_brief.yaml"
    with open(p, "w") as f:
        f.write(brief_yaml)
    brief = load_brief(p)
    assert brief.compositor.endcard is not None  # field has a default factory
    assert brief.compositor.endcard.mockup_path is None
    assert brief.compositor.endcard.mockup_box == (60, 380, 580, 1480)
    assert brief.compositor.endcard.hero_box == (560, 480, 1020, 1920)


def test_endcard_config_loads_explicit_values():
    """Explicit endcard block in yaml overrides defaults."""
    import yaml
    from smm.brief import load_brief
    brief_yaml = """
source:
  heygen: {avatar_id: "a", voice_id: "v", engine: "v3"}
  artifacts: {video_path: "/tmp/v.mp4", srt_path: "/tmp/v.srt"}
segments: []
compositor:
  endcard:
    mockup_path: "/tmp/mockup.png"
    mockup_box: [40, 200, 600, 1500]
    hero_box: [600, 500, 1000, 1900]
"""
    p = "/tmp/_test_endcard_explicit_brief.yaml"
    with open(p, "w") as f:
        f.write(brief_yaml)
    brief = load_brief(p)
    assert brief.compositor.endcard.mockup_path == "/tmp/mockup.png"
    assert brief.compositor.endcard.mockup_box == (40, 200, 600, 1500)
    assert brief.compositor.endcard.hero_box == (600, 500, 1000, 1900)
```

- [ ] **Step 1.2: Run, verify FAIL**

```bash
poetry run pytest tests/test_smm_brief.py::test_endcard_config_defaults_when_omitted tests/test_smm_brief.py::test_endcard_config_loads_explicit_values -v
```

Expected: FAIL — `EndcardConfig` doesn't exist yet.

- [ ] **Step 1.3: Add `EndcardConfig` dataclass**

In `src/smm/brief.py`, after the `SfxConfig` dataclass (around line 105), add:

```python
@dataclass
class EndcardConfig:
    """Outro end-card layer configuration (FB7).

    `mockup_path` is None when no end-card mockup should be composited (legacy
    outros that pre-date FB7). When non-None, must resolve to a readable PNG
    at validate_brief time. `mockup_box` and `hero_box` are 4-tuples of ints
    (x0, y0, x1, y1) on the 1080×1920 working canvas.
    """
    mockup_path: Optional[str] = None
    mockup_box: tuple[int, int, int, int] = (60, 380, 580, 1480)
    hero_box: tuple[int, int, int, int] = (560, 480, 1020, 1920)
```

In `CompositorConfig` (around line 108), add the field:

```python
@dataclass
class CompositorConfig:
    model_row: ModelRowConfig = field(default_factory=ModelRowConfig)
    transitions: TransitionsConfig = field(default_factory=TransitionsConfig)
    sfx: SfxConfig = field(default_factory=SfxConfig)
    transition_s: float = 0.4
    model_pool_size: int = 9
    endcard: EndcardConfig = field(default_factory=EndcardConfig)
```

In `load_brief` (around line 158), add to the `compositor=CompositorConfig(...)` constructor:

```python
        compositor=CompositorConfig(
            model_row=ModelRowConfig(**comp_d.get("model_row", {})),
            transitions=TransitionsConfig(**comp_d.get("transitions", {})),
            sfx=SfxConfig(**comp_d.get("sfx", {})),
            transition_s=comp_d.get("transition_s", 0.4),
            model_pool_size=comp_d.get("model_pool_size", 9),
            endcard=EndcardConfig(**{
                **comp_d.get("endcard", {}),
                # Coerce yaml lists → tuples for hashability + immutability.
                **({"mockup_box": tuple(comp_d["endcard"]["mockup_box"])}
                   if "endcard" in comp_d and "mockup_box" in comp_d["endcard"] else {}),
                **({"hero_box": tuple(comp_d["endcard"]["hero_box"])}
                   if "endcard" in comp_d and "hero_box" in comp_d["endcard"] else {}),
            }),
        ),
```

- [ ] **Step 1.4: Run, verify PASS**

```bash
poetry run pytest tests/test_smm_brief.py::test_endcard_config_defaults_when_omitted tests/test_smm_brief.py::test_endcard_config_loads_explicit_values -v
```

Expected: PASS.

- [ ] **Step 1.5: Commit**

```bash
git add src/smm/brief.py tests/test_smm_brief.py
git commit -m "feat(smm): FB7 add EndcardConfig schema + CompositorConfig.endcard"
```

---

## Task 2: Validate endcard.mockup_path when outro is present

**Files:**
- Modify: `src/smm/brief.py` (`validate_brief`, around lines 304-340)

- [ ] **Step 2.1: Write failing tests**

Append to `tests/test_smm_brief.py`:

```python
def test_validate_brief_outro_requires_endcard_mockup_path(tmp_path):
    """When outro is present, endcard.mockup_path must resolve to a real file."""
    from smm.brief import (
        Brief, BriefValidationError, CompositorConfig, EndcardConfig,
        Outro, Segment, Source, SourceArtifacts, HeygenConfig, validate_brief,
    )
    from smm.pantone import load_palette
    palette = load_palette()
    source = Source(
        heygen=HeygenConfig(avatar_id="a", voice_id="v"),
        artifacts=SourceArtifacts(video_path="/tmp/v.mp4", srt_path="/tmp/v.srt"),
    )
    seg = Segment(cue_range=[1, 1], base="black", halves=[])
    outro = Outro(cue_range=[2, 2], text="FIND", cta_subtitle="QUIZ")
    # endcard.mockup_path is None → should fail
    brief = Brief(
        source=source, segments=[seg], outro=outro,
        compositor=CompositorConfig(endcard=EndcardConfig(mockup_path=None)),
    )
    with pytest.raises(BriefValidationError, match="endcard.mockup_path"):
        validate_brief(brief, palette=palette, srt_cues=[
            (1, 0.0, 1.0, "first"), (2, 1.0, 2.0, "outro"),
        ])


def test_validate_brief_outro_endcard_mockup_path_must_exist(tmp_path):
    """endcard.mockup_path that doesn't resolve to a file fails validation."""
    from smm.brief import (
        Brief, BriefValidationError, CompositorConfig, EndcardConfig,
        Outro, Segment, Source, SourceArtifacts, HeygenConfig, validate_brief,
    )
    from smm.pantone import load_palette
    palette = load_palette()
    source = Source(
        heygen=HeygenConfig(avatar_id="a", voice_id="v"),
        artifacts=SourceArtifacts(video_path="/tmp/v.mp4", srt_path="/tmp/v.srt"),
    )
    seg = Segment(cue_range=[1, 1], base="black", halves=[])
    outro = Outro(cue_range=[2, 2], text="FIND", cta_subtitle="QUIZ")
    brief = Brief(
        source=source, segments=[seg], outro=outro,
        compositor=CompositorConfig(endcard=EndcardConfig(
            mockup_path="/nonexistent/mockup.png",
        )),
    )
    with pytest.raises(BriefValidationError, match="endcard.mockup_path"):
        validate_brief(brief, palette=palette, srt_cues=[
            (1, 0.0, 1.0, "first"), (2, 1.0, 2.0, "outro"),
        ])


def test_validate_brief_outro_endcard_valid_passes(tmp_path):
    """Outro + valid endcard.mockup_path passes validation."""
    from smm.brief import (
        Brief, CompositorConfig, EndcardConfig,
        Outro, Segment, Source, SourceArtifacts, HeygenConfig, validate_brief,
    )
    from smm.pantone import load_palette
    palette = load_palette()
    mockup = tmp_path / "mockup.png"
    Image.new("RGBA", (520, 1100), (255, 255, 255, 255)).save(mockup)
    source = Source(
        heygen=HeygenConfig(avatar_id="a", voice_id="v"),
        artifacts=SourceArtifacts(video_path="/tmp/v.mp4", srt_path="/tmp/v.srt"),
    )
    # need at least one Half on the segment for full validation; minimal:
    from smm.brief import Half
    seg = Segment(cue_range=[1, 1], base="black", halves=[Half(contrast="purple", adj="bold")])
    outro = Outro(cue_range=[2, 2], text="FIND", cta_subtitle="QUIZ")
    brief = Brief(
        source=source, segments=[seg], outro=outro,
        compositor=CompositorConfig(endcard=EndcardConfig(mockup_path=str(mockup))),
    )
    validate_brief(brief, palette=palette, srt_cues=[
        (1, 0.0, 1.0, "first"), (2, 1.0, 2.0, "outro"),
    ])
    # No exception raised → pass
```

- [ ] **Step 2.2: Run, verify FAIL**

```bash
poetry run pytest tests/test_smm_brief.py -k "endcard" -v
```

Expected: New tests FAIL (no validation logic yet).

- [ ] **Step 2.3: Add validation logic**

In `src/smm/brief.py`, locate `validate_brief` (around line 240). At the end of the outro-validation block (after the existing length/cue-range checks for outro, around line 340), add:

```python
        # FB7: outro requires a real endcard.mockup_path.
        endcard = brief.compositor.endcard
        if endcard.mockup_path is None:
            raise BriefValidationError(
                "outro present but compositor.endcard.mockup_path is null; "
                "supply a path to a real mockup PNG"
            )
        if not Path(endcard.mockup_path).is_file():
            raise BriefValidationError(
                f"compositor.endcard.mockup_path does not resolve to a file: "
                f"{endcard.mockup_path}"
            )
        # Box sanity: 4-tuples of ints, 0 ≤ x0 < x1 ≤ 1080, 0 ≤ y0 < y1 ≤ 1920.
        for label, box in (("mockup_box", endcard.mockup_box),
                           ("hero_box", endcard.hero_box)):
            if not (isinstance(box, tuple) and len(box) == 4 and
                    all(isinstance(v, int) for v in box)):
                raise BriefValidationError(
                    f"endcard.{label} must be a 4-tuple of ints; got {box!r}"
                )
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= 1080 and 0 <= y0 < y1 <= 1920):
                raise BriefValidationError(
                    f"endcard.{label} out of canvas bounds: {box!r}"
                )
```

You'll need to ensure `Path` is imported at the top of `brief.py` if not already.

- [ ] **Step 2.4: Run, verify PASS**

```bash
poetry run pytest tests/test_smm_brief.py -k "endcard" -v
```

Expected: PASS.

- [ ] **Step 2.5: Commit**

```bash
git add src/smm/brief.py tests/test_smm_brief.py
git commit -m "feat(smm): FB7 validate endcard.mockup_path when outro is present"
```

---

## Task 3: Add render_endcard_mockup_state layer renderer

**Files:**
- Modify: `src/smm/overlays/compose_state.py`

- [ ] **Step 3.1: Write failing tests**

Append to `tests/test_smm_compose_state.py`:

```python
def test_render_endcard_mockup_state_outro_pastes_mockup(tmp_path):
    """Outro state: mockup PNG is pasted inside mockup_box, fit-inside (preserve aspect)."""
    from smm.overlays.compose_state import StateSpec, render_endcard_mockup_state

    mockup = tmp_path / "mockup.png"
    # 200x400 mockup, fully opaque red — easy to detect.
    Image.new("RGBA", (200, 400), (255, 0, 0, 255)).save(mockup)

    spec = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                    base=None, contrast=None, adj=None)
    img = render_endcard_mockup_state(
        spec, mockup_path=mockup, mockup_box=(60, 380, 580, 1480),
        canvas_size=(1080, 1920),
    )
    assert img.size == (1080, 1920)
    arr = np.array(img)
    alpha = arr[:, :, 3]
    # Inside the box, there must be visible mockup pixels.
    inside = alpha[380:1480, 60:580]
    assert inside.max() > 0
    # Outside the box (e.g. top-right corner), all transparent.
    outside = alpha[0:300, 700:1080]
    assert outside.max() == 0


def test_render_endcard_mockup_state_non_outro_is_transparent(tmp_path):
    """Non-outro state: returns a fully transparent canvas regardless of mockup_path."""
    from smm.overlays.compose_state import StateSpec, render_endcard_mockup_state

    mockup = tmp_path / "mockup.png"
    Image.new("RGBA", (200, 400), (255, 0, 0, 255)).save(mockup)

    spec = StateSpec(kind="halfA", start_s=0.0, end_s=1.0,
                    base="black", contrast="purple", adj="bold")
    img = render_endcard_mockup_state(
        spec, mockup_path=mockup, mockup_box=(60, 380, 580, 1480),
        canvas_size=(1080, 1920),
    )
    assert img.size == (1080, 1920)
    assert img.split()[-1].getextrema() == (0, 0)
```

- [ ] **Step 3.2: Run, verify FAIL**

```bash
poetry run pytest tests/test_smm_compose_state.py -k "endcard_mockup" -v
```

Expected: FAIL — `render_endcard_mockup_state` doesn't exist.

- [ ] **Step 3.3: Add `render_endcard_mockup_state`**

In `src/smm/overlays/compose_state.py`, after `render_models_row_state` (around line 208), add:

```python
def render_endcard_mockup_state(
    spec: StateSpec, *,
    mockup_path: Path,
    mockup_box: tuple[int, int, int, int],
    canvas_size: tuple[int, int],
) -> Image.Image:
    """Mockup PNG layer for the outro state. Non-outro → fully transparent.

    The mockup is loaded as RGBA, scaled to fit-inside the box (preserve aspect),
    and centered within the box on a transparent canvas-sized layer.
    """
    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if spec.kind != "outro":
        return canvas
    x0, y0, x1, y1 = mockup_box
    box_w, box_h = x1 - x0, y1 - y0
    m = Image.open(mockup_path).convert("RGBA")
    m.thumbnail((box_w, box_h), Image.LANCZOS)
    paste_x = x0 + (box_w - m.size[0]) // 2
    paste_y = y0 + (box_h - m.size[1]) // 2
    _alpha_paste(canvas, m, (paste_x, paste_y))
    return canvas
```

- [ ] **Step 3.4: Run, verify PASS**

```bash
poetry run pytest tests/test_smm_compose_state.py -k "endcard_mockup" -v
```

Expected: PASS.

- [ ] **Step 3.5: Commit**

```bash
git add src/smm/overlays/compose_state.py tests/test_smm_compose_state.py
git commit -m "feat(smm): FB7 add render_endcard_mockup_state"
```

---

## Task 4: Add render_endcard_hero_state layer renderer

**Files:**
- Modify: `src/smm/overlays/compose_state.py`

- [ ] **Step 4.1: Write failing tests**

Append to `tests/test_smm_compose_state.py`:

```python
def test_render_endcard_hero_state_outro_pastes_hero(tmp_path):
    """Outro state: hero cutout scaled to fit hero_box height, bottom-anchored."""
    from smm.overlays.compose_state import StateSpec, render_endcard_hero_state

    hero = tmp_path / "hero.png"
    # 200x600 cutout, fully opaque (alpha-bbox = full canvas).
    Image.new("RGBA", (200, 600), (0, 255, 0, 255)).save(hero)

    spec = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                    base=None, contrast=None, adj=None)
    box = (560, 480, 1020, 1920)  # 460×1440
    img = render_endcard_hero_state(
        spec, hero_cutout=hero, hero_box=box, canvas_size=(1080, 1920),
    )
    arr = np.array(img)
    alpha = arr[:, :, 3]
    # Inside the box: visible hero pixels.
    inside = alpha[480:1920, 560:1020]
    assert inside.max() > 0
    # Bottom-anchored: visible alpha at the very last row of the box.
    last_row = alpha[1919, 560:1020]
    assert last_row.max() > 0
    # Outside the box (e.g. top-left): transparent.
    outside = alpha[0:400, 0:500]
    assert outside.max() == 0


def test_render_endcard_hero_state_non_outro_is_transparent(tmp_path):
    """Non-outro state returns a fully transparent canvas."""
    from smm.overlays.compose_state import StateSpec, render_endcard_hero_state
    hero = tmp_path / "hero.png"
    Image.new("RGBA", (200, 600), (0, 255, 0, 255)).save(hero)
    spec = StateSpec(kind="halfA", start_s=0.0, end_s=1.0,
                    base="black", contrast="purple", adj="bold")
    img = render_endcard_hero_state(
        spec, hero_cutout=hero, hero_box=(560, 480, 1020, 1920),
        canvas_size=(1080, 1920),
    )
    assert img.split()[-1].getextrema() == (0, 0)
```

- [ ] **Step 4.2: Run, verify FAIL**

```bash
poetry run pytest tests/test_smm_compose_state.py -k "endcard_hero" -v
```

- [ ] **Step 4.3: Add `render_endcard_hero_state`**

After `render_endcard_mockup_state` in `compose_state.py`:

```python
def render_endcard_hero_state(
    spec: StateSpec, *,
    hero_cutout: Path,
    hero_box: tuple[int, int, int, int],
    canvas_size: tuple[int, int],
) -> Image.Image:
    """Hero cutout layer for the outro state. Non-outro → fully transparent.

    The cutout is alpha-bbox-cropped, scaled so the visible body fits the
    hero_box height (with a MAX_UPSCALE=2.0 clamp shared with the model row),
    bottom-anchored at hero_box[3], horizontally centered on
    (hero_box[0] + hero_box[2]) // 2.
    """
    MAX_UPSCALE = 2.0
    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if spec.kind != "outro":
        return canvas
    x0, y0, x1, y1 = hero_box
    target_h_max = y1 - y0
    m = Image.open(hero_cutout).convert("RGBA")
    bbox = m.split()[-1].getbbox()
    if bbox is None:
        return canvas  # fully-transparent hero — nothing to draw
    m = m.crop(bbox)
    desired_scale = target_h_max / m.size[1]
    scale = min(desired_scale, MAX_UPSCALE)
    new_w = max(1, round(m.size[0] * scale))
    new_h = max(1, round(m.size[1] * scale))
    m = m.resize((new_w, new_h), Image.LANCZOS)
    center_x = (x0 + x1) // 2
    paste_x = center_x - new_w // 2
    paste_y = y1 - new_h  # bottom-anchored at y1
    _alpha_paste(canvas, m, (paste_x, paste_y))
    return canvas
```

- [ ] **Step 4.4: Run, verify PASS**

```bash
poetry run pytest tests/test_smm_compose_state.py -k "endcard_hero" -v
```

Expected: PASS.

- [ ] **Step 4.5: Commit**

```bash
git add src/smm/overlays/compose_state.py tests/test_smm_compose_state.py
git commit -m "feat(smm): FB7 add render_endcard_hero_state"
```

---

## Task 5: Add _sample_hero_for_outro helper

**Files:**
- Modify: `src/smm/render_pipeline.py`

- [ ] **Step 5.1: Write failing test**

Append to `tests/test_smm_render_pipeline.py`:

```python
def test_sample_hero_for_outro_is_deterministic():
    """Same outro spec + same pool → same hero pick."""
    from smm.brief import ModelRowConfig
    from smm.overlays.compose_state import StateSpec
    from smm.render_pipeline import _sample_hero_for_outro
    from pathlib import Path

    spec = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                     base=None, contrast=None, adj=None)
    pool = [Path(f"/tmp/c{i}.png") for i in range(9)]
    mr = ModelRowConfig()
    hero1 = _sample_hero_for_outro(spec, pool=pool, model_row=mr)
    hero2 = _sample_hero_for_outro(spec, pool=pool, model_row=mr)
    assert hero1 == hero2  # determinism
    assert hero1 in pool


def test_sample_hero_for_outro_distinct_specs_distinct_picks():
    """Different outro spec → likely different hero (seeded by spec digest)."""
    from smm.brief import ModelRowConfig
    from smm.overlays.compose_state import StateSpec
    from smm.render_pipeline import _sample_hero_for_outro
    from pathlib import Path

    pool = [Path(f"/tmp/c{i}.png") for i in range(9)]
    mr = ModelRowConfig()
    s1 = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                   base=None, contrast=None, adj=None)
    s2 = StateSpec(kind="outro", start_s=2.0, end_s=4.0,  # different start
                   base=None, contrast=None, adj=None)
    h1 = _sample_hero_for_outro(s1, pool=pool, model_row=mr)
    h2 = _sample_hero_for_outro(s2, pool=pool, model_row=mr)
    # Note: distinct specs are likely to pick different items, but not guaranteed.
    # Pick a third spec to make a triple — at least one pair must differ if pool > 1.
    s3 = StateSpec(kind="outro", start_s=4.0, end_s=6.0,
                   base=None, contrast=None, adj=None)
    h3 = _sample_hero_for_outro(s3, pool=pool, model_row=mr)
    assert len({h1, h2, h3}) >= 2  # at least two of three differ
```

- [ ] **Step 5.2: Run, verify FAIL**

```bash
poetry run pytest tests/test_smm_render_pipeline.py -k "sample_hero" -v
```

Expected: FAIL — `_sample_hero_for_outro` doesn't exist.

- [ ] **Step 5.3: Add `_sample_hero_for_outro`**

In `src/smm/render_pipeline.py`, after `_sample_models_for_state` (around line 134), add:

```python
def _sample_hero_for_outro(
    spec: StateSpec,
    *,
    pool: list[Path],
    model_row: ModelRowConfig,
) -> Path:
    """Pick one hero cutout from `pool`, deterministic for a given outro spec.

    The seed is derived from the outro state's _spec_cache_key digest, same
    mechanism _sample_models_for_state uses for the segment cast. Same outro
    spec → same hero on every re-render.

    Edge case: if the pool is empty, raises RuntimeError. The render_pipeline
    contract guarantees a non-empty pool from recolor_for_segment(...).
    """
    if not pool:
        raise RuntimeError("_sample_hero_for_outro: pool is empty")
    seed = int(_spec_cache_key(spec, model_row=model_row, legacy_rng=False), 16)
    return random.Random(seed).choice(pool)
```

- [ ] **Step 5.4: Run, verify PASS**

```bash
poetry run pytest tests/test_smm_render_pipeline.py -k "sample_hero" -v
```

Expected: PASS.

- [ ] **Step 5.5: Commit**

```bash
git add src/smm/render_pipeline.py tests/test_smm_render_pipeline.py
git commit -m "feat(smm): FB7 add _sample_hero_for_outro deterministic picker"
```

---

## Task 6: Extend FilterInputs with endcard channels (keep cta for now)

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py`

This task adds the new channels to `FilterInputs` and the `compose()` signature, but does NOT yet remove `cta_idxs` — both coexist for one task to keep the test surface stable while we migrate.

- [ ] **Step 6.1: Add new fields to `FilterInputs`**

In `src/smm/compositor/ffmpeg_graph.py`, find the `@dataclass class FilterInputs:` block (around line 25-50). Add two new tuple fields after `cta_idxs`:

```python
    cta_idxs: tuple[int, ...]
    endcard_mockup_idxs: tuple[int, ...] = ()
    endcard_hero_idxs: tuple[int, ...] = ()
```

(Defaulting to empty tuples means existing test fixtures that don't pass them keep working.)

Update the `total_inputs` property (around line 45) to include the new channels:

```python
    @property
    def total_inputs(self) -> int:
        return len(set([
            *self.left_card_idxs, *self.right_card_idxs,
            *self.caption_idxs, *self.models_row_idxs, *self.cta_idxs,
            *self.endcard_mockup_idxs, *self.endcard_hero_idxs,
        ])) - sum(1 for x in (
            *self.left_card_idxs, *self.right_card_idxs,
            *self.caption_idxs, *self.models_row_idxs, *self.cta_idxs,
            *self.endcard_mockup_idxs, *self.endcard_hero_idxs,
        ) if x == -1)
```

(Verify this matches the existing computation pattern; if it doesn't, follow the existing pattern adding the two new channels.)

- [ ] **Step 6.2: Run existing compositor tests to verify no regressions**

```bash
poetry run pytest tests/test_smm_compositor_graph.py -v
```

Expected: PASS — empty-tuple defaults make new fields invisible to existing fixtures.

- [ ] **Step 6.3: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py
git commit -m "feat(smm): FB7 extend FilterInputs with endcard_mockup_idxs + endcard_hero_idxs"
```

---

## Task 7: Wire build_filter_complex to overlay endcard layers

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py`

- [ ] **Step 7.1: Write failing test**

Append to `tests/test_smm_compositor_graph.py`:

```python
def test_build_filter_complex_outro_chain_includes_endcard_layers():
    """For an outro state, the filter_complex chain references endcard_mockup
    and endcard_hero overlay slots (after speaker, before vout)."""
    from smm.compositor.ffmpeg_graph import FilterInputs, build_filter_complex
    from smm.overlays.compose_state import StateSpec

    state_specs = [StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                             base=None, contrast=None, adj=None)]
    inputs = FilterInputs(
        left_card_idxs=(-1,),
        right_card_idxs=(-1,),
        caption_idxs=(-1,),
        models_row_idxs=(-1,),
        cta_idxs=(-1,),  # cta is now -1 for outro states (we're moving away)
        endcard_mockup_idxs=(0,),
        endcard_hero_idxs=(1,),
    )
    fc = build_filter_complex(state_specs, inputs=inputs, n_speaker_inputs=1)
    # Endcard mockup overlay must appear in the chain
    assert "[endcard_mockup" in fc or "endcard_mockup_0" in fc
    assert "[endcard_hero" in fc or "endcard_hero_0" in fc
```

- [ ] **Step 7.2: Run, verify FAIL**

```bash
poetry run pytest tests/test_smm_compositor_graph.py::test_build_filter_complex_outro_chain_includes_endcard_layers -v
```

- [ ] **Step 7.3: Wire endcard layers into `build_filter_complex`**

In `src/smm/compositor/ffmpeg_graph.py`, locate the z-order chain section (around line 385-426 — look for the comment "Z-order chain: bg → ..."). Extend it. After the `models_row` overlay step, before the `cta` overlay, add:

```python
    # FB7: endcard_mockup + endcard_hero layers for outro states only.
    if any(idx >= 0 for idx in inputs.endcard_mockup_idxs):
        cur = _overlay_chain_directional("endcard_mockup", inputs.endcard_mockup_idxs, cur, last=False)
    if any(idx >= 0 for idx in inputs.endcard_hero_idxs):
        cur = _overlay_chain_directional("endcard_hero", inputs.endcard_hero_idxs, cur, last=False)
```

(The `last=` argument to `_overlay_chain_directional` controls whether the final tag is renamed to `vout`. We keep `last=False` here because the existing `cta` block downstream still has `last=True`. We'll re-tag when we delete the cta block.)

Find the existing CTA block (around line 423-426):

```python
    if any(idx >= 0 for idx in inputs.cta_idxs):
        cur = _overlay_chain_directional("cta", inputs.cta_idxs, cur, last=True)
    else:
        # No outro state — rename the last produced overlay's output to vout.
```

This stays for now — the next task removes it.

- [ ] **Step 7.4: Update sentinel-validation block**

A bit further up (around lines 314-323), find the sentinel-placement validation that asserts non-outro states have `cta_idx == -1` and outro states have lc/rc/etc as `-1`. Add equivalent rules for the new channels:

```python
    # Validate sentinel placement: outro states must have non-outro layers as -1,
    # and non-outro states must have cta/endcard_mockup/endcard_hero as -1.
    for st_idx, st in enumerate(state_specs):
        is_outro = st.kind == "outro"
        for label, channel, must_be_minus_one_when in [
            ("left_card", inputs.left_card_idxs, is_outro),
            ("right_card", inputs.right_card_idxs, is_outro),
            ("caption", inputs.caption_idxs, is_outro),
            ("models_row", inputs.models_row_idxs, is_outro),
            ("cta", inputs.cta_idxs, not is_outro),
            ("endcard_mockup", inputs.endcard_mockup_idxs, not is_outro),
            ("endcard_hero", inputs.endcard_hero_idxs, not is_outro),
        ]:
            if must_be_minus_one_when and channel and channel[st_idx] != -1:
                raise ValueError(
                    f"state {st_idx} ({st.kind}): {label} sentinel mismatch — "
                    f"expected -1, got {channel[st_idx]}"
                )
```

(Match this to the existing pattern in your tree — the loop variable name and exact error message may differ slightly. The point is to add `endcard_mockup` and `endcard_hero` to the list of channels validated.)

- [ ] **Step 7.5: Run, verify PASS**

```bash
poetry run pytest tests/test_smm_compositor_graph.py::test_build_filter_complex_outro_chain_includes_endcard_layers -v
```

Expected: PASS.

- [ ] **Step 7.6: Run full compositor suite**

```bash
poetry run pytest tests/test_smm_compositor_graph.py -v
```

Expected: PASS.

- [ ] **Step 7.7: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "feat(smm): FB7 wire endcard_mockup + endcard_hero into filter_complex chain"
```

---

## Task 8: Update render_pipeline to write endcard PNGs (alongside CTA for now)

**Files:**
- Modify: `src/smm/render_pipeline.py`

This task makes `render_brief` write the new endcard PNGs for outro states. The old `cta_*.png` continues to be written too (deletion happens in Task 10) — both layers coexist, with `cta` becoming a no-op once we wire the compositor to ignore it (Task 9).

- [ ] **Step 8.1: Update `render_brief` outro branch**

In `src/smm/render_pipeline.py`, find the `for i, spec in enumerate(state_specs):` loop (around line 207). The outro branch currently writes only `cta_p`. Add the two new PNG writes alongside.

After the existing per-state path declarations (around line 221-225):

```python
        lc_p = Path(f"{prefix}_left_card.png")
        rc_p = Path(f"{prefix}_right_card.png")
        cap_p = Path(f"{prefix}_caption.png")
        mr_p = Path(f"{prefix}_models_row.png")
        cta_p = Path(f"{prefix}_cta.png")
```

Add:

```python
        endcard_mockup_p = Path(f"{prefix}_endcard_mockup.png")
        endcard_hero_p = Path(f"{prefix}_endcard_hero.png")
```

In the outro branch (around line 269-274), before the existing `if rebuild_overlays or not cta_p.exists(): render_cta_state(...)` write, add:

```python
        else:
            # FB7: write endcard layers (mockup + hero) for outro state.
            endcard = brief.compositor.endcard
            if rebuild_overlays or not endcard_mockup_p.exists():
                from smm.overlays.compose_state import render_endcard_mockup_state
                render_endcard_mockup_state(
                    spec,
                    mockup_path=Path(endcard.mockup_path),
                    mockup_box=endcard.mockup_box,
                    canvas_size=canvas_size,
                ).save(endcard_mockup_p)
            if rebuild_overlays or not endcard_hero_p.exists():
                from smm.overlays.compose_state import render_endcard_hero_state
                # Pick hero from last segment's recolored pool.
                last_seg = brief.segments[-1]
                hero_pool = active_recolor_fn(
                    last_seg.base, last_seg.halves[0].contrast,
                    brief.compositor.model_pool_size,
                )
                hero_cutout = _sample_hero_for_outro(
                    spec, pool=hero_pool, model_row=brief.compositor.model_row,
                )
                render_endcard_hero_state(
                    spec, hero_cutout=hero_cutout,
                    hero_box=endcard.hero_box, canvas_size=canvas_size,
                ).save(endcard_hero_p)
            # Existing cta_p write — keep for Task 8/9 transition; deleted in Task 10.
            if rebuild_overlays or not cta_p.exists():
                render_cta_state(
                    spec, canvas_size=canvas_size, cta_y=1380,
                    cta_title=cta_title, cta_subtitle=cta_subtitle,
                ).save(cta_p)
```

(The above is a structural sketch — keep the existing `if not is_outro: ... else: ...` shape that the file uses. Place the endcard writes inside the outro branch.)

After the loop, append the new paths to the list (around line 280):

```python
        cta_paths.append(cta_p)
        # NEW:
        endcard_mockup_paths.append(endcard_mockup_p)
        endcard_hero_paths.append(endcard_hero_p)
```

And initialize the new lists alongside the others (around line 201-205):

```python
    left_card_paths: list[Path] = []
    right_card_paths: list[Path] = []
    caption_paths: list[Path] = []
    models_row_paths: list[Path] = []
    cta_paths: list[Path] = []
    endcard_mockup_paths: list[Path] = []
    endcard_hero_paths: list[Path] = []
```

- [ ] **Step 8.2: Update the `compose(...)` call**

In the `compose(...)` call at the end of `render_brief` (around line 282-293), pass the new lists:

```python
        compose(
            brief=brief, srt_cues=cues,
            matted_speaker=matted_tmp,
            left_card_overlays=left_card_paths,
            right_card_overlays=right_card_paths,
            caption_overlays=caption_paths,
            models_row_overlays=models_row_paths,
            cta_overlays=cta_paths,
            endcard_mockup_overlays=endcard_mockup_paths,
            endcard_hero_overlays=endcard_hero_paths,
            out=out_path, fps=FPS,
            transition_s=brief.compositor.transition_s,
        )
```

- [ ] **Step 8.3: Update `compose()` signature in `ffmpeg_graph.py`**

In `src/smm/compositor/ffmpeg_graph.py`, find `def compose(` (around line 461). Add two new parameters with empty-list defaults:

```python
def compose(
    *,
    brief: Brief,
    srt_cues: ...,
    matted_speaker: Path,
    left_card_overlays: list[Path],
    right_card_overlays: list[Path],
    caption_overlays: list[Path],
    models_row_overlays: list[Path],
    cta_overlays: list[Path],
    endcard_mockup_overlays: list[Path] | None = None,
    endcard_hero_overlays: list[Path] | None = None,
    out: Path,
    fps: int,
    transition_s: float,
) -> Path:
    ...
```

Inside `compose`, after the existing layer registrations (`_emit_layer_inputs` calls), add:

```python
    endcard_mockup_idxs = _emit_layer_inputs(
        endcard_mockup_overlays or [], skip_for_kind="non-outro",
    )
    endcard_hero_idxs = _emit_layer_inputs(
        endcard_hero_overlays or [], skip_for_kind="non-outro",
    )
```

And include them when constructing `FilterInputs(...)`:

```python
    inputs = FilterInputs(
        left_card_idxs=left_card_idxs,
        right_card_idxs=right_card_idxs,
        caption_idxs=caption_idxs,
        models_row_idxs=models_row_idxs,
        cta_idxs=cta_idxs,
        endcard_mockup_idxs=endcard_mockup_idxs,
        endcard_hero_idxs=endcard_hero_idxs,
    )
```

- [ ] **Step 8.4: Update render_pipeline tests that exercise outro state**

Existing tests (`test_render_pipeline_outro_state_writes_one_png` or similar) assert exactly one PNG write per outro state. Update those to expect three writes (cta_p + endcard_mockup_p + endcard_hero_p). Or, if those tests use `MagicMock` to count calls, update the assertion count.

- [ ] **Step 8.5: Run pipeline tests**

```bash
poetry run pytest tests/test_smm_render_pipeline.py -v
```

Expected: PASS.

- [ ] **Step 8.6: Commit**

```bash
git add src/smm/render_pipeline.py src/smm/compositor/ffmpeg_graph.py tests/test_smm_render_pipeline.py
git commit -m "feat(smm): FB7 render_pipeline writes endcard PNGs alongside cta"
```

---

## Task 9: Update example brief + run end-to-end smoke test

**Files:**
- Modify: `briefs/full_color_combos.yaml`

- [ ] **Step 9.1: Add an `endcard` block to the example brief**

In `briefs/full_color_combos.yaml`, find the `compositor:` block and add:

```yaml
compositor:
  model_row: { slot_w: 360, slot_h: 540, overlap: 0.28, y_offset: 20 }
  transitions: { default: alpha_fade, segment_boundary: alpha_fade }
  sfx: { enabled: false, volume_db: -10 }
  endcard:
    mockup_path: "assets/smm/endcard_mockup.png"
    mockup_box: [60, 380, 580, 1480]
    hero_box: [560, 480, 1020, 1920]
```

- [ ] **Step 9.2: Run `RUN_FFMPEG=1` end-to-end smoke (gated, skip if no fixture available)**

If `assets/smm/endcard_mockup.png` exists in the operator's working tree:

```bash
RUN_FFMPEG=1 poetry run pytest tests/test_smm_*.py -k "real_ffmpeg or smoke" -v
```

Expected: PASS. If `assets/smm/endcard_mockup.png` is missing, skip this step and let the test gate handle it.

- [ ] **Step 9.3: Commit**

```bash
git add briefs/full_color_combos.yaml
git commit -m "docs(smm): FB7 add endcard block to example brief"
```

---

## Task 10: Delete render_cta + render_cta_state + cta_idxs migration

**Files:**
- Modify: `src/smm/overlays/compose_state.py` (delete `render_cta`, `render_cta_state`)
- Modify: `src/smm/render_pipeline.py` (delete cta path generation, drop `cta_paths` list)
- Modify: `src/smm/compositor/ffmpeg_graph.py` (delete `cta_idxs` from `FilterInputs`, remove cta overlay block from `build_filter_complex`)
- Delete tests: any test asserting `render_cta` / `render_cta_state` behavior

- [ ] **Step 10.1: Find every reference to remove**

```bash
grep -rn "render_cta\|cta_idxs\|cta_paths\|cta_overlays\|cta_p\|render_cta_state" src/smm/ tests/test_smm_*.py
```

This is the deletion target list. Expected references:
- `compose_state.py`: `render_cta`, `render_cta_state` definitions + their docstrings
- `render_pipeline.py`: `cta_p` path, `cta_paths` list, `cta_title`/`cta_subtitle`/`cta_y` params, `cta_overlays=cta_paths` kwarg, `render_cta_state` import
- `ffmpeg_graph.py`: `cta_idxs` field in `FilterInputs`, `cta_overlays` kwarg in `compose`, the cta overlay block in `build_filter_complex`, references in `total_inputs`
- Tests: `test_render_cta_default_text_unchanged`, `test_render_cta_custom_title_subtitle`, anything else asserting CTA text rendering

- [ ] **Step 10.2: Delete the symbols and references**

For each file:
- `compose_state.py`: delete `render_cta` (lines 67-90) and `render_cta_state` (lines 211-230). Keep all other functions.
- `render_pipeline.py`: drop `cta_paths` initialization, drop `cta_p` declaration, drop the `else: if rebuild_overlays or not cta_p.exists(): render_cta_state(...)` block (replaced by the endcard writes from Task 8). Drop `cta_overlays=cta_paths` from the `compose()` call. Drop `cta_title` / `cta_subtitle` local variables. Drop `render_cta_state` from the imports at top.
- `ffmpeg_graph.py`: drop `cta_idxs` from `FilterInputs`. Drop `cta_overlays` from `compose()` signature. Drop `cta_idxs = _emit_layer_inputs(...)` call. Drop `cta_idxs=cta_idxs` from the `FilterInputs(...)` constructor. Drop the cta overlay block from `build_filter_complex`. Update the sentinel-validation list in `build_filter_complex` to drop the cta entry. Update `total_inputs` to drop the cta channel.
- Tests: delete `test_render_cta_default_text_unchanged` and `test_render_cta_custom_title_subtitle`. Update any other test that asserted CTA rendering behavior.

After deletion, the chain in `build_filter_complex` ends at `endcard_hero` for outro states. Update the `last=False` flag on the endcard_hero overlay step to `last=True` so its output is renamed to `vout`. The fallback "no outro state" branch (rename last non-outro overlay's output to `vout`) stays unchanged.

- [ ] **Step 10.3: Run the full SMM suite**

```bash
poetry run pytest tests/test_smm_*.py -v
```

Expected: PASS, with no remaining references to `render_cta` or `cta_idxs`.

- [ ] **Step 10.4: Commit**

```bash
git add src/smm/overlays/compose_state.py src/smm/render_pipeline.py \
        src/smm/compositor/ffmpeg_graph.py tests/test_smm_compose_state.py \
        tests/test_smm_render_pipeline.py tests/test_smm_compositor_graph.py
git commit -m "feat(smm): FB7 delete render_cta + cta_idxs (replaced by endcard layers)"
```

---

## Task 11: Update `_spec_cache_key` payload (drop outro_text/cta_subtitle, add endcard fields)

**Files:**
- Modify: `src/smm/render_pipeline.py:51-96`
- Test: `tests/test_smm_render_pipeline.py` (re-pin or add)

- [ ] **Step 11.1: Find affected tests and existing pinned values**

```bash
grep -rn "_spec_cache_key\|outro_text\|outro_cta_subtitle" tests/test_smm_*.py
```

You'll find the FB9 pinned-output test (`test_spec_cache_key_includes_row_v2_marker`) that pinned a digest value. The new payload edits will change that digest. Decide upfront: do we re-pin the FB9 test, or is FB9 already merged at this point and we just have to bump the pin?

If FB9 is merged, this task re-pins the FB9 test once.

- [ ] **Step 11.2: Edit `_spec_cache_key`**

In `src/smm/render_pipeline.py`, change the function signature: drop the `outro_text` and `outro_cta_subtitle` parameters (since they no longer affect overlay PNGs):

```python
def _spec_cache_key(
    spec: StateSpec,
    *,
    model_row: ModelRowConfig,
    legacy_rng: bool,
    endcard: EndcardConfig | None = None,
) -> str:
```

(Remove the `outro_text=None, outro_cta_subtitle=None` parameters from the signature and their references in the payload.)

In the payload list, replace the outro_text/cta_subtitle lines with endcard-aware logic:

```python
    payload_parts = [
        spec.kind,
        spec.base or "",
        spec.contrast or "",
        spec.adj or "",
        f"row={model_row.slot_w}x{model_row.slot_h}o{model_row.overlap}y{model_row.y_offset}",
        f"legacy_rng={int(legacy_rng)}",
        "row_v2=1",  # from FB9 — keep this in place
    ]
    if spec.kind == "outro" and endcard is not None and endcard.mockup_path is not None:
        from os import path as _ospath
        try:
            mtime = _ospath.getmtime(endcard.mockup_path)
        except OSError:
            mtime = 0.0
        payload_parts.append(
            f"endcard=mockup={endcard.mockup_path}|mtime={mtime:.0f}"
            f"|mb={endcard.mockup_box}|hb={endcard.hero_box}"
        )
    payload = "|".join(payload_parts)
```

- [ ] **Step 11.3: Update every caller of `_spec_cache_key`**

```bash
grep -rn "_spec_cache_key" src/smm/
```

For each call site, replace the old `outro_text=...`, `outro_cta_subtitle=...` kwargs with `endcard=brief.compositor.endcard if is_outro else None`. The `is_outro` guard avoids hashing endcard fields for non-outro states.

- [ ] **Step 11.4: Re-run the FB9-pinned test, capture new digest, update pin**

```bash
poetry run pytest tests/test_smm_render_pipeline.py::test_spec_cache_key_includes_row_v2_marker -v
```

Capture the new digest from the failing assertion, update the pinned value in the test, re-run to confirm green.

- [ ] **Step 11.5: Re-run the FB9 sample-models pinned test if it depends on the same key**

```bash
poetry run pytest tests/test_smm_render_pipeline_random_models.py -v
```

Update any newly-failing pinned cast assignments using the same pattern as FB9 Task 7.

- [ ] **Step 11.6: Run full SMM suite**

```bash
poetry run pytest tests/test_smm_*.py
```

Expected: PASS.

- [ ] **Step 11.7: Commit**

```bash
git add src/smm/render_pipeline.py tests/test_smm_render_pipeline.py tests/test_smm_render_pipeline_random_models.py
git commit -m "feat(smm): FB7 _spec_cache_key keys on endcard fields, drops outro_text"
```

---

## Task 12: Final end-to-end verification + readme touch

- [ ] **Step 12.1: Run the complete SMM suite**

```bash
poetry run pytest tests/test_smm_*.py
```

Expected: ALL PASS. Note the test count in the commit message of Task 11 → confirm no test was deleted incidentally.

- [ ] **Step 12.2: Run gated suite if assets are available**

```bash
RUN_FFMPEG=1 poetry run pytest tests/test_smm_*.py -k "smoke or real_ffmpeg" -v
```

If `assets/smm/endcard_mockup.png` is present: PASS. Otherwise these tests are skipped — that's fine.

- [ ] **Step 12.3: Update HANDOVER.md or sub-spec docs if appropriate**

If the project uses `docs/ARCHITECTURE.md` or `src/smm/specs/06-compositor.md` to document layer structure, add a sentence noting that the `cta` layer was replaced by `endcard_mockup` + `endcard_hero` for outro states. (The user expects docs hygiene per CLAUDE.md "Workflow expectations".)

- [ ] **Step 12.4: Final commit**

```bash
git add docs/ARCHITECTURE.md src/smm/specs/06-compositor.md  # whichever you updated
git commit -m "docs(smm): FB7 note endcard layer replacement of cta in outro state"
```

---

## Self-review checklist (before merging)

- [ ] FB7 spec section "Brief schema additions" → covered by Tasks 1 + 2
- [ ] FB7 spec section "Validation" → covered by Task 2
- [ ] FB7 spec section "Layer rendering: render_endcard_mockup_state" → Task 3
- [ ] FB7 spec section "Layer rendering: render_endcard_hero_state" → Task 4
- [ ] FB7 spec section "Layer rendering: render_cta_state removed" → Task 10
- [ ] FB7 spec section "Hero cutout selection" (last segment's recolor pool, deterministic) → Task 5 + Task 8
- [ ] FB7 spec section "ffmpeg graph z-order chain" → Task 6 + Task 7 + Task 10
- [ ] FB7 spec section "Cache key invalidation" → Task 11
- [ ] FB7 spec section "Failure modes" → Task 2 (validation), Task 3/4 (RuntimeError on missing files)
- [ ] FB7 spec section "Test plan" → all bullet points have a corresponding task
- [ ] No placeholders in the merged code

---

## Out of scope (deferred per spec)

- Multi-phase outro animation (e.g. ШАБЛОН's "Following ↓" pill phase). Single-phase end card with mockup + hero is v1.
- Procedural mobile-mockup generation. Operator supplies a fixed PNG.
- Generic chroma-keyed video templates as a compositor input.
- Hero-pool curation separate from the segment recolor pool.
