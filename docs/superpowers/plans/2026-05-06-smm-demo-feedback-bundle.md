# SMM Demo-Feedback Bundle (FB5 + FB1 + FB3 + FB4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Land four cache-friendly product fixes from the 2026-05-06 demo run as a single bundled branch — Gemini prompt now uses hex codes only (FB5), palette covers the avatar's actual vocabulary (FB1), each segment shows a different randomized cast of 4 models (FB3), and a sizing A/B harness renders four model-row profiles for visual selection (FB4).

**Architecture:** Self-contained additive changes spanning the recolor + extraction + render-pipeline tiers. FB5 lands first because bumping `_PROMPT_VERSION` invalidates the Gemini cache exactly once — running it before FB3 means the new pool warms to N=12 directly under the new prompt, saving a $32-ish cold-cache cycle. No schema bump (stay on `schema_version: 1`); new fields default to current behavior. FB6 (transitions) is explicitly out of scope — separate sub-spec.

**Tech Stack:** Python 3.13, pytest, PIL, ffmpeg (RUN_FFMPEG=1 gated), google-genai (mocked in unit tests), pyyaml.

**Branch:** `smm-feedback-bundle` off main HEAD `dc9be44`. Final merge target: local `main`.

**Locked defaults (any can be redirected before the implementer dispatch):**
- FB5 prompt template: `"...recolor this person's outfit to a top in the color {base_hex} with accents in {contrast_hex}..."` — hex-only, no color names.
- FB1 palette adds 17 entries: `caramel #c68e4e, beige #e8d4b8, olive #6b7245, mustard #d8a814, chocolate #4b2c20, blush #e6b3a8, tan #d2b48c, sage #9caf88, coral #ff7f50, teal #008080, mint #b8e6c1, charcoal #36454f, peach #ffcba4, lavender #c8a2c8, mauve #b784a7, rust #b7410e, terracotta #cc6f4f` (12 + 17 = 29 total).
- FB3 random seed = `int(_spec_cache_key, 16)` (existing 32-bit per-segment digest); pool size = `12` exposed as `Brief.compositor.model_pool_size`.
- FB4 four profiles to render: `current 460/700/0.35/60`, `bigger-tighter 520/780/0.45/40`, `max-canvas 480/720/0.45/40`, `no-crop 360/540/0.40/40`. Defaults bump deferred to a follow-up commit after user picks visually.

---

## File Structure

**New:**
- `assets/smm/combo_cards/card_<name>.png` — 17 new Pantone-style cards (one per new color).
- `scripts/render_size_variants.py` — render the same brief at the 4 profiles to `tmp/size_variants/profile_<name>/reel.mp4`.
- `tests/test_smm_render_pipeline_random_models.py` — FB3 random-sampling tests.

**Modified:**
- `src/smm/recolor/pipeline.py` — FB5 prompt template + `_PROMPT_VERSION` 1→2 + `_format_color_display` returns hex-only when palette hex available.
- `assets/smm/palette.json` — FB1 palette expansion.
- `src/smm/brief.py` — FB3 adds `model_pool_size: int = 12` to `CompositorConfig`; `_brief_from_dict` parses it.
- `src/smm/render_pipeline.py` — FB3 swaps `active_recolor_fn(spec.base, spec.contrast, 4)` for `random.Random(seed).sample(active_recolor_fn(spec.base, spec.contrast, pool), 4)`.
- `tests/test_smm_recolor_pipeline.py` — update FB5 prompt-content assertion (color names no longer in prompt).
- `tests/test_smm_brief.py` — add palette round-trip + `model_pool_size` parsing tests.
- `tests/test_smm_extraction_prompts.py` — round-trip a few new colors through `build_system_prompt` to assert they appear in `color_list`.

**Untouched (FB4 defaults bump deferred):** `src/smm/brief.py:71-75` (`ModelRowConfig` defaults). `tests/fixtures/smm/baseline_overlay_md5s.json` — only regenerated if FB4 follow-up bumps defaults.

---

## Task Breakdown

Order is forced: **T1 (FB5) → T2 (FB1) → T3 (FB3) → T4 (FB4)**.
- T1 first: prompt-version bump invalidates Gemini cache. Doing T1 before T3 means T3's pool-warming runs the *new* prompt, not the old one.
- T2 before T3: new palette colors need to be valid before the brief validation can accept them in the demo brief's recolor pool.
- T3 before T4: FB4's variants render against a brief that uses FB3's randomization; otherwise all 4 variants show the same cast and the visual A/B is muddied.
- All four commits land on the same branch; no inter-task rollback needed.

---

### Task 1 (FB5): Hex-only Gemini recolor prompt + `_PROMPT_VERSION` 1→2

**Files:**
- Modify: `src/smm/recolor/pipeline.py` (lines 41, 49-53, 97-105, 188-192)
- Modify: `tests/test_smm_recolor_pipeline.py` (lines 119-154 — `test_recolor_writes_manifest_entry_with_correct_metadata` prompt assertion)

- [ ] **Step 1: Write the failing test**

In `tests/test_smm_recolor_pipeline.py`, add a new test:

```python
def test_recolor_prompt_uses_hex_codes_only_no_color_names(tmp_path):
    """FB5: Gemini prompt must reference colors by hex code only.

    Names are ambiguous (Gemini's training distribution may drift); hex codes are
    canonical. Names appear nowhere in the substituted prompt — only the hex.
    """
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 1)
    gemini = FakeGeminiClient()

    recolor_for_segment(
        "blue", "white", 1,
        source_cutouts=sources,
        cache_dir=cache_dir,
        gemini=gemini,
        rematte_fn=_fake_rematte,
        palette={"blue": "#0053a0", "white": "#ffffff"},
    )
    prompt = gemini.calls[0]["prompt"]
    # Hex codes present
    assert "#0053a0" in prompt
    assert "#ffffff" in prompt
    # Color names NOT present (case-insensitive)
    assert "blue" not in prompt.lower()
    assert "white" not in prompt.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smm_recolor_pipeline.py::test_recolor_prompt_uses_hex_codes_only_no_color_names -v`
Expected: FAIL — `assert "blue" not in prompt.lower()` (current prompt is `"Recolor this person's outfit to blue (#0053a0) top with white (#ffffff) accents..."`).

- [ ] **Step 3: Update the prompt template + format helper + version bump**

In `src/smm/recolor/pipeline.py`:

```python
# Line 41: bump version
_PROMPT_VERSION: int = 2
"""Bump when the prompt template below changes.

Older cache entries remain on disk (they are not auto-pruned), but
RecolorCache.lookup filters them out. To roll back, re-set the constant.

History:
- v1: name + hex anchor format ("blue (#0053a0)").
- v2 (FB5, 2026-05-06): hex-only format ("the color #0053a0") to drop name
  ambiguity. See docs/superpowers/specs/2026-05-06-smm-demo-feedback-tasks.md.
"""

# Lines 49-53: hex-only template
_PROMPT_TEMPLATE = (
    "Recolor this person's outfit to a top in the color {base_display} with "
    "accents in {contrast_display}. Preserve the pose, face, hair, body, and "
    "background transparency. Photorealistic, fashion editorial style."
)

# Lines 97-105: drop the name when hex is available
def _format_color_display(name: str, palette_hex: str | None) -> str:
    """Build the substitution string for {base_display} / {contrast_display}.

    With hex available: '#d01c1f' — Gemini's only color anchor. Names are
    dropped because they introduce training-distribution ambiguity (e.g. "red"
    in Gemini's prior may not match the SMM palette's #d01c1f).
    Without hex (e.g. tests pass a stub palette without the key): just the name.
    """
    if palette_hex:
        return palette_hex
    return name
```

- [ ] **Step 4: Update the existing prompt-content assertion**

The test at `tests/test_smm_recolor_pipeline.py:119-154` (`test_recolor_writes_manifest_entry_with_correct_metadata`) currently asserts both names AND hex appear in the prompt. Change the prompt-content block (lines 149-154) to:

```python
    # FB5: prompt was substituted with hex codes only (no color names).
    prompt = gemini.calls[0]["prompt"]
    assert "#0053a0" in prompt
    assert "#ffffff" in prompt
    assert "blue" not in prompt.lower()
    assert "white" not in prompt.lower()
```

- [ ] **Step 5: Run all recolor tests to verify they pass**

Run: `pytest tests/test_smm_recolor_pipeline.py -v`
Expected: all green, including the new `test_recolor_prompt_uses_hex_codes_only_no_color_names` and the updated metadata test.

- [ ] **Step 6: Run smm unit suite to catch any cascade**

Run: `pytest tests/test_smm_*.py -q`
Expected: all green. (Cache-key tests in `test_smm_render_pipeline.py` should be unaffected — they don't bake in `_PROMPT_VERSION`.)

- [ ] **Step 7: Commit**

```bash
git add src/smm/recolor/pipeline.py tests/test_smm_recolor_pipeline.py
git commit -m "feat(smm-recolor): hex-only Gemini prompt; bump _PROMPT_VERSION 1→2 (FB5)"
```

---

### Task 2 (FB1): Palette expansion + Pantone cards

**Files:**
- Modify: `assets/smm/palette.json` (12 → 29 entries)
- Create: `assets/smm/combo_cards/card_caramel.png`, `card_beige.png`, `card_olive.png`, `card_mustard.png`, `card_chocolate.png`, `card_blush.png`, `card_tan.png`, `card_sage.png`, `card_coral.png`, `card_teal.png`, `card_mint.png`, `card_charcoal.png`, `card_peach.png`, `card_lavender.png`, `card_mauve.png`, `card_rust.png`, `card_terracotta.png` (17 cards)
- Modify: `tests/test_smm_brief.py` (palette round-trip)
- Modify: `tests/test_smm_extraction_prompts.py` (system-prompt color-list round-trip)

**Pre-flight:** Confirm `assets/smm/combo_cards/` exists and how the existing 12 cards are named (`card_<name>.png` convention).

```bash
ls assets/smm/combo_cards/ | head
```

- [ ] **Step 1: Write failing palette round-trip tests**

Append to `tests/test_smm_brief.py`:

```python
def test_palette_includes_demo_run_vocabulary():
    """FB1: Palette must cover the avatar's actual vocabulary.

    Without these entries, the LLM extractor silently substitutes (caramel→brown,
    beige→cream, olive→???) so brief.yaml lies about what the audio says. The
    full demo-run vocabulary is the floor; additional curated colors are fine.
    """
    palette = load_palette()
    required = {
        "caramel", "beige", "olive", "mustard", "chocolate", "blush", "tan",
        "sage", "coral", "teal", "mint", "charcoal", "peach", "lavender",
        "mauve", "rust", "terracotta",
    }
    missing = required - set(palette)
    assert not missing, f"palette missing FB1 entries: {sorted(missing)}"


def test_palette_hex_codes_are_well_formed():
    """Every palette entry maps to a 6-hex-char string starting with '#'."""
    palette = load_palette()
    bad = {k: v for k, v in palette.items()
           if not (isinstance(v, str) and v.startswith("#") and len(v) == 7)}
    assert not bad, f"palette entries with malformed hex: {bad}"
```

(Adjust the `load_palette` import at the top of the file to match what's already used elsewhere — `from smm.pantone import load_palette` per `src/smm/render_pipeline.py:19`.)

Append to `tests/test_smm_extraction_prompts.py`:

```python
def test_system_prompt_lists_new_palette_colors():
    """FB1: build_system_prompt must inject every palette key into the
    canonical color list — including the demo-run vocabulary."""
    from smm.extraction.prompts import build_system_prompt
    from smm.pantone import load_palette
    sp = build_system_prompt(load_palette())
    for name in ("caramel", "olive", "mustard", "blush", "terracotta"):
        assert f"- {name}" in sp, f"system prompt missing color: {name}"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_smm_brief.py::test_palette_includes_demo_run_vocabulary tests/test_smm_extraction_prompts.py::test_system_prompt_lists_new_palette_colors -v`
Expected: FAIL — palette only has 12 entries.

- [ ] **Step 3: Expand the palette**

Replace `assets/smm/palette.json` contents with:

```json
{
  "red": "#d01c1f",
  "pink": "#f5b0bd",
  "blue": "#00539c",
  "yellow": "#f6d155",
  "gray": "#848283",
  "purple": "#5f4b8b",
  "black": "#2d2c2f",
  "white": "#f4f5f0",
  "cream": "#f4d8c6",
  "navy": "#223a5e",
  "brown": "#4e403b",
  "burgundy": "#582b36",
  "caramel": "#c68e4e",
  "beige": "#e8d4b8",
  "olive": "#6b7245",
  "mustard": "#d8a814",
  "chocolate": "#4b2c20",
  "blush": "#e6b3a8",
  "tan": "#d2b48c",
  "sage": "#9caf88",
  "coral": "#ff7f50",
  "teal": "#008080",
  "mint": "#b8e6c1",
  "charcoal": "#36454f",
  "peach": "#ffcba4",
  "lavender": "#c8a2c8",
  "mauve": "#b784a7",
  "rust": "#b7410e",
  "terracotta": "#cc6f4f"
}
```

- [ ] **Step 4: Generate the 17 new combo cards**

Run, one card per color:

```bash
for entry in \
  "caramel #c68e4e" "beige #e8d4b8" "olive #6b7245" "mustard #d8a814" \
  "chocolate #4b2c20" "blush #e6b3a8" "tan #d2b48c" "sage #9caf88" \
  "coral #ff7f50" "teal #008080" "mint #b8e6c1" "charcoal #36454f" \
  "peach #ffcba4" "lavender #c8a2c8" "mauve #b784a7" "rust #b7410e" \
  "terracotta #cc6f4f"; do
    name=${entry% *}; hex=${entry#* }
    python scripts/generate_pantone_card.py --hex "$hex" --label "$(echo $name | tr a-z A-Z)" \
      --out "assets/smm/combo_cards/card_$name.png" --width 1080 --height 1350
done
```

(If the existing card sizing differs from 1080×1350, match it by inspecting one of the existing 12 cards first: `python -c "from PIL import Image; print(Image.open('assets/smm/combo_cards/card_red.png').size)"`. Adjust `--width`/`--height` to match.)

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_smm_brief.py tests/test_smm_extraction_prompts.py -q`
Expected: green.

- [ ] **Step 6: Sanity-check visual output**

Open one of the new cards to confirm rendering — `open assets/smm/combo_cards/card_caramel.png` (or `card_olive.png`). Should show the color block + label + hex footer in the established Pantone style.

- [ ] **Step 7: Commit**

```bash
git add assets/smm/palette.json assets/smm/combo_cards/card_caramel.png \
  assets/smm/combo_cards/card_beige.png assets/smm/combo_cards/card_olive.png \
  assets/smm/combo_cards/card_mustard.png assets/smm/combo_cards/card_chocolate.png \
  assets/smm/combo_cards/card_blush.png assets/smm/combo_cards/card_tan.png \
  assets/smm/combo_cards/card_sage.png assets/smm/combo_cards/card_coral.png \
  assets/smm/combo_cards/card_teal.png assets/smm/combo_cards/card_mint.png \
  assets/smm/combo_cards/card_charcoal.png assets/smm/combo_cards/card_peach.png \
  assets/smm/combo_cards/card_lavender.png assets/smm/combo_cards/card_mauve.png \
  assets/smm/combo_cards/card_rust.png assets/smm/combo_cards/card_terracotta.png \
  tests/test_smm_brief.py tests/test_smm_extraction_prompts.py
git commit -m "feat(smm): expand palette to 29 entries to cover avatar vocabulary (FB1)"
```

---

### Task 3 (FB3): Stable random model selection per segment

**Files:**
- Modify: `src/smm/brief.py` (add `model_pool_size: int = 12` to `CompositorConfig`)
- Modify: `src/smm/render_pipeline.py` (`_spec_cache_key` already exists; add `_sample_models_for_state` helper; rewire non-legacy_rng branch)
- Create: `tests/test_smm_render_pipeline_random_models.py`
- Modify: `tests/test_smm_brief.py` (add `model_pool_size` parsing test)
- Modify: `tests/test_smm_render_pipeline.py:142-145` — bump hardcoded `n=4` assertion to match `model_pool_size` default (`12`).

**StateSpec contract** (from `src/smm/overlays/compose_state.py:22-29`):
```python
@dataclass
class StateSpec:
    kind: str                    # "halfA" | "halfB" | "outro"
    start_s: float
    end_s: float
    base: Optional[str]
    contrast: Optional[str]
    adj: Optional[str]
```
All test construction must pass `kind`, `start_s`, `end_s`, `base`, `contrast`, `adj`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_smm_render_pipeline_random_models.py`:

```python
"""FB3: render_brief samples 4-of-N model paths per segment with a stable per-spec seed."""
from __future__ import annotations

import random
from pathlib import Path

from smm.brief import ModelRowConfig
from smm.overlays.compose_state import StateSpec
from smm.render_pipeline import _sample_models_for_state, _spec_cache_key


def _stub_pool(n: int) -> list[Path]:
    return [Path(f"/tmp/recolored_{i:02d}.png") for i in range(1, n + 1)]


def _spec(base: str = "red", contrast: str = "black", adj: str = "bold") -> StateSpec:
    return StateSpec(
        kind="halfA", start_s=0.0, end_s=2.0,
        base=base, contrast=contrast, adj=adj,
    )


def test_sample_models_stable_for_same_state():
    """Same StateSpec + same model_row + same legacy_rng → same 4 paths every call."""
    spec = _spec()
    row = ModelRowConfig()
    pool = _stub_pool(12)
    a = _sample_models_for_state(spec, pool=pool, model_row=row, legacy_rng=False)
    b = _sample_models_for_state(spec, pool=pool, model_row=row, legacy_rng=False)
    assert a == b
    assert len(a) == 4
    assert all(p in pool for p in a)


def test_sample_models_diverges_for_different_states():
    """Different StateSpec → different 4 paths (with overwhelming probability)."""
    row = ModelRowConfig()
    pool = _stub_pool(12)
    a = _sample_models_for_state(
        _spec(base="red", contrast="black", adj="bold"),
        pool=pool, model_row=row, legacy_rng=False,
    )
    b = _sample_models_for_state(
        _spec(base="red", contrast="white", adj="elegant"),
        pool=pool, model_row=row, legacy_rng=False,
    )
    # Could match by luck, but with 12-choose-4 = 495 there should be ≥1 difference.
    assert a != b


def test_sample_models_pool_smaller_than_4_returns_pool():
    """Edge case: pool size < 4 — return the full pool (rather than crash)."""
    row = ModelRowConfig()
    pool = _stub_pool(3)
    out = _sample_models_for_state(
        _spec(), pool=pool, model_row=row, legacy_rng=False,
    )
    assert sorted(out) == sorted(pool)


def test_sample_models_seed_derived_from_spec_cache_key():
    """The sample is deterministic from _spec_cache_key — re-derive in test to lock the contract."""
    spec = _spec()
    row = ModelRowConfig()
    pool = _stub_pool(12)
    seed = int(_spec_cache_key(spec, model_row=row, legacy_rng=False), 16)
    expected = random.Random(seed).sample(pool, 4)
    actual = _sample_models_for_state(spec, pool=pool, model_row=row, legacy_rng=False)
    assert actual == expected
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smm_render_pipeline_random_models.py -v`
Expected: FAIL — `_sample_models_for_state` does not exist.

- [ ] **Step 3: Add `model_pool_size` to `CompositorConfig`**

In `src/smm/brief.py`, after line 98 (`transition_s: float = 0.4`), in the `CompositorConfig` dataclass:

```python
@dataclass
class CompositorConfig:
    model_row: ModelRowConfig = field(default_factory=ModelRowConfig)
    transitions: TransitionsConfig = field(default_factory=TransitionsConfig)
    sfx: SfxConfig = field(default_factory=SfxConfig)
    transition_s: float = 0.4
    model_pool_size: int = 12  # FB3: per-segment cutout pool size; 4 are sampled.
```

In `_brief_from_dict` (lines 138-144), parse the new field:

```python
    compositor = CompositorConfig(
        model_row=ModelRowConfig(**comp_d.get("model_row", {})),
        transitions=TransitionsConfig(**comp_d.get("transitions", {})),
        sfx=SfxConfig(**comp_d.get("sfx", {})),
        transition_s=float(comp_d.get("transition_s", 0.4)),
        model_pool_size=int(comp_d.get("model_pool_size", 12)),
    )
```

- [ ] **Step 4: Add `_sample_models_for_state` to render_pipeline + rewire**

In `src/smm/render_pipeline.py`, add after `_spec_cache_key` (after line 81):

```python
def _sample_models_for_state(
    spec: StateSpec,
    *,
    pool: list[Path],
    model_row: ModelRowConfig,
    legacy_rng: bool,
    k: int = 4,
) -> list[Path]:
    """Deterministic random sample of k paths from `pool`, seeded by spec identity.

    Same StateSpec + same model_row + same legacy_rng flag → same sample on every
    re-render, so re-runs of `smm render` reproduce the cast exactly. Different
    specs get different casts (with overwhelming probability for k=4 of N=12).

    If the pool has < k entries, returns the full pool (cast smaller than 4).
    """
    if len(pool) <= k:
        return list(pool)
    seed = int(_spec_cache_key(spec, model_row=model_row, legacy_rng=legacy_rng), 16)
    return random.Random(seed).sample(pool, k)
```

Then update `render_brief` so the non-legacy_rng branch fetches the full pool and samples (replace line 162-164):

```python
            elif legacy_rng_state is not None:
                seg_models = legacy_rng_state.sample(cutouts, k=4)
            else:
                pool_size = brief.compositor.model_pool_size
                pool = active_recolor_fn(spec.base, spec.contrast, pool_size)
                seg_models = _sample_models_for_state(
                    spec, pool=pool, model_row=brief.compositor.model_row,
                    legacy_rng=False,
                )
```

- [ ] **Step 5: Run the FB3 tests**

Run: `pytest tests/test_smm_render_pipeline_random_models.py -v`
Expected: all 4 tests pass.

- [ ] **Step 6: Add brief-parsing test for `model_pool_size`**

Append to `tests/test_smm_brief.py`:

```python
def test_brief_parses_model_pool_size_with_default():
    """FB3: CompositorConfig.model_pool_size parses (and defaults to 12 if absent)."""
    from smm.brief import CompositorConfig
    cfg = CompositorConfig()
    assert cfg.model_pool_size == 12

    # YAML round-trip: explicit value preserved
    import yaml
    from smm.brief import _brief_from_dict
    minimal_yaml = """
schema_version: 1
source:
  script: hi
  heygen: {avatar_id: a, voice_id: v}
  artifacts: {video_path: x.mp4, srt_path: x.srt, duration_s: 10.0}
segments:
  - cue_range: [1, 1]
    base: red
    halves:
      - {contrast: black, adj: bold}
      - {contrast: cream, adj: elegant}
compositor:
  model_pool_size: 8
"""
    brief = _brief_from_dict(yaml.safe_load(minimal_yaml))
    assert brief.compositor.model_pool_size == 8
```

- [ ] **Step 7: Update existing render_brief stub-recolor assertion**

`tests/test_smm_render_pipeline.py:142-145` hardcodes the `n=4` recolor call:

```python
    assert captured_calls[0] == ("red", "black", 4)
    assert captured_calls[1] == ("red", "cream", 4)
    assert captured_calls[2] == ("pink", "white", 4)
    assert captured_calls[3] == ("pink", "navy", 4)
```

After FB3, `render_brief` calls `recolor_fn` with `pool_size=12` (the new default). Replace lines 142-145 with:

```python
    assert captured_calls[0] == ("red", "black", 12)
    assert captured_calls[1] == ("red", "cream", 12)
    assert captured_calls[2] == ("pink", "white", 12)
    assert captured_calls[3] == ("pink", "navy", 12)
```

The `assert len(cuts) == 4` on line 149 stays — `cuts` is the post-sample 4-of-12 list passed to `render_front_state`.
The docstring on line 103 should also be updated:

```python
    """Default path: recolor_fn is called for each non-outro state with (base, contrast, model_pool_size)."""
```

- [ ] **Step 8: Run brief tests + cascade check**

Run: `pytest tests/test_smm_brief.py tests/test_smm_render_pipeline.py tests/test_smm_render_pipeline_random_models.py -q`
Expected: all green.

- [ ] **Step 9: Commit**

```bash
git add src/smm/brief.py src/smm/render_pipeline.py \
  tests/test_smm_brief.py tests/test_smm_render_pipeline.py \
  tests/test_smm_render_pipeline_random_models.py
git commit -m "feat(smm-render): randomized 4-of-N model selection per segment (FB3)"
```

---

### Task 4 (FB4): Sizing A/B harness — defaults bump deferred

**Files:**
- Create: `scripts/render_size_variants.py`

This task ships the harness only. The default values in `ModelRowConfig` stay at the current 460/700/0.35/60 until the user picks a profile from the rendered variants and we land a 1-line follow-up commit.

- [ ] **Step 1: Author the harness script**

Create `scripts/render_size_variants.py`:

```python
"""Render the same brief at four model-row size profiles for visual A/B (FB4).

Output:
    tmp/size_variants/profile_<name>/reel.mp4

Profiles:
    current        — slot_w=460  slot_h=700  overlap=0.35  y_offset=60   (current default)
    bigger-tighter — slot_w=520  slot_h=780  overlap=0.45  y_offset=40
    max-canvas     — slot_w=480  slot_h=720  overlap=0.45  y_offset=40
    no-crop        — slot_w=360  slot_h=540  overlap=0.40  y_offset=40

Usage:
    python scripts/render_size_variants.py path/to/brief.yaml
    open tmp/size_variants/profile_*/reel.mp4

After picking a profile visually, bump src/smm/brief.py ModelRowConfig defaults
to the chosen values + commit on the same branch.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from copy import deepcopy
from pathlib import Path

# Allow running from repo root without install
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smm.brief import load_brief, save_brief
from smm.render_pipeline import render_brief

PROFILES: dict[str, dict] = {
    "current":        {"slot_w": 460, "slot_h": 700, "overlap": 0.35, "y_offset": 60},
    "bigger-tighter": {"slot_w": 520, "slot_h": 780, "overlap": 0.45, "y_offset": 40},
    "max-canvas":     {"slot_w": 480, "slot_h": 720, "overlap": 0.45, "y_offset": 40},
    "no-crop":        {"slot_w": 360, "slot_h": 540, "overlap": 0.40, "y_offset": 40},
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("brief", type=Path, help="Path to brief.yaml to re-render")
    p.add_argument(
        "--out-root", type=Path, default=Path("tmp/size_variants"),
        help="Output directory root (one subfolder per profile)",
    )
    args = p.parse_args()

    base_brief = load_brief(args.brief)

    for name, dims in PROFILES.items():
        variant = deepcopy(base_brief)
        variant.compositor.model_row.slot_w = dims["slot_w"]
        variant.compositor.model_row.slot_h = dims["slot_h"]
        variant.compositor.model_row.overlap = dims["overlap"]
        variant.compositor.model_row.y_offset = dims["y_offset"]

        out_dir = args.out_root / f"profile_{name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        variant_brief_path = out_dir / "brief.yaml"
        save_brief(variant, variant_brief_path)

        # Force-rebuild overlays so each profile renders its own caption_y / row geometry.
        out_mp4 = out_dir / "reel.mp4"
        print(f"[render_size_variants] {name}: {dims}  →  {out_mp4}")
        render_brief(
            brief_path=variant_brief_path,
            out_path=out_mp4,
            rebuild_matte=False,
            rebuild_overlays=True,
        )

    print(f"\nDone. Open variants:\n  open {args.out_root}/profile_*/reel.mp4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Smoke-test the script with `--help`**

Run: `python scripts/render_size_variants.py --help`
Expected: argparse help message with the docstring.

- [ ] **Step 3: Verify the harness against a fixture brief (no real render)**

This is a sanity-check that the script imports cleanly and `save_brief` round-trips with the new `model_pool_size` field. Use Python to dry-load:

```bash
python -c "
import sys; sys.path.insert(0, 'src')
from smm.brief import load_brief, save_brief
from copy import deepcopy
# Find any existing brief.yaml in tests/fixtures or assets to round-trip
from pathlib import Path
fixtures = list(Path('tests/fixtures').rglob('brief.yaml')) + list(Path('assets').rglob('brief*.yaml'))
print(f'found {len(fixtures)} brief fixtures')
"
```

If no fixture brief is found, this step is informational only — the harness will be exercised end-to-end in step 4 once the user provides a brief path.

- [ ] **Step 4: Commit (defaults bump deferred)**

```bash
git add scripts/render_size_variants.py
git commit -m "feat(smm): scripts/render_size_variants.py — visual A/B harness (FB4 part 1)"
```

**After commit:** Hand off to user with command `python scripts/render_size_variants.py assets/smm/tmp/demo_run/brief.yaml`. User picks a profile visually; follow-up 1-line commit bumps `ModelRowConfig` defaults in `src/smm/brief.py:71-75` to the chosen values.

---

## Cross-cutting verification (after T4 commit)

- [ ] **Run the full smm test suite:**

```bash
pytest tests/test_smm_*.py tests/integration/test_smm_*.py -q
```

Expected: 369 + new tests (≈ 379-385 unit). 4 + (potentially) new gated tests skip without `RUN_FFMPEG=1`/`RUN_RVM=1`.

- [ ] **Confirm branch is clean and ready for cross-cutting review:**

```bash
git status                         # clean
git log --oneline main..HEAD       # 4 commits
git diff main..HEAD --stat         # touched files match the file structure section above
```

- [ ] **Hand off to superpowers:code-reviewer for cross-cutting review** (per established post-merge pattern from sub-spec 05/06). Reviewer should verify:
  1. T1 cache key invariant: `_PROMPT_VERSION` v1 entries no longer surface from `cache.lookup` after the bump.
  2. T2 palette validation: `validate_brief` accepts new colors as `base`/`contrast` (no code change needed; verify by reading the validator).
  3. T3 random sampling: cast for the same `(base, contrast, adj)` is reproducible across runs; cast for distinct specs differs.
  4. T4 harness: profile values match the spec table; output paths don't collide with the working `assets/smm/tmp/demo_run/` artifacts.
  5. No `_PROMPT_VERSION` references in tests are out of sync.

---

## Self-review checks (run before dispatching the implementer)

**Spec coverage:**
- FB5 — T1 covers prompt template + version + tests. ✓
- FB1 — T2 covers palette + cards + 2 tests. ✓
- FB3 — T3 covers `model_pool_size` config + sample helper + integration in `render_brief` + tests. ✓
- FB4 — T4 covers harness script. Defaults bump explicitly deferred (in the task header AND the commit message). ✓
- FB2 / FB6 — explicitly out of scope (separate streams). ✓

**Placeholder scan:** No "TBD"/"TODO"/"similar to X"/"add appropriate"/"fill in details" anywhere. Code blocks present at every code step. Test code is concrete with assertions.

**Type / signature consistency:**
- `_sample_models_for_state` signature in T3 step 1 (test file) matches T3 step 4 (production file): `(spec, *, pool, model_row, legacy_rng, k=4) -> list[Path]`. ✓
- `_spec_cache_key` is reused as the seed source — its existing signature `(spec, *, model_row, legacy_rng, outro_text=None, outro_cta_subtitle=None) -> str` works because the helper passes only the first three. ✓
- `Brief.compositor.model_pool_size` declared in T3 step 3, consumed in T3 step 4. ✓
- `_PROMPT_VERSION` int reference: T1 step 3 sets it to `2`; existing tests use the symbol (`from smm.recolor.pipeline import _PROMPT_VERSION`) and stay in sync automatically. ✓

**Open questions / risks:**
- T2 step 4 card-rendering loop assumes `scripts/generate_pantone_card.py` works with `--hex` + `--label`. Spot-checked earlier: yes, it does (lines 206-215 of the script). Existing 12 cards use the `card_<name>.png` naming convention — the generated 17 new cards match.
- T4 step 3 dry-load may not find a fixture brief; that's why it's informational. The actual A/B render is a manual user step after merge.
- FB3 random sampling currently uses Python's `random.Random` Mersenne Twister, seeded from a 32-bit md5 prefix. That's plenty for 12-choose-4 distribution; cryptographic strength not needed.
- Existing `test_smm_render_pipeline.py:109-111` stub returns `[Path(...) for i in range(n)]` — already n-aware, so it scales from 4 to 12 transparently. Only the `==4` assertions need updating (covered explicitly in T3 step 7).

---

## Execution

After this plan is reviewed:
- **Branch:** `git checkout -b smm-feedback-bundle dc9be44`.
- **Sub-skill:** superpowers:subagent-driven-development with sonnet for the implementer.
- **Quota fallback:** if subagent quota hits mid-execution, fall back to direct execution + spec-compliance subagent only; roll code-quality into the cross-cutting review (precedent: silence-trim Tasks 5-6, sub-spec 06 cleanup branch).
- **Final review:** superpowers:code-reviewer cross-cutting pass on the 4-commit branch before merging to local main.
- **Memory updates:** `project_color_combos_smm.md` (note bundle landing) + new `session_<sha>_handoff.md`.
