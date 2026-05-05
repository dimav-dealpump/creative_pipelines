# Sub-spec 06 v1 — Compositor R3 + SFX + Recolor Wiring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire the Gemini recolor pipeline into the renderer, ship a bigger model row, and add segment-boundary whoosh SFX so sub-spec 05's cached PNGs become visible in the final reel.

**Architecture:** Three orthogonal changes that all land on the rendering side: (1) `ModelRowConfig` defaults bump from POC sizing to spec sizing; (2) new `compositor/sfx.py` module + `FilterInputs.sfx_idxs` extension to mix one whoosh per state-boundary into the audio chain when `brief.compositor.sfx.enabled`; (3) `render_brief` gains a `recolor_fn` injection point that replaces the random-pool cutout selection with `recolor_for_segment(base, contrast, 4)` per non-outro state. The `--legacy-rng` path is preserved for the old random selector but no longer claims POC byte-equivalence (R3 sizing changed).

**Tech Stack:** Python (existing), pytest, ffmpeg `filter_complex` (audio amix added), PIL, the existing `smm.recolor.recolor_for_segment` API, the existing `smm.compositor.ffmpeg_graph` filter builder.

---

## Branch setup

Checkout the new branch off `a7661e8` (current main HEAD). No worktree — SMM work stays on the same checkout per the established pattern.

```bash
git checkout -b smm-compositor a7661e8
```

Confirm baseline before Task 1:

```bash
PYTHONPATH=src python -m pytest tests/test_smm_*.py -q 2>&1 | tail -3
# Expected: 335 passed, 4 skipped, 5 warnings in ~7s
```

---

## File structure

**Modify:**
- `src/smm/brief.py` — bump `ModelRowConfig` defaults (Task 1).
- `src/smm/paths.py` — add `SFX_DIR` constant (Task 3).
- `src/smm/overlays/compose_state.py` — document `caption_y` derivation rule (Task 2).
- `src/smm/render_pipeline.py` — derive `caption_y` from brief; add `recolor_fn` injection (Tasks 2, 8).
- `src/smm/compositor/ffmpeg_graph.py` — add `CompositorError`, extend `FilterInputs` with `sfx_idxs`, extend `build_filter_complex` / `build_compose_argv` / `compose` with SFX support (Tasks 4–7).
- `tests/fixtures/smm/sample_brief.yaml` — drop explicit `model_row` block so dataclass defaults apply (Task 1).
- `src/smm/specs/00-architecture.md` — sub-spec 06 status row (Task 9).
- `src/smm/specs/06-compositor.md` — v1 scope subsection (Task 9).

**Create:**
- `src/smm/compositor/sfx.py` — SFX library enumeration + boundary→sample picker (Task 3).
- `tests/test_smm_compositor_sfx.py` — unit tests for sfx.py helpers (Task 3).
- `tests/fixtures/smm/expected_filter_complex_sfx.txt` — snapshot for SFX-enabled filter graph (Task 5).

**Touch (assert behavior in new tests):**
- `tests/test_smm_brief.py` — assert new `ModelRowConfig` defaults (Task 1).
- `tests/test_smm_compose_state.py` — caption_y formula assertion (Task 2).
- `tests/test_smm_compositor_graph.py` — `FilterInputs.sfx_idxs` validation, SFX argv tests (Tasks 4, 6, 7).
- `tests/test_smm_render_pipeline.py` — recolor_fn injection contract (Task 8).

---

## Task 1: Bump ModelRowConfig defaults to spec values

**Files:**
- Modify: `src/smm/brief.py:71-75` (ModelRowConfig dataclass)
- Modify: `tests/fixtures/smm/sample_brief.yaml` (drop explicit model_row block)
- Test: `tests/test_smm_brief.py` (add defaults assertion)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_smm_brief.py`:

```python
def test_model_row_config_defaults_match_spec():
    """v1 of sub-spec 06: bigger model row (slot_w=460, slot_h=700, overlap=0.35, y_offset=60)."""
    cfg = ModelRowConfig()
    assert cfg.slot_w == 460
    assert cfg.slot_h == 700
    assert cfg.overlap == 0.35
    assert cfg.y_offset == 60
```

- [ ] **Step 2: Run test to verify it fails**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_brief.py::test_model_row_config_defaults_match_spec -v
```

Expected: FAIL — current defaults are `360/540/0.28/20`.

- [ ] **Step 3: Bump defaults in `src/smm/brief.py`**

Replace:

```python
@dataclass
class ModelRowConfig:
    slot_w: int = 360
    slot_h: int = 540
    overlap: float = 0.28
    y_offset: int = 20
```

with:

```python
@dataclass
class ModelRowConfig:
    slot_w: int = 460
    slot_h: int = 700
    overlap: float = 0.35
    y_offset: int = 60
```

- [ ] **Step 4: Drop explicit model_row block from fixture brief**

Edit `tests/fixtures/smm/sample_brief.yaml`. Replace:

```yaml
compositor:
  model_row: { slot_w: 360, slot_h: 540, overlap: 0.28, y_offset: 20 }
  transitions: { default: alpha_fade, segment_boundary: alpha_fade }
  sfx: { enabled: false, volume_db: -10 }
```

with:

```yaml
compositor:
  transitions: { default: alpha_fade, segment_boundary: alpha_fade }
  sfx: { enabled: false, volume_db: -10 }
```

(The `model_row` block is omitted so dataclass defaults flow through. This also exercises the default-flow path in `_brief_from_dict`.)

- [ ] **Step 5: Verify all tests still pass**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_brief.py tests/test_smm_compositor_graph.py tests/test_smm_compose_state.py -q
```

Expected: PASS. The snapshot tests in `test_smm_compositor_graph.py` are unaffected because `model_row` doesn't appear in the filter graph or argv (it only affects PNG content via `render_front_state`).

- [ ] **Step 6: Run full SMM suite**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_*.py -q 2>&1 | tail -3
```

Expected: 336 passed, 4 skipped (one new test added).

- [ ] **Step 7: Commit**

```bash
git add src/smm/brief.py tests/test_smm_brief.py tests/fixtures/smm/sample_brief.yaml
git commit -m "$(cat <<'EOF'
feat(smm-compositor): bump ModelRowConfig defaults to spec sizing

R3: 360/540/0.28/20 (POC) → 460/700/0.35/60 (spec). Drop explicit
model_row block from sample_brief fixture so dataclass defaults flow.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Derive caption_y from model_row config in render_pipeline

The bigger model row pushes the row top from `y=1360` (POC: `1920-540-20`) up to `y=1160` (spec: `1920-700-60`), a ~200 px climb. The caption (currently hardcoded at `caption_y=920`) needs to follow so it doesn't collide with the row. Spec rule: `caption_y = canvas_h - slot_h - y_offset - 220`.

For the new defaults that's `1920 - 700 - 60 - 220 = 940`. For POC defaults that would be `1920 - 540 - 20 - 220 = 1140` — but legacy_rng users no longer get POC pixel-byte-equivalence (the dataclass defaults moved). The caption_y derivation is universal.

**Files:**
- Modify: `src/smm/render_pipeline.py:115-124` (the `render_front_state` call site)
- Modify: `src/smm/overlays/compose_state.py:142-179` (`render_front_state` — document the rule in docstring)
- Test: `tests/test_smm_compose_state.py` (assert the rule)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_smm_compose_state.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compose_state.py::test_render_pipeline_caption_y_formula -v
```

Expected: FAIL — `_caption_y_for_row` does not exist.

- [ ] **Step 3: Add `_caption_y_for_row` helper in render_pipeline.py**

Add at module level after the `_stable_seed` definition (around line 43):

```python
def _caption_y_for_row(*, canvas_h: int, slot_h: int, y_offset: int) -> int:
    """Spec-06 caption_y rule: caption sits 220 px above the model row top.

    Formula: max(0, canvas_h - slot_h - y_offset - 220).
    """
    return max(0, canvas_h - slot_h - y_offset - 220)
```

- [ ] **Step 4: Wire the helper into the render_front_state call**

In `src/smm/render_pipeline.py`, locate the block:

```python
            render_front_state(
                spec, cutouts=seg_models, palette=palette,
                canvas_size=(CANVAS_W, CANVAS_H),
                slot_w=brief.compositor.model_row.slot_w,
                slot_h=brief.compositor.model_row.slot_h,
                overlap=brief.compositor.model_row.overlap,
                y_offset=brief.compositor.model_row.y_offset,
                cta_title=cta_title,
                cta_subtitle=cta_subtitle,
            ).save(front_p)
```

Replace with:

```python
            render_front_state(
                spec, cutouts=seg_models, palette=palette,
                canvas_size=(CANVAS_W, CANVAS_H),
                slot_w=brief.compositor.model_row.slot_w,
                slot_h=brief.compositor.model_row.slot_h,
                overlap=brief.compositor.model_row.overlap,
                y_offset=brief.compositor.model_row.y_offset,
                caption_y=_caption_y_for_row(
                    canvas_h=CANVAS_H,
                    slot_h=brief.compositor.model_row.slot_h,
                    y_offset=brief.compositor.model_row.y_offset,
                ),
                cta_title=cta_title,
                cta_subtitle=cta_subtitle,
            ).save(front_p)
```

- [ ] **Step 5: Document the rule in render_front_state docstring**

In `src/smm/overlays/compose_state.py`, update the `render_front_state` docstring. Replace:

```python
    """Front-layer overlay (caption + model row OR CTA for outro)."""
```

with:

```python
    """Front-layer overlay (caption + model row OR CTA for outro).

    `caption_y` defaults to 920 for direct callers / backward compatibility.
    The render pipeline derives it from `canvas_h - slot_h - y_offset - 220`
    so the caption always sits 220 px above the model row top — see
    `smm.render_pipeline._caption_y_for_row`.
    """
```

- [ ] **Step 6: Run tests to verify pass**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compose_state.py tests/test_smm_render_pipeline.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/smm/render_pipeline.py src/smm/overlays/compose_state.py tests/test_smm_compose_state.py
git commit -m "$(cat <<'EOF'
feat(smm-compositor): derive caption_y from model_row config

Bigger model row (R3) pushed the row top up by ~200 px; caption_y
must follow. New rule: max(0, canvas_h - slot_h - y_offset - 220).
Direct callers of render_front_state still get the old 920 default.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: SFX library enumeration + sample picker

The SFX module is pure Python — no ffmpeg, no PIL. It enumerates `assets/smm/sfx/whoosh_*.mp3`, returns a deterministic per-boundary sample, and raises if the library is missing or empty.

**Files:**
- Modify: `src/smm/paths.py` (add `SFX_DIR` constant)
- Create: `src/smm/compositor/sfx.py`
- Create: `tests/test_smm_compositor_sfx.py`

- [ ] **Step 1: Add SFX_DIR constant**

Append to `src/smm/paths.py`:

```python
SFX_DIR = ASSETS / "smm" / "sfx"
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_smm_compositor_sfx.py`:

```python
"""Unit tests for src/smm/compositor/sfx.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from smm.compositor.sfx import (
    SfxLibraryError, list_sfx_library, pick_sample_for_boundary,
)


def _make_library(tmp_path: Path, names: list[str]) -> Path:
    sfx_dir = tmp_path / "sfx"
    sfx_dir.mkdir()
    for n in names:
        (sfx_dir / n).write_bytes(b"")  # empty placeholder; ffmpeg never opens here
    return sfx_dir


def test_list_sfx_library_returns_sorted_mp3s(tmp_path):
    sfx_dir = _make_library(tmp_path, ["whoosh_3.mp3", "whoosh_1.mp3", "whoosh_2.mp3"])
    paths = list_sfx_library(sfx_dir)
    assert [p.name for p in paths] == ["whoosh_1.mp3", "whoosh_2.mp3", "whoosh_3.mp3"]


def test_list_sfx_library_skips_non_whoosh_files(tmp_path):
    sfx_dir = _make_library(tmp_path, ["whoosh_a.mp3", "other.mp3", "README.md"])
    paths = list_sfx_library(sfx_dir)
    assert [p.name for p in paths] == ["whoosh_a.mp3"]


def test_list_sfx_library_missing_directory_raises(tmp_path):
    with pytest.raises(SfxLibraryError, match="does not exist"):
        list_sfx_library(tmp_path / "missing")


def test_list_sfx_library_empty_directory_raises(tmp_path):
    sfx_dir = tmp_path / "empty_sfx"
    sfx_dir.mkdir()
    with pytest.raises(SfxLibraryError, match="no whoosh_"):
        list_sfx_library(sfx_dir)


def test_pick_sample_for_boundary_cycles_modulo(tmp_path):
    sfx_dir = _make_library(tmp_path, ["whoosh_a.mp3", "whoosh_b.mp3", "whoosh_c.mp3"])
    library = list_sfx_library(sfx_dir)
    assert pick_sample_for_boundary(library, 0).name == "whoosh_a.mp3"
    assert pick_sample_for_boundary(library, 1).name == "whoosh_b.mp3"
    assert pick_sample_for_boundary(library, 2).name == "whoosh_c.mp3"
    assert pick_sample_for_boundary(library, 3).name == "whoosh_a.mp3"   # wraps
    assert pick_sample_for_boundary(library, 7).name == "whoosh_b.mp3"


def test_pick_sample_for_boundary_empty_library_raises(tmp_path):
    with pytest.raises(SfxLibraryError, match="empty"):
        pick_sample_for_boundary([], 0)


def test_pick_sample_for_boundary_negative_index_raises(tmp_path):
    sfx_dir = _make_library(tmp_path, ["whoosh_a.mp3"])
    library = list_sfx_library(sfx_dir)
    with pytest.raises(ValueError, match="non-negative"):
        pick_sample_for_boundary(library, -1)
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compositor_sfx.py -v
```

Expected: All FAIL with `ModuleNotFoundError: smm.compositor.sfx`.

- [ ] **Step 4: Implement sfx.py**

Create `src/smm/compositor/sfx.py`:

```python
"""SFX library helpers for the compositor.

Enumerates `assets/smm/sfx/whoosh_*.mp3` and assigns one sample per
state-boundary deterministically (boundary_index % library_size).

Library files are only opened by ffmpeg downstream — these helpers just
list and return paths.
"""
from __future__ import annotations

from pathlib import Path


class SfxLibraryError(RuntimeError):
    """Raised when the SFX library is missing, empty, or unreadable."""


def list_sfx_library(sfx_dir: Path) -> list[Path]:
    """Return sorted `whoosh_*.mp3` files under `sfx_dir`.

    Raises:
        SfxLibraryError: directory does not exist, or contains no whoosh_*.mp3.
    """
    if not sfx_dir.is_dir():
        raise SfxLibraryError(f"SFX library directory does not exist: {sfx_dir}")
    matched = sorted(p for p in sfx_dir.glob("whoosh_*.mp3") if p.is_file())
    if not matched:
        raise SfxLibraryError(
            f"SFX library at {sfx_dir} contains no whoosh_*.mp3 files; "
            f"add samples or set brief.compositor.sfx.enabled=False"
        )
    return matched


def pick_sample_for_boundary(library: list[Path], boundary_idx: int) -> Path:
    """Pick library[boundary_idx % len(library)].

    Raises:
        SfxLibraryError: library is empty.
        ValueError: boundary_idx is negative.
    """
    if not library:
        raise SfxLibraryError("cannot pick from empty SFX library")
    if boundary_idx < 0:
        raise ValueError(f"boundary_idx must be non-negative; got {boundary_idx}")
    return library[boundary_idx % len(library)]
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compositor_sfx.py -v
```

Expected: 7 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/smm/paths.py src/smm/compositor/sfx.py tests/test_smm_compositor_sfx.py
git commit -m "$(cat <<'EOF'
feat(smm-compositor): SFX library helpers

list_sfx_library + pick_sample_for_boundary in new
src/smm/compositor/sfx.py. SFX_DIR constant in paths.py.
Hard-fails on missing or empty library; deterministic
boundary_idx % len(library) sample picker.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Extend FilterInputs with sfx_idxs + add CompositorError

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py` (FilterInputs dataclass + new exception)
- Test: `tests/test_smm_compositor_graph.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_compositor_graph.py`:

```python
def test_filter_inputs_sfx_idxs_default_empty():
    fi = FilterInputs(bg_idx=0, speaker_idx=1,
                      back_idxs=(2, 3), front_idxs=(4, 5))
    assert fi.sfx_idxs == ()


def test_filter_inputs_accepts_sfx_idxs():
    fi = FilterInputs(bg_idx=0, speaker_idx=1,
                      back_idxs=(2, 3), front_idxs=(4, 5),
                      sfx_idxs=(6, 7))
    assert fi.sfx_idxs == (6, 7)


def test_filter_inputs_rejects_sfx_idx_collision_with_bg():
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(bg_idx=0, speaker_idx=1,
                     back_idxs=(2, 3), front_idxs=(4, 5),
                     sfx_idxs=(0,))   # collides with bg


def test_filter_inputs_rejects_negative_sfx_idx():
    with pytest.raises(ValueError, match="non-negative"):
        FilterInputs(bg_idx=0, speaker_idx=1,
                     back_idxs=(2, 3), front_idxs=(4, 5),
                     sfx_idxs=(-1,))


def test_compositor_error_is_runtime_error():
    from smm.compositor.ffmpeg_graph import CompositorError
    assert issubclass(CompositorError, RuntimeError)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compositor_graph.py -v -k "sfx_idxs or compositor_error"
```

Expected: FAIL — `sfx_idxs` field and `CompositorError` don't exist.

- [ ] **Step 3: Add CompositorError + extend FilterInputs**

In `src/smm/compositor/ffmpeg_graph.py`, after the imports add:

```python
class CompositorError(RuntimeError):
    """Raised by compose() on configuration / library failures."""
```

Modify the FilterInputs dataclass. Replace:

```python
@dataclass(frozen=True)
class FilterInputs:
    """Maps ffmpeg `-i` positions to filter-graph stream tags.

    All indices are 0-based ffmpeg input positions, matching the order
    the corresponding `-i` flags appear in the argv produced by
    `build_compose_argv`.
    """
    bg_idx: int                    # clean source video (used for blurred bg + audio)
    speaker_idx: int               # matted speaker MOV (RGBA)
    back_idxs: tuple[int, ...]     # back-overlay PNGs, one per state
    front_idxs: tuple[int, ...]    # front-overlay PNGs, one per state

    def __post_init__(self) -> None:
        # All indices must be non-negative ints
        all_idxs = (self.bg_idx, self.speaker_idx, *self.back_idxs, *self.front_idxs)
        for idx in all_idxs:
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise TypeError(
                    f"FilterInputs indices must be int (not bool); got {idx!r}"
                )
            if idx < 0:
                raise ValueError(
                    f"FilterInputs indices must be non-negative; got {idx}"
                )
        # No duplicates — every -i position is consumed by exactly one stream tag
        if len(set(all_idxs)) != len(all_idxs):
            raise ValueError(
                f"FilterInputs contains duplicate input indices: {all_idxs!r}"
            )
```

with:

```python
@dataclass(frozen=True)
class FilterInputs:
    """Maps ffmpeg `-i` positions to filter-graph stream tags.

    All indices are 0-based ffmpeg input positions, matching the order
    the corresponding `-i` flags appear in the argv produced by
    `build_compose_argv`.
    """
    bg_idx: int                    # clean source video (used for blurred bg + audio)
    speaker_idx: int               # matted speaker MOV (RGBA)
    back_idxs: tuple[int, ...]     # back-overlay PNGs, one per state
    front_idxs: tuple[int, ...]    # front-overlay PNGs, one per state
    sfx_idxs: tuple[int, ...] = ()  # whoosh samples, one per state-boundary; empty = SFX off

    def __post_init__(self) -> None:
        # All indices must be non-negative ints
        all_idxs = (
            self.bg_idx, self.speaker_idx,
            *self.back_idxs, *self.front_idxs, *self.sfx_idxs,
        )
        for idx in all_idxs:
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise TypeError(
                    f"FilterInputs indices must be int (not bool); got {idx!r}"
                )
            if idx < 0:
                raise ValueError(
                    f"FilterInputs indices must be non-negative; got {idx}"
                )
        # No duplicates — every -i position is consumed by exactly one stream tag
        if len(set(all_idxs)) != len(all_idxs):
            raise ValueError(
                f"FilterInputs contains duplicate input indices: {all_idxs!r}"
            )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compositor_graph.py -v
```

Expected: PASS — all existing FilterInputs tests still pass (sfx_idxs defaults to ()), plus 5 new tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "$(cat <<'EOF'
feat(smm-compositor): FilterInputs.sfx_idxs + CompositorError

sfx_idxs defaults to () — backward-compatible. Validation extends
to include sfx_idxs in the no-duplicates / non-negative checks.
CompositorError(RuntimeError) prepares for the SFX library hard-fail.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: build_filter_complex emits SFX audio chain

When `inputs.sfx_idxs` is non-empty, `build_filter_complex` appends an audio chain:

```
[N:a]adelay=B0_ms|B0_ms,volume=-10dB[s0];
[N+1:a]adelay=B1_ms|B1_ms,volume=-10dB[s1];
...
[bg_idx:a:0][s0][s1]...amix=inputs=K+1:dropout_transition=0[aout]
```

where K = len(sfx_idxs), boundary times come from `state_specs` (boundary_i is at `state_specs[i+1].start_s`), and the audio output stream is named `[aout]`. When `sfx_idxs` is empty, no audio nodes are emitted (output stays `[vout]` only; caller maps `bg_idx:a:0` directly).

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py` (build_filter_complex)
- Test: `tests/test_smm_compositor_graph.py`
- Create: `tests/fixtures/smm/expected_filter_complex_sfx.txt`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_compositor_graph.py`:

```python
def test_build_filter_complex_no_sfx_omits_audio_chain():
    """sfx_idxs=() → no [aout], no adelay, no amix nodes."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(
        specs, _default_inputs(len(specs)),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    assert "adelay" not in out
    assert "amix" not in out
    assert "[aout]" not in out


def test_build_filter_complex_with_sfx_emits_audio_chain():
    """sfx_idxs non-empty → adelay + amix + [aout] nodes appear."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        back_idxs=tuple(range(2, 2 + n)),
        front_idxs=tuple(range(2 + n, 2 + 2 * n)),
        sfx_idxs=tuple(range(2 + 2 * n, 2 + 2 * n + (n - 1))),  # one per boundary
    )
    out = build_filter_complex(
        specs, inputs, transition_s=0.4, blur_sigma=24, fps=25,
        sfx_volume_db=-10.0,
    )
    # K=n-1 adelay nodes, n-1 volume nodes, one amix, one [aout]
    assert out.count("adelay=") == n - 1
    assert out.count("volume=-10.0dB") == n - 1
    assert "amix=inputs=" in out
    assert f"amix=inputs={n}:dropout_transition=0[aout]" in out


def test_build_filter_complex_sfx_idxs_count_mismatch_raises():
    """len(sfx_idxs) must equal len(state_specs) - 1 when non-empty."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    bad_inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        back_idxs=tuple(range(2, 2 + n)),
        front_idxs=tuple(range(2 + n, 2 + 2 * n)),
        sfx_idxs=(99,),   # 1 sfx but n-1 == 3 boundaries expected
    )
    with pytest.raises(ValueError, match="sfx_idxs count"):
        build_filter_complex(specs, bad_inputs)


def test_build_filter_complex_sfx_snapshot():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        back_idxs=tuple(range(2, 2 + n)),
        front_idxs=tuple(range(2 + n, 2 + 2 * n)),
        sfx_idxs=tuple(range(2 + 2 * n, 2 + 2 * n + (n - 1))),
    )
    out = build_filter_complex(
        specs, inputs, transition_s=0.4, blur_sigma=24, fps=25,
        sfx_volume_db=-10.0,
    )
    expected = (FIX / "expected_filter_complex_sfx.txt").read_text().strip()
    assert out.strip() == expected, (
        "filter_complex (with SFX) changed. If intentional, regenerate "
        "tests/fixtures/smm/expected_filter_complex_sfx.txt with the new value."
    )
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compositor_graph.py -v -k "sfx"
```

Expected: FAIL — `sfx_volume_db` kwarg unknown; `sfx_idxs` not consumed.

- [ ] **Step 3: Extend build_filter_complex**

In `src/smm/compositor/ffmpeg_graph.py`, modify the signature of `build_filter_complex` to add `sfx_volume_db`:

```python
def build_filter_complex(
    state_specs: list[StateSpec],
    inputs: FilterInputs,
    *,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_volume_db: float = -10.0,
) -> str:
```

After the existing `if len(inputs.back_idxs) != len(state_specs) ...` validation block, add:

```python
    n_states = len(state_specs)
    if inputs.sfx_idxs and len(inputs.sfx_idxs) != n_states - 1:
        raise ValueError(
            f"sfx_idxs count mismatch: {n_states} states expects "
            f"{n_states - 1} boundaries; got {len(inputs.sfx_idxs)}"
        )
```

After the existing front-overlay-chain construction (after the `cur = nxt` loop that produces `[vout]`), but BEFORE `return ";".join(filters)`, append:

```python
    # SFX audio chain — only when sfx_idxs is populated.
    # Boundary i is the transition from state_specs[i] to state_specs[i+1],
    # at time state_specs[i+1].start_s. Each boundary gets one whoosh sample,
    # delayed to the boundary time and volume-adjusted, then amix'd onto bg audio.
    if inputs.sfx_idxs:
        sfx_stream_tags: list[str] = []
        for i, sfx_in_idx in enumerate(inputs.sfx_idxs):
            boundary_time_s = state_specs[i + 1].start_s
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
            f"amix=inputs={len(sfx_stream_tags) + 1}:dropout_transition=0[aout]"
        )
```

- [ ] **Step 4: Generate the snapshot fixture**

Run a one-off Python snippet to generate the expected SFX filter graph (using the fixture brief + 4 states → 3 boundaries):

```bash
PYTHONPATH=src python -c "
from pathlib import Path
from smm.brief import load_brief
from smm.compositor.ffmpeg_graph import FilterInputs, build_filter_complex, brief_to_state_specs
from smm.heygen.srt import parse_srt

FIX = Path('tests/fixtures/smm')
brief = load_brief(FIX / 'sample_brief.yaml')
cues = parse_srt(FIX / 'full_sample.srt')
specs = brief_to_state_specs(brief, cues)
n = len(specs)
inputs = FilterInputs(
    bg_idx=0, speaker_idx=1,
    back_idxs=tuple(range(2, 2 + n)),
    front_idxs=tuple(range(2 + n, 2 + 2 * n)),
    sfx_idxs=tuple(range(2 + 2 * n, 2 + 2 * n + (n - 1))),
)
out = build_filter_complex(specs, inputs, transition_s=0.4, blur_sigma=24, fps=25, sfx_volume_db=-10.0)
(FIX / 'expected_filter_complex_sfx.txt').write_text(out + '\n')
print('OK', len(out), 'chars')
"
```

Open `tests/fixtures/smm/expected_filter_complex_sfx.txt` and inspect: it should contain the existing `[vout]` chain followed by 3 `adelay=...` nodes for `[10:a]`, `[11:a]`, `[12:a]` and one `amix=inputs=4:dropout_transition=0[aout]`.

- [ ] **Step 5: Run tests to verify they pass**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compositor_graph.py -v
```

Expected: All PASS (existing + 4 new). The original `test_build_filter_complex_snapshot` is unchanged because the fixture brief has `sfx.enabled=False` and FilterInputs.sfx_idxs is empty by default.

- [ ] **Step 6: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py tests/fixtures/smm/expected_filter_complex_sfx.txt
git commit -m "$(cat <<'EOF'
feat(smm-compositor): SFX audio chain in build_filter_complex

When FilterInputs.sfx_idxs is non-empty: emit one adelay+volume node
per boundary and amix onto the bg audio with output tag [aout].
sfx_volume_db (default -10dB) configurable. Snapshot test against
new expected_filter_complex_sfx.txt fixture.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: build_compose_argv registers SFX inputs and remaps audio output

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py` (build_compose_argv)
- Test: `tests/test_smm_compositor_graph.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_compositor_graph.py`:

```python
def test_build_compose_argv_no_sfx_maps_bg_audio_directly():
    """sfx_paths=None → -map 0:a:0 (existing behavior preserved)."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    back = [Path(f"/tmp/back_{i}.png") for i in range(len(specs))]
    front = [Path(f"/tmp/front_{i}.png") for i in range(len(specs))]
    cmd, inputs = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        back_overlays=back, front_overlays=front,
        out=Path("/tmp/o.mp4"),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    assert "0:a:0" in cmd
    assert "[aout]" not in cmd
    assert inputs.sfx_idxs == ()


def test_build_compose_argv_with_sfx_registers_inputs_and_remaps_audio():
    """sfx_paths=[...] → registers N-1 -i positions, sets -map [aout]."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    back = [Path(f"/tmp/back_{i}.png") for i in range(n)]
    front = [Path(f"/tmp/front_{i}.png") for i in range(n)]
    sfx_paths = [Path(f"/tmp/whoosh_{i}.mp3") for i in range(n - 1)]
    cmd, inputs = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        back_overlays=back, front_overlays=front,
        sfx_paths=sfx_paths, sfx_volume_db=-10.0,
        out=Path("/tmp/o.mp4"),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    # sfx inputs registered after front overlays
    assert inputs.sfx_idxs == tuple(range(2 + 2 * n, 2 + 2 * n + (n - 1)))
    # -i appears for each whoosh
    for p in sfx_paths:
        assert str(p) in cmd
    # Audio remapped
    assert "[aout]" in cmd
    assert "0:a:0" not in cmd


def test_build_compose_argv_sfx_count_mismatch_raises():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    back = [Path(f"/tmp/back_{i}.png") for i in range(n)]
    front = [Path(f"/tmp/front_{i}.png") for i in range(n)]
    with pytest.raises(ValueError, match="sfx_paths count"):
        build_compose_argv(
            brief=brief, state_specs=specs,
            matted_speaker=Path("/tmp/m.mov"),
            back_overlays=back, front_overlays=front,
            sfx_paths=[Path("/tmp/whoosh.mp3")],   # 1 vs expected n-1
            out=Path("/tmp/o.mp4"),
        )
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compositor_graph.py -v -k "sfx" 2>&1 | tail -20
```

Expected: 3 new tests FAIL — `sfx_paths` kwarg unknown.

- [ ] **Step 3: Extend build_compose_argv**

In `src/smm/compositor/ffmpeg_graph.py`, modify `build_compose_argv` signature:

```python
def build_compose_argv(
    *,
    brief: Brief,
    state_specs: list[StateSpec],
    matted_speaker: Path,
    back_overlays: list[Path],
    front_overlays: list[Path],
    out: Path,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_paths: list[Path] | None = None,
    sfx_volume_db: float = -10.0,
) -> tuple[list[str], FilterInputs]:
```

After the existing `if len(back_overlays) != len(state_specs) ...` validation block, add:

```python
    sfx_paths = list(sfx_paths) if sfx_paths is not None else []
    if sfx_paths and len(sfx_paths) != len(state_specs) - 1:
        raise ValueError(
            f"sfx_paths count mismatch: {len(state_specs)} states expects "
            f"{len(state_specs) - 1} boundaries; got {len(sfx_paths)}"
        )
```

After the front-overlay registration loop (the one that builds `front_idxs`), add:

```python
    sfx_idxs: list[int] = []
    for p in sfx_paths:
        args += ["-i", str(p)]
        sfx_idxs.append(next_idx)
        next_idx += 1
```

Update the `FilterInputs` construction:

```python
    inputs = FilterInputs(
        bg_idx=bg_idx, speaker_idx=speaker_idx,
        back_idxs=tuple(back_idxs), front_idxs=tuple(front_idxs),
        sfx_idxs=tuple(sfx_idxs),
    )
```

Pass `sfx_volume_db` to build_filter_complex:

```python
    fc = build_filter_complex(
        state_specs, inputs,
        transition_s=transition_s, blur_sigma=blur_sigma, fps=fps,
        sfx_volume_db=sfx_volume_db,
    )
```

Replace the audio map. Find:

```python
        "-map", "[vout]", "-map", f"{bg_idx}:a:0",
```

with:

```python
        "-map", "[vout]",
        "-map", "[aout]" if sfx_paths else f"{bg_idx}:a:0",
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compositor_graph.py -v
```

Expected: All PASS (existing snapshot tests still pass — fixture brief has `sfx.enabled=False`, so callers don't pass `sfx_paths`).

- [ ] **Step 5: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "$(cat <<'EOF'
feat(smm-compositor): build_compose_argv SFX input + audio remap

When sfx_paths is provided, register one -i per boundary and remap
audio output to [aout]. Default behavior (sfx_paths=None) preserves
the existing -map 0:a:0 chain — backward-compatible.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: compose() reads brief.compositor.sfx and orchestrates SFX

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py` (compose function)
- Test: `tests/test_smm_compositor_graph.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_compositor_graph.py`:

```python
def test_compose_with_sfx_disabled_does_not_call_library(monkeypatch, tmp_path):
    """sfx.enabled=False → list_sfx_library is never called."""
    from smm.brief import SfxConfig
    import smm.compositor.ffmpeg_graph as fg

    brief = load_brief(FIX / "sample_brief.yaml")
    brief.compositor.sfx = SfxConfig(enabled=False, volume_db=-10.0)
    cues = parse_srt(FIX / "full_sample.srt")

    library_calls = []
    monkeypatch.setattr(
        "smm.compositor.sfx.list_sfx_library",
        lambda d: library_calls.append(d) or [],
    )
    monkeypatch.setattr(fg, "subprocess", _FakeSubprocess())

    fg.compose(
        brief=brief, srt_cues=cues,
        matted_speaker=tmp_path / "m.mov",
        back_overlays=[tmp_path / f"back_{i}.png" for i in range(4)],
        front_overlays=[tmp_path / f"front_{i}.png" for i in range(4)],
        out=tmp_path / "o.mp4",
    )
    assert library_calls == []


def test_compose_with_sfx_enabled_calls_library_and_picks_per_boundary(
    monkeypatch, tmp_path,
):
    """sfx.enabled=True → list_sfx_library called, pick_sample_for_boundary called per boundary."""
    from smm.brief import SfxConfig
    import smm.compositor.ffmpeg_graph as fg

    brief = load_brief(FIX / "sample_brief.yaml")
    brief.compositor.sfx = SfxConfig(enabled=True, volume_db=-10.0)
    cues = parse_srt(FIX / "full_sample.srt")

    fake_library = [tmp_path / "whoosh_1.mp3", tmp_path / "whoosh_2.mp3"]
    monkeypatch.setattr("smm.compositor.sfx.list_sfx_library", lambda d: fake_library)
    captured_argv = []

    class _Captured:
        def run(self, cmd, check):
            captured_argv.append(cmd)
            class _R: returncode = 0
            return _R()

    monkeypatch.setattr(fg, "subprocess", _Captured())

    fg.compose(
        brief=brief, srt_cues=cues,
        matted_speaker=tmp_path / "m.mov",
        back_overlays=[tmp_path / f"back_{i}.png" for i in range(4)],
        front_overlays=[tmp_path / f"front_{i}.png" for i in range(4)],
        out=tmp_path / "o.mp4",
    )
    assert captured_argv, "compose did not invoke ffmpeg"
    cmd = captured_argv[0]
    # 4 states → 3 boundaries → with 2-sample library: pick(0)=whoosh_1,
    # pick(1)=whoosh_2, pick(2)=whoosh_1 (cycled). So whoosh_1 appears twice
    # in the argv (-i flag), whoosh_2 once.
    assert cmd.count(str(fake_library[0])) == 2
    assert cmd.count(str(fake_library[1])) == 1
    # Audio remapped
    assert "[aout]" in cmd


def test_compose_sfx_enabled_empty_library_raises_compositor_error(
    monkeypatch, tmp_path,
):
    """sfx.enabled=True but library empty → CompositorError, no ffmpeg invocation."""
    from smm.brief import SfxConfig
    from smm.compositor.ffmpeg_graph import CompositorError
    from smm.compositor.sfx import SfxLibraryError
    import smm.compositor.ffmpeg_graph as fg

    brief = load_brief(FIX / "sample_brief.yaml")
    brief.compositor.sfx = SfxConfig(enabled=True, volume_db=-10.0)
    cues = parse_srt(FIX / "full_sample.srt")

    def _raise(d):
        raise SfxLibraryError(f"no whoosh_*.mp3 files in {d}")

    monkeypatch.setattr("smm.compositor.sfx.list_sfx_library", _raise)
    fake_subproc = _FakeSubprocess()
    monkeypatch.setattr(fg, "subprocess", fake_subproc)

    with pytest.raises(CompositorError, match="SFX"):
        fg.compose(
            brief=brief, srt_cues=cues,
            matted_speaker=tmp_path / "m.mov",
            back_overlays=[tmp_path / f"back_{i}.png" for i in range(4)],
            front_overlays=[tmp_path / f"front_{i}.png" for i in range(4)],
            out=tmp_path / "o.mp4",
        )
    assert fake_subproc.calls == [], "ffmpeg invoked despite SFX failure"
```

Add the `_FakeSubprocess` helper near the top of the file (after the existing `_default_inputs` helper):

```python
class _FakeSubprocess:
    """Captures subprocess.run calls without actually invoking ffmpeg."""
    def __init__(self):
        self.calls = []
    def run(self, cmd, check):
        self.calls.append(cmd)
        class _R: returncode = 0
        return _R()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compositor_graph.py -v -k "test_compose"
```

Expected: 3 new tests FAIL — compose() does not call list_sfx_library and does not raise CompositorError.

- [ ] **Step 3: Wire SFX into compose()**

In `src/smm/compositor/ffmpeg_graph.py`, add the import at the top (after the existing imports):

```python
from smm.compositor import sfx as _sfx_module
from smm.paths import SFX_DIR
```

Modify the `compose` function. Replace:

```python
def compose(
    *,
    brief: Brief,
    srt_cues: list[SrtCue],
    matted_speaker: Path,
    back_overlays: list[Path],
    front_overlays: list[Path],
    out: Path,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
) -> Path:
    """Run the ffmpeg compositor for a Brief + pre-rendered overlay PNGs.

    ``back_overlays[i]`` and ``front_overlays[i]`` correspond to state i in
    ``brief_to_state_specs(brief, srt_cues)``.
    """
    state_specs = brief_to_state_specs(brief, srt_cues)
    cmd, _ = build_compose_argv(
        brief=brief, state_specs=state_specs,
        matted_speaker=matted_speaker,
        back_overlays=back_overlays, front_overlays=front_overlays,
        out=out, transition_s=transition_s, blur_sigma=blur_sigma, fps=fps,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return out
```

with:

```python
def compose(
    *,
    brief: Brief,
    srt_cues: list[SrtCue],
    matted_speaker: Path,
    back_overlays: list[Path],
    front_overlays: list[Path],
    out: Path,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_dir: Path | None = None,
) -> Path:
    """Run the ffmpeg compositor for a Brief + pre-rendered overlay PNGs.

    ``back_overlays[i]`` and ``front_overlays[i]`` correspond to state i in
    ``brief_to_state_specs(brief, srt_cues)``.

    When ``brief.compositor.sfx.enabled``: enumerate whoosh samples from
    ``sfx_dir`` (default: ``SFX_DIR``) and mix one per state-boundary. Hard-fails
    with ``CompositorError`` if the library is missing or empty.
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
        back_overlays=back_overlays, front_overlays=front_overlays,
        sfx_paths=sfx_paths,
        sfx_volume_db=brief.compositor.sfx.volume_db,
        out=out, transition_s=transition_s, blur_sigma=blur_sigma, fps=fps,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_compositor_graph.py tests/test_smm_compositor_sfx.py -q
```

Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "$(cat <<'EOF'
feat(smm-compositor): wire brief.compositor.sfx through compose()

When sfx.enabled=True: enumerate library via smm.compositor.sfx,
pick one sample per boundary, pass through to build_compose_argv.
Hard-fails with CompositorError if library missing/empty (no silent
fallback). sfx.enabled=False preserves existing audio-passthrough.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: Recolor wiring in render_brief

Replace the `per_state_rng.sample(cutouts, k=4)` random selection with a call to `recolor_for_segment` (via injected `recolor_fn`). Preserve the legacy_rng path unchanged.

**Files:**
- Modify: `src/smm/render_pipeline.py` (render_brief)
- Test: `tests/test_smm_render_pipeline.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_render_pipeline.py`:

```python
def test_render_brief_calls_recolor_fn_for_each_non_outro_state(
    monkeypatch, tmp_path,
):
    """Default path: recolor_fn is called for each non-outro state with (base, contrast, 4)."""
    import smm.render_pipeline as rp

    captured_calls = []
    captured_cutouts = []

    def stub_recolor(base, contrast, n):
        captured_calls.append((base, contrast, n))
        return [Path(f"recolored_{base}_{contrast}_{i}.png") for i in range(n)]

    def stub_render_back(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    def stub_render_front(spec, *, cutouts, **kwargs):
        captured_cutouts.append(list(cutouts))
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    # Redirect OVERLAYS_DIR so .save() in render_brief writes to tmp_path
    # instead of polluting the real assets/smm/combo_overlays/.
    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_back_state", stub_render_back)
    monkeypatch.setattr(rp, "render_front_state", stub_render_front)
    # Force rebuild_overlays so render_front_state actually runs
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    rp.render_brief(
        FIX, tmp_path / "out.mp4",
        rebuild_overlays=True,
        recolor_fn=stub_recolor,
    )
    # Sample brief: 2 segments × 2 halves = 4 non-outro states
    assert len(captured_calls) == 4
    assert captured_calls[0] == ("red", "black", 4)
    assert captured_calls[1] == ("red", "cream", 4)
    assert captured_calls[2] == ("pink", "white", 4)
    assert captured_calls[3] == ("pink", "navy", 4)
    # render_front_state received the recolored paths, not the random pool
    for cuts in captured_cutouts:
        assert all("recolored_" in p.name for p in cuts)
        assert len(cuts) == 4


def test_render_brief_legacy_rng_path_does_not_call_recolor_fn(
    monkeypatch, tmp_path,
):
    """legacy_rng=True keeps the random-pool path; recolor_fn must not be called."""
    import smm.render_pipeline as rp

    recolor_calls = []

    def stub_recolor(base, contrast, n):
        recolor_calls.append((base, contrast, n))
        return []

    def stub_render_back(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    def stub_render_front(spec, *, cutouts, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_back_state", stub_render_back)
    monkeypatch.setattr(rp, "render_front_state", stub_render_front)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    rp.render_brief(
        FIX, tmp_path / "out.mp4",
        rebuild_overlays=True,
        legacy_rng=True,
        recolor_fn=stub_recolor,
    )
    assert recolor_calls == []


def test_render_brief_outro_state_skips_recolor_fn(monkeypatch, tmp_path):
    """Outro state passes empty cutouts list, recolor_fn not called for outro."""
    import smm.render_pipeline as rp

    captured_calls = []
    captured_cutouts_per_kind = []

    def stub_recolor(base, contrast, n):
        captured_calls.append((base, contrast, n))
        return [Path(f"r_{base}_{contrast}_{i}.png") for i in range(n)]

    def stub_render_back(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    def stub_render_front(spec, *, cutouts, **kwargs):
        captured_cutouts_per_kind.append((spec.kind, list(cutouts)))
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_back_state", stub_render_back)
    monkeypatch.setattr(rp, "render_front_state", stub_render_front)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    # Build brief with outro
    src = FIX.read_text() + (
        "\noutro:\n  cue_range: [3, 3]\n  text: hi\n  cta_subtitle: bye\n"
    )
    brief_path = tmp_path / "with_outro.yaml"
    brief_path.write_text(src)

    rp.render_brief(
        brief_path, tmp_path / "out.mp4",
        rebuild_overlays=True, recolor_fn=stub_recolor,
    )
    # 4 non-outro states + 1 outro = 5 calls to render_front_state
    kinds = [k for k, _ in captured_cutouts_per_kind]
    assert kinds == ["halfA", "halfB", "halfA", "halfB", "outro"]
    # Outro got empty cutouts
    outro_cutouts = next(c for k, c in captured_cutouts_per_kind if k == "outro")
    assert outro_cutouts == []
    # Recolor only called 4× (not for outro)
    assert len(captured_calls) == 4
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_render_pipeline.py -v -k "recolor or legacy_rng or outro"
```

Expected: 3 new tests FAIL — `recolor_fn` kwarg unknown.

- [ ] **Step 3: Wire recolor_fn into render_brief**

In `src/smm/render_pipeline.py`, add the import at the top (after `from smm.source_prep.matte import matte_speaker`):

```python
from typing import Callable

from smm.recolor import recolor_for_segment

RecolorFn = Callable[[str, str, int], list[Path]]
"""Type alias: (base, contrast, n) → list of recolored cutout PNG paths.

Production default: ``smm.recolor.recolor_for_segment``. Tests inject a stub
returning fixture paths so render_brief unit tests don't hit Gemini or RVM.
"""
```

Modify the `render_brief` signature. Replace:

```python
def render_brief(
    brief_path: Path,
    out_path: Path,
    *,
    rebuild_matte: bool = False,
    rebuild_overlays: bool = False,
    legacy_rng: bool = False,
) -> Path:
```

with:

```python
def render_brief(
    brief_path: Path,
    out_path: Path,
    *,
    rebuild_matte: bool = False,
    rebuild_overlays: bool = False,
    legacy_rng: bool = False,
    recolor_fn: RecolorFn | None = None,
) -> Path:
```

Update the docstring's `Raises:` block to add:

```python
        RecolorError: recolor_fn (default: recolor_for_segment) raised — see
            smm.recolor for the failure surface (Gemini / RVM / pool size).
```

After the `legacy_rng_state: random.Random | None = ...` line, add:

```python
    active_recolor_fn: RecolorFn = recolor_fn if recolor_fn is not None else recolor_for_segment
```

Find the inner block (the cutout selection):

```python
            if spec.kind == "outro":
                seg_models = []
            elif legacy_rng_state is not None:
                seg_models = legacy_rng_state.sample(cutouts, k=4)
            else:
                per_state_rng = random.Random(_stable_seed(spec, len(cutouts)))
                seg_models = per_state_rng.sample(cutouts, k=4)
```

Replace with:

```python
            if spec.kind == "outro":
                seg_models = []
            elif legacy_rng_state is not None:
                seg_models = legacy_rng_state.sample(cutouts, k=4)
            else:
                seg_models = active_recolor_fn(spec.base, spec.contrast, 4)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_render_pipeline.py -v
```

Expected: All PASS (3 new + existing 5).

- [ ] **Step 5: Run full SMM suite**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_*.py -q 2>&1 | tail -3
```

Expected: ~362 passed, 4 skipped (335 baseline + 27 new tests: 1 from Task 1 + 1 from Task 2 + 7 from Task 3 + 5 from Task 4 + 4 from Task 5 + 3 from Task 6 + 3 from Task 7 + 3 from Task 8; verify the count matches what you actually added).

- [ ] **Step 6: Commit**

```bash
git add src/smm/render_pipeline.py tests/test_smm_render_pipeline.py
git commit -m "$(cat <<'EOF'
feat(smm-compositor): wire recolor_for_segment into render_brief

Replace random-pool cutout selection with recolor_for_segment(base,
contrast, 4) per non-outro state. recolor_fn parameter is injectable
for tests. legacy_rng path preserved unchanged. smm render CLI now
produces color-matched cutouts.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: Spec doc updates

**Files:**
- Modify: `src/smm/specs/00-architecture.md` (sub-spec 06 status row)
- Modify: `src/smm/specs/06-compositor.md` (v1 scope section)

- [ ] **Step 1: Update 00-architecture.md sub-spec index row**

In `src/smm/specs/00-architecture.md`, locate the row for sub-spec 6:

```markdown
| 6 | Compositor (port + extend with R3/R5) | `06-compositor.md` | port implemented via bootstrap (`9325d3a`); R3/R5 extensions not started |
```

Replace with (using the actual final SHA of the merge commit when this lands; for the plan, use `<MERGE_SHA>` placeholder that the implementer replaces post-merge):

```markdown
| 6 | Compositor (port + extend with R3/R5) | `06-compositor.md` | port implemented via bootstrap (`9325d3a`); v1 (R3 + SFX + recolor wiring) implemented 2026-05-05 (`<MERGE_SHA>`) |
```

Note: this row is updated after the `--no-ff` merge. The implementer / final reviewer replaces `<MERGE_SHA>` with the actual merge commit SHA in a follow-up commit on main.

- [ ] **Step 2: Update 06-compositor.md status + add v1 scope section**

In `src/smm/specs/06-compositor.md`, replace the metadata block at the top:

```markdown
# Sub-spec 06 — Compositor (port + R3/R5 extensions)

**Parent:** `00-architecture.md`
**Module:** `src/smm/compositor/ffmpeg_graph.py`
**Replaces:** `scripts/build_color_combos_ffmpeg.py`
**Roadmap reference:** R3 (bigger model row), R5 (transitions + SFX).
```

with:

```markdown
# Sub-spec 06 — Compositor (port + R3/R5 extensions)

**Parent:** `00-architecture.md`
**Module:** `src/smm/compositor/ffmpeg_graph.py` + `src/smm/compositor/sfx.py`
**Replaces:** `scripts/build_color_combos_ffmpeg.py`
**Roadmap reference:** R3 (bigger model row), R5 (transitions + SFX).
**Status:** v1 implemented 2026-05-05 — see `docs/superpowers/specs/2026-05-05-smm-sub-spec-06-v1-scope.md`. Visual transition variety + light_leak deferred.
```

After the existing "Out of scope" section near the bottom, append:

```markdown

## v1 implementation (2026-05-05)

The v1 scope covers R3 (model row sizing) + SFX (audio mix only) + recolor wiring. Visual transition variety stays deferred. See `docs/superpowers/specs/2026-05-05-smm-sub-spec-06-v1-scope.md` for the brainstorm decisions.

**Landed:**

- **R3:** `ModelRowConfig` defaults bumped to `slot_w=460, slot_h=700, overlap=0.35, y_offset=60`. Caption-Y derives from `canvas_h - slot_h - y_offset - 220` via `smm.render_pipeline._caption_y_for_row`.
- **R5 (SFX only):** `src/smm/compositor/sfx.py` enumerates `assets/smm/sfx/whoosh_*.mp3`, picks one sample per state-boundary deterministically (`boundary_idx % len(library)`), and the ffmpeg filter graph mixes them at the configured volume (default `-10 dB`). Hard-fails with `CompositorError` when `brief.compositor.sfx.enabled=True` but the library is missing/empty.
- **Recolor wiring:** `render_brief` now calls `recolor_for_segment(spec.base, spec.contrast, 4)` per non-outro state (via injectable `recolor_fn`). The `--legacy-rng` flag preserves the old `Random(42).sample(cutouts, k=4)` path but no longer claims POC byte-equivalence (R3 sizing changed pixel layout).

**Deferred (future sub-spec):**

- Visual transition variety (`slide_left`, `zoom_in`, `light_leak` factories).
- Light_leak PNG asset sequence at `assets/smm/sfx/light_leak/*.png`.
- Per-boundary transition override (currently global per reel).
- Variable `slot_count` in the model row.
- Structural cache-key rework (`red__black/01.png` → `red__black__M-<model>__v<prompt_version>/01.png`).
- Audio normalization on the SFX library (assume samples are pre-leveled).
```

- [ ] **Step 3: Verify markdown lints (if any tooling exists)**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_*.py -q 2>&1 | tail -3
```

Expected: PASS (no test changes — this step is just confirming nothing regressed).

- [ ] **Step 4: Commit**

```bash
git add src/smm/specs/00-architecture.md src/smm/specs/06-compositor.md
git commit -m "$(cat <<'EOF'
docs(smm-compositor): mark sub-spec 06 v1 implemented

Status line in 00-architecture.md sub-spec index points at v1
(R3 + SFX + recolor wiring). 06-compositor.md gains a "v1
implementation" section enumerating what landed vs deferred,
with a pointer to the brainstorm scope doc.

The 00-architecture.md row uses <MERGE_SHA> placeholder;
post-merge follow-up commit replaces with actual merge SHA.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Final integration check

Before requesting cross-cutting code review:

- [ ] **Run full SMM suite**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_*.py -q 2>&1 | tail -3
```

Expected: ~362 passed, 4 skipped (count = 335 baseline + 27 new tests; verify exact number).

- [ ] **Ruff check on touched files**

```bash
ruff check src/smm/brief.py src/smm/paths.py src/smm/render_pipeline.py \
  src/smm/compositor/ffmpeg_graph.py src/smm/compositor/sfx.py \
  src/smm/overlays/compose_state.py \
  tests/test_smm_brief.py tests/test_smm_compose_state.py \
  tests/test_smm_compositor_graph.py tests/test_smm_compositor_sfx.py \
  tests/test_smm_render_pipeline.py
```

Expected: All checks passed.

- [ ] **Verify legacy_rng smoke (manual)**

If you have `assets/full_sample.mp4` locally:

```bash
PYTHONPATH=src python -m smm render tests/fixtures/smm/sample_brief.yaml -o /tmp/v1.mp4
```

Expected: render completes, `/tmp/v1.mp4` exists. Recolor path is exercised end-to-end (will spend ~$1 on cold cache for the 4 segments × 4 cutouts = 16 Gemini calls; subsequent runs are free).

If `assets/full_sample.mp4` is missing or you want to skip the cost: the `RUN_SMOKE=1` gate in `tests/integration/test_smm_render_smoke.py` exercises the same path.

- [ ] **Cross-cutting code review**

Dispatch `superpowers:code-reviewer` agent against the branch. Address any issues, then `--no-ff` merge to main.

- [ ] **Post-merge: update 00-architecture.md MERGE_SHA placeholder**

```bash
# After merging smm-compositor into main:
MERGE_SHA=$(git log -1 --format=%h main)
sed -i '' "s/<MERGE_SHA>/$MERGE_SHA/" src/smm/specs/00-architecture.md
git add src/smm/specs/00-architecture.md
git commit -m "docs(smm): record sub-spec 06 v1 merge SHA"
```

- [ ] **Update memory + write session handoff**

After the merge, update `~/.claude/projects/-Users-Dmytro-PycharmProjects-creative-pipeline/memory/project_color_combos_smm.md` and add a new `session_<MERGE_SHA>_handoff.md`. Also add the handoff line to `MEMORY.md`.

- [ ] **(Optional) Post-merge deep tech review**

Dispatch a fresh `superpowers:code-reviewer` agent against the merged state for an independent pass — recommended given the integration scope (SFX filter graph + recolor wiring both touch hot paths). Apply doc-only or low-risk fixups directly on main; defer larger items via a follow-up session handoff.

---

## Self-review notes

Coverage check — every requirement from the v1 scope doc maps to a task:

- R3 model row defaults bump → Task 1
- Caption_y derivation → Task 2
- SFX library helpers → Task 3
- FilterInputs.sfx_idxs → Task 4
- build_filter_complex SFX audio chain → Task 5
- build_compose_argv SFX inputs + audio remap → Task 6
- compose() reads brief.compositor.sfx + hard-fail → Task 7
- Recolor wiring via recolor_fn → Task 8
- Spec doc updates → Task 9

Type consistency — `RecolorFn` defined in render_pipeline.py (Task 8), `SfxLibraryError` in sfx.py (Task 3), `CompositorError` in ffmpeg_graph.py (Task 4). All used names appear in the task that defines them.

Backward-compat — every new parameter has a default that preserves existing behavior:

- `FilterInputs.sfx_idxs = ()` (Task 4)
- `build_filter_complex(..., sfx_volume_db=-10.0)` (Task 5) — only consumed when sfx_idxs non-empty
- `build_compose_argv(..., sfx_paths=None, sfx_volume_db=-10.0)` (Task 6)
- `compose(..., sfx_dir=None)` (Task 7) — only consumed when brief.compositor.sfx.enabled
- `render_brief(..., recolor_fn=None)` (Task 8) — defaults to `recolor_for_segment`

Existing tests (snapshot fixtures, brief schema tests, compose_state tests) continue to pass without modification — only the fixture brief's `model_row` block is dropped (Task 1) and that does not affect filter graph snapshot.
