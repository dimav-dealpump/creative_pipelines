# SMM Outro Template Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace FB7's static-PNG endcard layers with a 2-phase video composition driven by two pre-split ШАБЛОН clips. Phase A (1.5 s): clothes flatlay full-canvas + speaker PiP at 25 % width bottom-right. Phase B (rest of outro, capped at 3.701 s): chroma-keyed quiz card at 22 % width bottom-left + speaker at full natural scale. ШАБЛОН audio dropped; only HeyGen voice-over plays.

**Architecture:** New `OutroTemplateConfig` dataclass replaces `EndcardConfig`. The compositor gains video-clip overlay inputs (`-itsoffset {phase_start} -t {dur} -i {clip}`) alongside the existing looped-PNG inputs. The filter graph adds two new sub-graphs per outro state — clothes (full-canvas video) and quiz (chromakey + scale + bottom-left overlay) — and the speaker stream gets `split=2` for a PiP-scaled output used only during Phase A. `_spec_cache_key`'s endcard payload is replaced with an outro_template payload; the digest of every spec shifts as a result. FB7 layer renderers and `_sample_hero_for_outro` are deleted outright.

**Tech Stack:** Python 3.11, ffmpeg subprocess + `filter_complex`, pytest. No new third-party deps.

**Spec:** [docs/superpowers/specs/2026-05-11-smm-outro-template-design.md](../specs/2026-05-11-smm-outro-template-design.md)

**Asset prep (already done, see spec):**
- `assets/smm/endcard_clothes.mp4` — 1.500 s, 45 frames, h264 1080×1920
- `assets/smm/endcard_quiz.mp4` — 3.701 s, 111 frames, h264 1080×1920

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `src/smm/brief.py` | Replace `EndcardConfig` with `OutroTemplateConfig`; rewrite outro validation block | Modify |
| `src/smm/overlays/compose_state.py` | Delete `render_endcard_mockup_state` + `render_endcard_hero_state` (and their imports) | Modify |
| `src/smm/render_pipeline.py` | Drop `_sample_hero_for_outro` + endcard PNG generation; thread clip paths to `compose()`; rewrite `_spec_cache_key` payload for outro_template; add per-outro-state duration check | Modify |
| `src/smm/compositor/ffmpeg_graph.py` | Drop `endcard_mockup_idxs` / `endcard_hero_idxs`; add `outro_clothes_idx` / `outro_quiz_idx`; extend `build_compose_argv` for video inputs; extend `build_filter_complex` for clothes + chroma'd quiz overlays and per-phase speaker `enable=` | Modify |
| `briefs/full_color_combos.yaml` | Swap `compositor.endcard` → `compositor.outro_template` | Modify |
| `assets/smm/tmp/demo_run/brief.yaml` | Same swap (already references endcard from FB7) | Modify |
| `src/smm/specs/06-compositor.md` | Replace FB7 endcard paragraph with new outro_template description | Modify |
| `tests/test_smm_brief.py` | Delete 6 FB7 endcard schema+validation tests; add 8 outro_template tests | Modify |
| `tests/test_smm_compose_state.py` | Delete 6 FB7 PNG-layer tests | Modify |
| `tests/test_smm_render_pipeline.py` | Delete 4 `_sample_hero` tests + 2 endcard cache-key tests; add 2 e2e tests + 1 cache-key-tunables test | Modify |
| `tests/test_smm_compositor_graph.py` | Replace endcard idx fields/asserts with outro_clothes/quiz_idx; add overlay + chromakey + per-phase speaker tests | Modify |
| `tests/test_smm_render_pipeline_random_models.py` | Re-pin digest after payload swap | Modify |
| `tests/test_smm_outro_template_smoke.py` *(new)* | `RUN_FFMPEG=1` smoke: render a short reel with an outro, assert outro final frame has no green pixels | Create |

---

## Pre-flight

The two ШАБЛОН clips already live at `assets/smm/endcard_clothes.mp4` and `assets/smm/endcard_quiz.mp4` (committed to disk, not git — `assets/` is fully gitignored except `.gitkeep` + `music/`). Tests use the **real clip files** at those paths; if absent, the brief-validation tests fail. The orphan `assets/smm/endcard_mockup.png` (extracted during FB7-followup) stays on disk; no code references it after this plan.

---

## Task 1: Replace `EndcardConfig` with `OutroTemplateConfig` (schema only)

**Files:**
- Modify: `src/smm/brief.py:107-118` (delete `EndcardConfig`)
- Modify: `src/smm/brief.py:121-128` (`CompositorConfig` field swap)
- Modify: `src/smm/brief.py:171-186` (`_brief_from_dict` block)
- Test: `tests/test_smm_brief.py`

- [ ] **Step 1.1: Write the failing tests**

Delete from `tests/test_smm_brief.py` any test whose name contains `endcard_config` (FB7 introduced 6 such tests; remove them all).

Append:

```python
def test_outro_template_config_defaults_when_omitted():
    """When 'compositor.outro_template' is omitted from yaml, OutroTemplateConfig
    has None clip paths and the documented numeric defaults."""
    from smm.brief import load_brief
    brief_yaml = """
schema_version: 1
source:
  script: "hi"
  heygen: {avatar_id: "a", voice_id: "v", engine: "v3"}
  artifacts: {video_path: "/tmp/v.mp4", srt_path: "/tmp/v.srt"}
segments: []
compositor: {}
"""
    p = "/tmp/_test_outro_template_defaults_brief.yaml"
    with open(p, "w") as f:
        f.write(brief_yaml)
    brief = load_brief(p)
    ot = brief.compositor.outro_template
    assert ot is not None  # field has a default factory
    assert ot.clothes_clip_path is None
    assert ot.quiz_clip_path is None
    assert ot.phase_a_pip_pct == 0.25
    assert ot.phase_b_quiz_pct == 0.22
    assert ot.corner_margin_px == 32
    assert ot.chroma_similarity == 0.10
    assert ot.chroma_blend == 0.06


def test_outro_template_config_loads_explicit_values():
    """Explicit outro_template block in yaml overrides defaults."""
    from smm.brief import load_brief
    brief_yaml = """
schema_version: 1
source:
  script: "hi"
  heygen: {avatar_id: "a", voice_id: "v", engine: "v3"}
  artifacts: {video_path: "/tmp/v.mp4", srt_path: "/tmp/v.srt"}
segments: []
compositor:
  outro_template:
    clothes_clip_path: "/some/clothes.mp4"
    quiz_clip_path: "/some/quiz.mp4"
    phase_a_pip_pct: 0.30
    phase_b_quiz_pct: 0.25
    corner_margin_px: 48
    chroma_similarity: 0.12
    chroma_blend: 0.08
"""
    p = "/tmp/_test_outro_template_explicit_brief.yaml"
    with open(p, "w") as f:
        f.write(brief_yaml)
    brief = load_brief(p)
    ot = brief.compositor.outro_template
    assert ot.clothes_clip_path == "/some/clothes.mp4"
    assert ot.quiz_clip_path == "/some/quiz.mp4"
    assert ot.phase_a_pip_pct == 0.30
    assert ot.phase_b_quiz_pct == 0.25
    assert ot.corner_margin_px == 48
    assert ot.chroma_similarity == 0.12
    assert ot.chroma_blend == 0.08
```

- [ ] **Step 1.2: Run the new tests to verify they fail**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_brief.py::test_outro_template_config_defaults_when_omitted tests/test_smm_brief.py::test_outro_template_config_loads_explicit_values -v`
Expected: FAIL (AttributeError or schema mismatch — `CompositorConfig` has no `outro_template`).

- [ ] **Step 1.3: Implement OutroTemplateConfig and update CompositorConfig**

In `src/smm/brief.py`, replace the `EndcardConfig` dataclass (lines 107-118) with:

```python
@dataclass
class OutroTemplateConfig:
    """Outro 2-phase video-clip overlay (2026-05-11 redesign).

    Replaces FB7's EndcardConfig. Drives the outro composition with two pre-split
    ШАБЛОН clips: a clothes-flatlay clip for Phase A (full-canvas, plays for its
    own duration) and a green-bg quiz clip for Phase B (chroma-keyed, scaled to
    `phase_b_quiz_pct` of canvas width, bottom-left).

    Both clip paths are None for legacy briefs without an outro; when the brief
    has an outro, both must resolve to readable files at `validate_brief` time.
    """
    clothes_clip_path: Optional[str] = None
    quiz_clip_path: Optional[str] = None
    phase_a_pip_pct: float = 0.25
    phase_b_quiz_pct: float = 0.22
    corner_margin_px: int = 32
    chroma_similarity: float = 0.10
    chroma_blend: float = 0.06
```

In the same file, update `CompositorConfig` (line 121-128) — replace the `endcard` field:

```python
@dataclass
class CompositorConfig:
    model_row: ModelRowConfig = field(default_factory=ModelRowConfig)
    transitions: TransitionsConfig = field(default_factory=TransitionsConfig)
    sfx: SfxConfig = field(default_factory=SfxConfig)
    transition_s: float = 0.6
    model_pool_size: int = 12
    outro_template: OutroTemplateConfig = field(default_factory=OutroTemplateConfig)
```

In `_brief_from_dict` (line 171-186), replace the endcard handling with:

```python
    comp_d = d.get("compositor", {})
    ot_d = comp_d.get("outro_template", {}) or {}
    ot_kwargs: dict = {}
    for k in ("clothes_clip_path", "quiz_clip_path",
              "phase_a_pip_pct", "phase_b_quiz_pct",
              "corner_margin_px", "chroma_similarity", "chroma_blend"):
        if k in ot_d:
            ot_kwargs[k] = ot_d[k]
    compositor = CompositorConfig(
        model_row=ModelRowConfig(**comp_d.get("model_row", {})),
        transitions=TransitionsConfig(**comp_d.get("transitions", {})),
        sfx=SfxConfig(**comp_d.get("sfx", {})),
        transition_s=float(comp_d.get("transition_s", 0.6)),
        model_pool_size=int(comp_d.get("model_pool_size", 12)),
        outro_template=OutroTemplateConfig(**ot_kwargs),
    )
```

- [ ] **Step 1.4: Run the tests to verify they pass**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_brief.py -v`
Expected: the 2 new tests pass. Pre-existing tests that referenced `endcard` should now fail (Task 2 fixes them).

- [ ] **Step 1.5: Commit**

```bash
git add src/smm/brief.py tests/test_smm_brief.py
git commit -m "feat(smm): outro template replaces FB7 endcard schema"
```

---

## Task 2: Rewrite outro validation block (no endcard, new outro_template requirements)

**Files:**
- Modify: `src/smm/brief.py:366-389` (replace the FB7 endcard block)
- Test: `tests/test_smm_brief.py`

- [ ] **Step 2.1: Write the failing tests**

Append to `tests/test_smm_brief.py`:

```python
def test_validate_brief_requires_outro_template_clip_paths_when_outro_present(tmp_path):
    """Outro present but outro_template.clothes_clip_path is None → BriefValidationError."""
    from smm.brief import Brief, BriefValidationError, Source, HeygenConfig, SourceArtifacts, \
        Segment, Half, CompositorConfig, OutroTemplateConfig, Outro, validate_brief
    src = Source(script="hi",
                 heygen=HeygenConfig(avatar_id="a", voice_id="v", engine="v3"),
                 artifacts=SourceArtifacts(video_path=str(tmp_path / "v.mp4"),
                                           srt_path=str(tmp_path / "v.srt")))
    brief = Brief(schema_version=1, source=src,
                  segments=[Segment(cue_range=[1, 1], base="black",
                                    halves=[Half(contrast="white", adj="bold")])],
                  compositor=CompositorConfig(outro_template=OutroTemplateConfig()),
                  outro=Outro(cue_range=[2, 2], text="bye", cta_subtitle="follow"))
    # Build a 2-cue SRT so cue_range=[2,2] is valid
    (tmp_path / "v.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nhi\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nbye\n"
    )
    import pytest
    with pytest.raises(BriefValidationError, match="clothes_clip_path"):
        validate_brief(brief, palette={"black", "white"})


def test_validate_brief_requires_outro_template_files_to_exist(tmp_path):
    """clothes_clip_path / quiz_clip_path must resolve to actual files."""
    from smm.brief import Brief, BriefValidationError, Source, HeygenConfig, SourceArtifacts, \
        Segment, Half, CompositorConfig, OutroTemplateConfig, Outro, validate_brief
    src = Source(script="hi",
                 heygen=HeygenConfig(avatar_id="a", voice_id="v", engine="v3"),
                 artifacts=SourceArtifacts(video_path=str(tmp_path / "v.mp4"),
                                           srt_path=str(tmp_path / "v.srt")))
    (tmp_path / "v.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nhi\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nbye\n"
    )
    brief = Brief(
        schema_version=1, source=src,
        segments=[Segment(cue_range=[1, 1], base="black",
                          halves=[Half(contrast="white", adj="bold")])],
        compositor=CompositorConfig(outro_template=OutroTemplateConfig(
            clothes_clip_path="/nope/does_not_exist.mp4",
            quiz_clip_path=str(tmp_path / "v.mp4"))),
        outro=Outro(cue_range=[2, 2], text="bye", cta_subtitle="follow"),
    )
    import pytest
    with pytest.raises(BriefValidationError, match="does not resolve to a file"):
        validate_brief(brief, palette={"black", "white"})


def test_validate_brief_pct_bounds(tmp_path):
    """phase_a_pip_pct and phase_b_quiz_pct must be in (0, 1]."""
    from smm.brief import Brief, BriefValidationError, Source, HeygenConfig, SourceArtifacts, \
        Segment, Half, CompositorConfig, OutroTemplateConfig, Outro, validate_brief
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")  # existence-only check; ffprobe-readability not validated here
    src = Source(script="hi",
                 heygen=HeygenConfig(avatar_id="a", voice_id="v", engine="v3"),
                 artifacts=SourceArtifacts(video_path=str(tmp_path / "v.mp4"),
                                           srt_path=str(tmp_path / "v.srt")))
    (tmp_path / "v.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nhi\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nbye\n"
    )
    def make(ot: OutroTemplateConfig) -> Brief:
        return Brief(schema_version=1, source=src,
                     segments=[Segment(cue_range=[1, 1], base="black",
                                       halves=[Half(contrast="white", adj="bold")])],
                     compositor=CompositorConfig(outro_template=ot),
                     outro=Outro(cue_range=[2, 2], text="bye", cta_subtitle="follow"))
    import pytest
    with pytest.raises(BriefValidationError, match="phase_a_pip_pct"):
        validate_brief(make(OutroTemplateConfig(
            clothes_clip_path=str(clip), quiz_clip_path=str(clip),
            phase_a_pip_pct=0.0)), palette={"black", "white"})
    with pytest.raises(BriefValidationError, match="phase_b_quiz_pct"):
        validate_brief(make(OutroTemplateConfig(
            clothes_clip_path=str(clip), quiz_clip_path=str(clip),
            phase_b_quiz_pct=1.5)), palette={"black", "white"})


def test_validate_brief_outro_template_ignored_without_outro(tmp_path):
    """outro_template block on a brief with outro=None must NOT raise."""
    from smm.brief import Brief, Source, HeygenConfig, SourceArtifacts, \
        Segment, Half, CompositorConfig, OutroTemplateConfig, validate_brief
    src = Source(script="hi",
                 heygen=HeygenConfig(avatar_id="a", voice_id="v", engine="v3"),
                 artifacts=SourceArtifacts(video_path=str(tmp_path / "v.mp4"),
                                           srt_path=str(tmp_path / "v.srt")))
    (tmp_path / "v.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nhi\n"
    )
    brief = Brief(
        schema_version=1, source=src,
        segments=[Segment(cue_range=[1, 1], base="black",
                          halves=[Half(contrast="white", adj="bold")])],
        compositor=CompositorConfig(outro_template=OutroTemplateConfig(
            clothes_clip_path="/nope/does_not_exist.mp4",
            quiz_clip_path="/also/missing.mp4")),
        outro=None,
    )
    validate_brief(brief, palette={"black", "white"})  # must not raise
```

- [ ] **Step 2.2: Run new tests, verify failure**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_brief.py -k "outro_template" -v`
Expected: 4 new validation tests fail (validation block still references `endcard.mockup_path`).

- [ ] **Step 2.3: Replace the FB7 validation block**

In `src/smm/brief.py`, replace lines 366-389 (the FB7 endcard validation block) with:

```python
        # 2026-05-11 outro template: outro requires both clip paths set + readable.
        ot = brief.compositor.outro_template
        if ot.clothes_clip_path is None:
            raise BriefValidationError(
                "outro present but compositor.outro_template.clothes_clip_path is null; "
                "supply a path to the Part 1 (clothes) clip"
            )
        if ot.quiz_clip_path is None:
            raise BriefValidationError(
                "outro present but compositor.outro_template.quiz_clip_path is null; "
                "supply a path to the Part 2 (quiz) clip"
            )
        for label, path_str in (("clothes_clip_path", ot.clothes_clip_path),
                                ("quiz_clip_path", ot.quiz_clip_path)):
            if not Path(path_str).is_file():
                raise BriefValidationError(
                    f"compositor.outro_template.{label} does not resolve to a file: "
                    f"{path_str}"
                )
        for label, val in (("phase_a_pip_pct", ot.phase_a_pip_pct),
                           ("phase_b_quiz_pct", ot.phase_b_quiz_pct)):
            if not (isinstance(val, (int, float)) and 0.0 < float(val) <= 1.0):
                raise BriefValidationError(
                    f"compositor.outro_template.{label} must be in (0, 1]; got {val!r}"
                )
        if not (isinstance(ot.corner_margin_px, int) and ot.corner_margin_px >= 0):
            raise BriefValidationError(
                f"compositor.outro_template.corner_margin_px must be a non-negative int; "
                f"got {ot.corner_margin_px!r}"
            )
```

- [ ] **Step 2.4: Run all brief tests, verify they pass**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_brief.py -v`
Expected: all pass. Any FB7-era tests still referencing `endcard` should already have been removed in Task 1.1.

- [ ] **Step 2.5: Commit**

```bash
git add src/smm/brief.py tests/test_smm_brief.py
git commit -m "feat(smm): outro_template validation replaces endcard block"
```

---

## Task 3: Delete FB7 layer renderers and their tests

**Files:**
- Modify: `src/smm/overlays/compose_state.py` (delete `render_endcard_mockup_state` + `render_endcard_hero_state`)
- Modify: `tests/test_smm_compose_state.py` (delete the 6 FB7 endcard tests)

- [ ] **Step 3.1: Grep references to confirm no surprise callers**

Run: `grep -rn "render_endcard_mockup_state\|render_endcard_hero_state" src/ tests/`
Expected: only the definition site and `tests/test_smm_compose_state.py` test cases. Note any production caller in `src/smm/render_pipeline.py:22-23` — those imports get removed in Task 7.

- [ ] **Step 3.2: Delete the two functions**

In `src/smm/overlays/compose_state.py`, delete the two functions `render_endcard_mockup_state` and `render_endcard_hero_state` (and any helper code used solely by them, such as a shared `MAX_UPSCALE` constant if unreferenced after removal — verify with grep).

- [ ] **Step 3.3: Delete the 6 FB7 endcard tests**

In `tests/test_smm_compose_state.py`, delete every test whose name contains `endcard_mockup_state` or `endcard_hero_state`. Typical names:

- `test_render_endcard_mockup_state_outro_returns_thumbnail`
- `test_render_endcard_mockup_state_non_outro_returns_transparent`
- `test_render_endcard_hero_state_outro_crops_and_scales`
- `test_render_endcard_hero_state_non_outro_transparent`
- `test_render_endcard_hero_state_empty_alpha_returns_transparent`
- `test_render_endcard_hero_state_respects_max_upscale_clamp`

(Verify against the actual file; the list above is what FB7 added.)

- [ ] **Step 3.4: Run compose_state tests**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_compose_state.py -v`
Expected: pass (deletions only; remaining tests untouched).

- [ ] **Step 3.5: Commit**

```bash
git add src/smm/overlays/compose_state.py tests/test_smm_compose_state.py
git commit -m "refactor(smm): delete FB7 endcard layer renderers (replaced by outro template)"
```

---

## Task 4: Compositor — drop endcard idx fields, add outro_clothes_idx / outro_quiz_idx on FilterInputs

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py` (`FilterInputs` lines ~25-90, including its `__post_init__` validators)
- Test: `tests/test_smm_compositor_graph.py`

- [ ] **Step 4.1: Write the failing tests**

Append to `tests/test_smm_compositor_graph.py`:

```python
def test_filter_inputs_accepts_outro_video_idxs():
    """FilterInputs gains outro_clothes_idx and outro_quiz_idx; defaults to -1
    (sentinel meaning the layer is absent for non-outro states or briefs)."""
    from smm.compositor.ffmpeg_graph import FilterInputs
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2,), right_card_idxs=(3,),
        models_row_idxs=(4,), caption_idxs=(5,),
        outro_clothes_idxs=(-1,),
        outro_quiz_idxs=(-1,),
    )
    assert fi.outro_clothes_idxs == (-1,)
    assert fi.outro_quiz_idxs == (-1,)


def test_filter_inputs_rejects_legacy_endcard_kwargs():
    """endcard_mockup_idxs and endcard_hero_idxs must be gone — passing them
    must TypeError (catches stale call sites during the refactor)."""
    from smm.compositor.ffmpeg_graph import FilterInputs
    import pytest
    with pytest.raises(TypeError):
        FilterInputs(
            bg_idx=0, speaker_idx=1,
            left_card_idxs=(2,), right_card_idxs=(3,),
            models_row_idxs=(4,), caption_idxs=(5,),
            endcard_mockup_idxs=(6,),  # legacy FB7 — must error
        )
```

Delete any existing FilterInputs tests that reference `endcard_mockup_idxs` or `endcard_hero_idxs`.

- [ ] **Step 4.2: Run new tests, verify failure**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_compositor_graph.py::test_filter_inputs_accepts_outro_video_idxs -v`
Expected: FAIL (unknown kwargs).

- [ ] **Step 4.3: Update FilterInputs**

In `src/smm/compositor/ffmpeg_graph.py`, edit the `FilterInputs` dataclass:

- Delete fields `endcard_mockup_idxs: tuple[int, ...] = ()` and `endcard_hero_idxs: tuple[int, ...] = ()`.
- Add:
  ```python
  outro_clothes_idxs: tuple[int, ...] = ()
  outro_quiz_idxs:    tuple[int, ...] = ()
  ```
- In `__post_init__` (where duplicate-index and tuple-element checks live), update the lists scanned for `endcard_*` to use `outro_clothes_idxs` and `outro_quiz_idxs` instead. Same sentinel semantics: `-1` means absent (non-outro state).
- Update the docstring to describe the new fields.

- [ ] **Step 4.4: Update build_filter_complex length-check scaffolding**

In `build_filter_complex` (around lines 318-367), replace the `endcard_*_idxs` length and sentinel validation blocks with the same checks against `outro_clothes_idxs` and `outro_quiz_idxs`. The semantics carry over: non-outro states must have `-1`; outro states must have a real ≥ 0 index.

- [ ] **Step 4.5: Run tests, verify pass**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_compositor_graph.py -k "filter_inputs" -v`
Expected: pass.

- [ ] **Step 4.6: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "feat(smm): FilterInputs gains outro_clothes/quiz_idxs (drops endcard fields)"
```

---

## Task 5: Compositor — emit windowed video inputs in `build_compose_argv`

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py` (`build_compose_argv`)
- Modify: `src/smm/compositor/ffmpeg_graph.py` (`compose()` signature — accept `outro_clothes_paths` / `outro_quiz_paths`)
- Test: `tests/test_smm_compositor_graph.py`

- [ ] **Step 5.1: Write the failing test**

Append to `tests/test_smm_compositor_graph.py`:

```python
def test_build_compose_argv_emits_itsoffset_for_video_clips(tmp_path):
    """When outro_clothes_paths / outro_quiz_paths are passed, argv contains
    `-itsoffset <phase_start> -t <phase_dur> -i <clip>` per video input,
    distinct from the looped-PNG inputs used for static overlays."""
    from smm.compositor.ffmpeg_graph import build_compose_argv
    bg = tmp_path / "bg.png"; bg.write_bytes(b"x")
    speaker = tmp_path / "spk.mp4"; speaker.write_bytes(b"x")
    clothes = tmp_path / "clothes.mp4"; clothes.write_bytes(b"x")
    quiz = tmp_path / "quiz.mp4"; quiz.write_bytes(b"x")
    cap = tmp_path / "cap.png"; cap.write_bytes(b"x")
    out = tmp_path / "out.mp4"
    # Minimal one-outro-state argv build; state_specs/durations are placeholders
    # — fill in real fields per the existing test fixtures.
    argv = build_compose_argv(
        bg_video=bg, speaker_video=speaker,
        left_card_overlays=[cap], right_card_overlays=[cap],
        model_row_overlays=[cap], caption_overlays=[cap],
        outro_clothes_overlays=[clothes],
        outro_quiz_overlays=[quiz],
        # ... whatever else the real signature needs (durations, state_specs)
        out_path=out,
    )
    # Find the clothes input in argv
    i = argv.index("-i") if "-i" in argv else -1
    assert any(str(clothes) in part for part in argv), "clothes clip path not in argv"
    # The clothes input must be preceded somewhere upstream by -itsoffset + -t
    # (a simpler assertion: just check both flags exist near the clip path)
    clothes_idx = argv.index(str(clothes))
    nearby = argv[max(0, clothes_idx - 6):clothes_idx]
    assert "-itsoffset" in nearby, f"missing -itsoffset before clothes; nearby={nearby}"
    assert "-t" in nearby, f"missing -t before clothes; nearby={nearby}"
```

Adapt the fixture skeleton to the existing `build_compose_argv` signature — refer to the FB6 fixture in `tests/test_smm_compositor_graph.py` for the right state_specs / durations shape.

- [ ] **Step 5.2: Run, verify failure**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_compositor_graph.py::test_build_compose_argv_emits_itsoffset_for_video_clips -v`
Expected: FAIL (unknown kwargs `outro_clothes_overlays` / `outro_quiz_overlays`).

- [ ] **Step 5.3: Implement video-input argv emission**

In `src/smm/compositor/ffmpeg_graph.py`:

1. Update `compose()` and `build_compose_argv()` signatures to add:
   ```python
   outro_clothes_overlays: list[Path] | None = None,
   outro_quiz_overlays:    list[Path] | None = None,
   ```
   Drop the existing `endcard_mockup_overlays` / `endcard_hero_overlays` kwargs.

2. In the input-argv build section, for each outro state with a non-`-1` `outro_clothes_idxs[i]`, emit:
   ```python
   argv += ["-itsoffset", f"{outro_start_time:.3f}",
            "-t", f"{phase_a_duration:.3f}",
            "-i", str(outro_clothes_overlays[i])]
   ```
   Similarly for quiz with `-itsoffset {outro_start_time + 1.5}`, `-t {phase_b_duration}`.

3. Where `outro_start_time` and `phase_b_duration` come from is encoded in the per-state spec (StateSpec.start_s and StateSpec.duration). Phase A duration is fixed at 1.5; Phase B duration = `min(3.701, state.duration - 1.5)` (or 0 if state.duration < 1.5).

- [ ] **Step 5.4: Run, verify pass**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_compositor_graph.py::test_build_compose_argv_emits_itsoffset_for_video_clips -v`
Expected: PASS.

- [ ] **Step 5.5: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "feat(smm): build_compose_argv emits windowed video inputs for outro clips"
```

---

## Task 6: Compositor — Phase A clothes overlay in `build_filter_complex`

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py` (`build_filter_complex` body)
- Test: `tests/test_smm_compositor_graph.py`

- [ ] **Step 6.1: Write the failing test**

Append to `tests/test_smm_compositor_graph.py`:

```python
def test_build_filter_complex_phase_a_clothes_overlay():
    """For an outro state, the filter graph contains:
    - a setpts on the clothes input (PTS-STARTPTS)
    - an overlay with x=0:y=0 (full-canvas) gated by enable='between(t, outro_start, outro_start+1.5)'
    """
    from smm.compositor.ffmpeg_graph import build_filter_complex, FilterInputs
    from smm.compositor.ffmpeg_graph import StateSpec  # if exported; otherwise import the right type
    spec = StateSpec(kind="outro", start_s=10.0, duration=4.0, base=None, contrast=None, adj=None)
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(-1,), right_card_idxs=(-1,),
        models_row_idxs=(-1,), caption_idxs=(-1,),
        outro_clothes_idxs=(6,), outro_quiz_idxs=(7,),
    )
    graph = build_filter_complex(state_specs=[spec], inputs=fi,
                                 # ... other args per existing fixture
                                 )
    assert "setpts=PTS-STARTPTS" in graph
    # Phase A enable window: between(t, 10.0, 11.5)
    assert "between(t,10.0,11.5)" in graph or "between(t,10.000,11.500)" in graph
    # Phase A overlay positions clothes at x=0:y=0
    assert "x=0:y=0" in graph
```

- [ ] **Step 6.2: Run, verify failure**

Expected: FAIL.

- [ ] **Step 6.3: Implement Phase A clothes overlay**

In `build_filter_complex`, within the per-state branch for `is_outro`, emit (one chunk per outro state):

```python
clothes_in = inputs.outro_clothes_idxs[i]  # ≥ 0 for outro states
quiz_in    = inputs.outro_quiz_idxs[i]
outro_start = state.start_s
phase_a_end = outro_start + 1.5
phase_b_end = outro_start + 1.5 + min(3.701, max(0.0, state.duration - 1.5))

# Phase A: clothes full-canvas
prep_lines.append(f"[{clothes_in}:v]setpts=PTS-STARTPTS[clothes_v_{i}];")
overlay_lines.append(
    f"[{base_label}][clothes_v_{i}]"
    f"overlay=x=0:y=0:enable='between(t,{outro_start},{phase_a_end})'"
    f"[stage_clothes_{i}];"
)
```

(Match the existing prep_lines / overlay_lines naming convention from the FB7-era graph builder. Replace `[base_label]` with whatever the upstream stage emits.)

- [ ] **Step 6.4: Run, verify pass**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_compositor_graph.py::test_build_filter_complex_phase_a_clothes_overlay -v`
Expected: PASS.

- [ ] **Step 6.5: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "feat(smm): filter_complex Phase A clothes overlay for outro states"
```

---

## Task 7: Compositor — Phase B chroma'd quiz overlay

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py` (`build_filter_complex`)
- Test: `tests/test_smm_compositor_graph.py`

- [ ] **Step 7.1: Write the failing test**

```python
def test_build_filter_complex_phase_b_quiz_overlay_with_chromakey():
    """Outro state filter graph contains, for the quiz layer:
    - setpts=PTS-STARTPTS
    - scale=W*<phase_b_quiz_pct>:-2
    - chromakey=green:<similarity>:<blend>
    - overlay positioned x=<corner_margin_px>:y=H-h-<corner_margin_px>
    - enable window covering Phase B
    """
    from smm.compositor.ffmpeg_graph import build_filter_complex, FilterInputs, StateSpec
    spec = StateSpec(kind="outro", start_s=10.0, duration=4.0, base=None, contrast=None, adj=None)
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(-1,), right_card_idxs=(-1,),
        models_row_idxs=(-1,), caption_idxs=(-1,),
        outro_clothes_idxs=(6,), outro_quiz_idxs=(7,),
    )
    graph = build_filter_complex(
        state_specs=[spec], inputs=fi,
        phase_b_quiz_pct=0.22, corner_margin_px=32,
        chroma_similarity=0.10, chroma_blend=0.06,
        # ... other args per existing fixture
    )
    assert "scale=W*0.22:-2" in graph or "scale='W*0.22':-2" in graph
    assert "chromakey=green:0.1:0.06" in graph or "chromakey=green:0.10:0.06" in graph
    # Bottom-left corner: x = corner_margin_px, y = H - h - corner_margin_px
    assert "overlay=x=32:y=H-h-32" in graph
    # Phase B enable window starts at outro_start+1.5
    assert "between(t,11.5," in graph
```

- [ ] **Step 7.2: Run, verify failure**

Expected: FAIL.

- [ ] **Step 7.3: Implement Phase B quiz overlay**

Extend `build_filter_complex` to accept the new tunables (`phase_b_quiz_pct`, `corner_margin_px`, `chroma_similarity`, `chroma_blend`) and within the outro state branch append:

```python
prep_lines.append(
    f"[{quiz_in}:v]"
    f"setpts=PTS-STARTPTS,"
    f"scale=W*{phase_b_quiz_pct}:-2,"
    f"chromakey=green:{chroma_similarity}:{chroma_blend}"
    f"[quiz_v_{i}];"
)
overlay_lines.append(
    f"[stage_clothes_{i}][quiz_v_{i}]"
    f"overlay=x={corner_margin_px}:y=H-h-{corner_margin_px}"
    f":enable='between(t,{phase_a_end},{phase_b_end})'"
    f"[stage_quiz_{i}];"
)
```

If Phase B duration is 0 (outro exactly 1.5 s), the `enable=` evaluates false for the whole outro and the overlay is harmless — emit it anyway for graph regularity.

- [ ] **Step 7.4: Run, verify pass**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_compositor_graph.py::test_build_filter_complex_phase_b_quiz_overlay_with_chromakey -v`
Expected: PASS.

- [ ] **Step 7.5: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "feat(smm): filter_complex Phase B chroma'd quiz overlay (bottom-left)"
```

---

## Task 8: Compositor — per-phase speaker positioning (PiP in Phase A, full elsewhere) + chain reorder

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py` (`build_filter_complex`)
- Test: `tests/test_smm_compositor_graph.py`

This is the trickiest change. Today the speaker is overlaid once at full natural scale (line 458: `[{speaker_idx}:v]overlay=format=auto[withSpk]` — no x/y, defaults to 0,0) and isn't gated by `enable=`. We need to:

1. **Reorder the chain** so clothes/quiz sit *between* bg+cards and the speaker (the design's z-order has speaker on top of both outro overlays). The new order is:

   ```
   bg → lc → rc → outro_clothes → outro_quiz → speaker_main (excl. Phase A)
                                            → speaker_pip (Phase A only) → cap → mr → vout
   ```

   The old endcard_mockup / endcard_hero slots (lines 464-477) go away entirely; tasks 6-7 wire the new outro_clothes / outro_quiz overlays in their place but earlier in the chain.

2. **Split** the speaker stream into `[speaker_main]` (full-natural) and `[speaker_pip]` (PiP-scaled).

3. **Gate** speaker_main with `enable='1-between(t,outro_start,outro_start+1.5)'` (excludes Phase A) and speaker_pip with `enable='between(t,outro_start,outro_start+1.5)'` (covers Phase A only). For briefs without an outro, speaker_main has no `enable=` clause and speaker_pip is never overlaid (skip the second overlay entirely).

- [ ] **Step 8.1: Write the failing test**

```python
def test_build_filter_complex_speaker_split_and_per_phase_enable():
    """Speaker stream is split into two outputs; one is scaled to phase_a_pip_pct
    and overlaid bottom-right with enable= covering Phase A only; the other
    overlays full natural elsewhere."""
    from smm.compositor.ffmpeg_graph import build_filter_complex, FilterInputs, StateSpec
    # Outro state at t=10, duration 4
    spec = StateSpec(kind="outro", start_s=10.0, duration=4.0, base=None, contrast=None, adj=None)
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(-1,), right_card_idxs=(-1,),
        models_row_idxs=(-1,), caption_idxs=(-1,),
        outro_clothes_idxs=(6,), outro_quiz_idxs=(7,),
    )
    graph = build_filter_complex(
        state_specs=[spec], inputs=fi,
        phase_a_pip_pct=0.25, corner_margin_px=32,
        # other args
    )
    # Split appears
    assert "split=2" in graph
    # PiP scale appears
    assert "scale=W*0.25:-2" in graph
    # PiP overlay enable matches Phase A window (between 10 and 11.5)
    assert "between(t,10.0,11.5)" in graph or "between(t,10.000,11.500)" in graph
    # PiP overlay is bottom-right (x=W-w-32, y=H-h-32)
    assert "overlay=x=W-w-32:y=H-h-32" in graph
```

- [ ] **Step 8.2: Run, verify failure**

Expected: FAIL.

- [ ] **Step 8.3: Implement per-phase speaker overlay**

In `build_filter_complex`, replace the single-overlay block at line 458 (`[{inputs.speaker_idx}:v]overlay=format=auto[withSpk]`) and the entire endcard chain (lines 464-477) with the new structure.

1. **Prep** (emit before the main chain — these are stream-level, not per-state). Only emit the split + scale when at least one outro state exists; ffmpeg errors if a `split` output is never consumed downstream:

```python
if outro_phase_a_windows:
    filters.append(
        f"[{inputs.speaker_idx}:v]split=2[speaker_main][speaker_to_pip]"
    )
    filters.append(
        f"[speaker_to_pip]scale=W*{phase_a_pip_pct}:-2[speaker_pip]"
    )
    speaker_main_label = "speaker_main"
else:
    speaker_main_label = f"{inputs.speaker_idx}:v"  # raw input — no split needed
```

2. **Locate Phase A windows** (one per outro state):

```python
outro_phase_a_windows: list[tuple[float, float]] = [
    (s.start_s, s.start_s + 1.5)
    for s in state_specs if s.kind == "outro"
]
```

3. **Build the speaker_main enable expression** (excluding all Phase A windows):

```python
if outro_phase_a_windows:
    excludes = "*".join(f"(1-between(t,{a},{b}))" for a, b in outro_phase_a_windows)
    speaker_main_enable = f":enable='{excludes}'"
else:
    speaker_main_enable = ""  # no outro → always-on, like today
```

4. **Replace** the line-458 speaker overlay with:

```python
filters.append(
    f"[{cur}][{speaker_main_label}]overlay=format=auto{speaker_main_enable}[withSpkMain]"
)
cur = "withSpkMain"
```

5. **Add the PiP overlay** after speaker_main (only when there are outro states):

```python
if outro_phase_a_windows:
    pip_enable = "+".join(f"between(t,{a},{b})" for a, b in outro_phase_a_windows)
    filters.append(
        f"[{cur}][speaker_pip]"
        f"overlay=x=W-w-{corner_margin_px}:y=H-h-{corner_margin_px}"
        f":enable='{pip_enable}'[withSpkPip]"
    )
    cur = "withSpkPip"
```

The clothes / quiz overlays from Tasks 6-7 must be wired into the chain *before* this speaker block (i.e. wire them at the position the FB7 endcard_mockup chain occupied, but pulled forward to before line 458 instead of after). Concretely, the new chain order is:

```
bg → lc → rc → (per-outro-state) clothes overlay → quiz overlay
   → speaker_main (gated) → speaker_pip (gated, only if outro)
   → cap → mr (last=True → vout)
```

The old `if inputs.endcard_mockup_idxs ...` and `if inputs.endcard_hero_idxs ...` blocks (lines 464-477 plus the no-outro-vout-rename fallback) are entirely deleted; their replacements are the clothes/quiz overlays from Tasks 6-7. The "rename last layer's tag to vout" responsibility moves to the `mr` overlay (`last=True`).

- [ ] **Step 8.4: Run, verify pass**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_compositor_graph.py::test_build_filter_complex_speaker_split_and_per_phase_enable -v`
Expected: PASS.

Then run the full compositor test file: `PYTHONPATH=src poetry run pytest tests/test_smm_compositor_graph.py -v`
Expected: existing tests pass after their fixtures are migrated to the new kwarg names (if a fixture explicitly constructed `endcard_*_idxs`, update to `outro_clothes_idxs` / `outro_quiz_idxs` accordingly).

- [ ] **Step 8.5: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "feat(smm): per-phase speaker overlay (PiP in Phase A, full elsewhere)"
```

---

## Task 9: render_pipeline — drop `_sample_hero_for_outro`, drop endcard PNG generation, thread clip paths

**Files:**
- Modify: `src/smm/render_pipeline.py` (delete `_sample_hero_for_outro` line 148+, delete endcard PNG branches around lines 237-300+, update imports line 21-23, update `render_brief` to pass `outro_clothes_overlays` / `outro_quiz_overlays` to `compose()`)
- Test: `tests/test_smm_render_pipeline.py`

- [ ] **Step 9.1: Write the failing tests**

Delete from `tests/test_smm_render_pipeline.py` every test referencing `_sample_hero_for_outro` or `endcard_mockup_paths` / `endcard_hero_paths`.

Append:

```python
def test_render_brief_outro_passes_clothes_and_quiz_clip_paths_to_compose(tmp_path, monkeypatch):
    """An outro brief must call compose() with outro_clothes_overlays / outro_quiz_overlays
    set to the brief's outro_template clip paths (length == number of outro states).
    """
    from smm.render_pipeline import render_brief
    # Build a brief with one segment + one outro state.
    # Stub compose() to capture kwargs.
    captured = {}
    def fake_compose(**kw):
        captured.update(kw)
        return kw["out"]
    monkeypatch.setattr("smm.render_pipeline.compose", fake_compose)
    # Also stub Gemini/RVM recolor so the test doesn't hit external services.
    # (Use the existing recolor_fn fixture pattern from the FB7 test file.)
    brief = _build_minimal_outro_brief(tmp_path)
    out = tmp_path / "reel.mp4"
    render_brief(brief, out_path=out, run_dir=tmp_path,
                 recolor_fn=lambda *a, **kw: tmp_path / "stub.png")
    # outro_clothes_overlays and outro_quiz_overlays are length-N lists matching
    # the number of state specs (clothes/quiz paths only used for outro states;
    # non-outro entries are the same path repeated, or a sentinel — match the
    # filter_complex contract: paths irrelevant when sentinel idx == -1).
    assert "outro_clothes_overlays" in captured
    assert "outro_quiz_overlays" in captured
    assert any(brief.compositor.outro_template.clothes_clip_path in str(p)
               for p in captured["outro_clothes_overlays"])
    assert any(brief.compositor.outro_template.quiz_clip_path in str(p)
               for p in captured["outro_quiz_overlays"])


def test_render_brief_no_outro_passes_no_clip_paths(tmp_path, monkeypatch):
    """When the brief has no outro, render_brief calls compose with
    outro_clothes_overlays=None and outro_quiz_overlays=None (or matches the
    `has_outro` guard already used by FB7 for endcard_*_overlays)."""
    captured = {}
    def fake_compose(**kw):
        captured.update(kw)
        return kw["out"]
    from smm.render_pipeline import render_brief
    monkeypatch.setattr("smm.render_pipeline.compose", fake_compose)
    brief = _build_minimal_brief_no_outro(tmp_path)
    out = tmp_path / "reel.mp4"
    render_brief(brief, out_path=out, run_dir=tmp_path,
                 recolor_fn=lambda *a, **kw: tmp_path / "stub.png")
    assert captured.get("outro_clothes_overlays") in (None, [])
    assert captured.get("outro_quiz_overlays") in (None, [])
```

(Define `_build_minimal_outro_brief` / `_build_minimal_brief_no_outro` helpers reusing the existing test fixture pattern in the file. The outro brief's `outro_template.clothes_clip_path` and `quiz_clip_path` should point at fixture files in `tmp_path`.)

- [ ] **Step 9.2: Run, verify failure**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_render_pipeline.py -k "outro_passes_clothes" -v`
Expected: FAIL.

- [ ] **Step 9.3: Delete `_sample_hero_for_outro`**

In `src/smm/render_pipeline.py`:
- Remove the import lines for `render_endcard_mockup_state` and `render_endcard_hero_state` (around lines 22-23).
- Remove the `EndcardConfig` import (replace with `OutroTemplateConfig`).
- Delete the `_sample_hero_for_outro` function (currently at ~line 148+).

- [ ] **Step 9.4: Update `_spec_cache_key` payload**

In the same file, replace the endcard hashing block (lines 95-104):

```python
    if spec.kind == "outro" and outro_template is not None and \
       outro_template.clothes_clip_path is not None:
        from os import path as _ospath
        clothes_mtime = quiz_mtime = 0.0
        try:
            clothes_mtime = _ospath.getmtime(outro_template.clothes_clip_path)
        except OSError:
            pass
        if outro_template.quiz_clip_path:
            try:
                quiz_mtime = _ospath.getmtime(outro_template.quiz_clip_path)
            except OSError:
                pass
        payload_parts.append(
            f"outro_template="
            f"clothes={outro_template.clothes_clip_path}|clothes_mtime={clothes_mtime:.0f}"
            f"|quiz={outro_template.quiz_clip_path}|quiz_mtime={quiz_mtime:.0f}"
            f"|pa={outro_template.phase_a_pip_pct}"
            f"|pb={outro_template.phase_b_quiz_pct}"
            f"|m={outro_template.corner_margin_px}"
            f"|cs={outro_template.chroma_similarity}|cb={outro_template.chroma_blend}"
        )
```

Update the signature: change the `endcard: EndcardConfig | None = None` parameter to `outro_template: OutroTemplateConfig | None = None`. Update the docstring to describe the new payload.

- [ ] **Step 9.5: Delete endcard PNG generation in `render_brief`**

In `render_brief` body (FB7 added blocks around lines 237-300+ — `endcard_mockup_paths`, `endcard_hero_paths`, the PNG generation conditionals, and the `compose(endcard_mockup_overlays=..., endcard_hero_overlays=...)` kwargs):

- Delete the two path-list accumulators (`endcard_mockup_paths`, `endcard_hero_paths`).
- Delete the per-state branch that builds `endcard_mockup_p` / `endcard_hero_p`, renders the FB7 PNGs, and saves them.
- Add two new path-list accumulators: `outro_clothes_paths` (size = N states, sentinel `None` for non-outro) and `outro_quiz_paths` (same shape).
- For each outro state, populate with `Path(brief.compositor.outro_template.clothes_clip_path)` and the quiz path.
- Pass them into `compose(...)`:
  ```python
  compose(
      ...,
      outro_clothes_overlays=outro_clothes_paths if any(p is not None for p in outro_clothes_paths) else None,
      outro_quiz_overlays=outro_quiz_paths if any(p is not None for p in outro_quiz_paths) else None,
  )
  ```
  Mirrors the `has_outro` guard pattern FB7 used.

- [ ] **Step 9.6: Add per-outro-state duration check**

In `render_brief`, after the state specs are built and their durations known, add (just before the cache-key loop or before compose() is invoked):

```python
for spec in state_specs:
    if spec.kind == "outro" and spec.duration < 1.5:
        raise RuntimeError(
            f"outro state duration {spec.duration:.3f}s is too short for the outro "
            f"template; Phase A (clothes) requires at least 1.5s. Extend the outro "
            f"cue range so the outro window is ≥ 1.5s."
        )
```

Test:

```python
def test_render_brief_rejects_outro_shorter_than_phase_a(tmp_path, monkeypatch):
    """If the outro state's duration is < 1.5s, render_brief must raise loudly."""
    from smm.render_pipeline import render_brief
    monkeypatch.setattr("smm.render_pipeline.compose",
                        lambda **kw: (_ for _ in ()).throw(AssertionError("compose not reached")))
    brief = _build_minimal_outro_brief(tmp_path, outro_duration_s=1.0)
    import pytest
    with pytest.raises(RuntimeError, match="at least 1.5s"):
        render_brief(brief, out_path=tmp_path / "r.mp4", run_dir=tmp_path,
                     recolor_fn=lambda *a, **kw: tmp_path / "stub.png")
```

- [ ] **Step 9.7: Run, verify pass**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_render_pipeline.py -v`
Expected: all pass.

- [ ] **Step 9.8: Commit**

```bash
git add src/smm/render_pipeline.py tests/test_smm_render_pipeline.py
git commit -m "feat(smm): render_pipeline drops endcard PNGs, threads outro clip paths"
```

---

## Task 10: Migrate the 2 affected briefs

**Files:**
- Modify: `briefs/full_color_combos.yaml`
- Modify: `assets/smm/tmp/demo_run/brief.yaml`

- [ ] **Step 10.1: Update `briefs/full_color_combos.yaml`**

Find the `compositor.endcard:` block and replace it with:

```yaml
compositor:
  # ... existing fields ...
  outro_template:
    clothes_clip_path: "assets/smm/endcard_clothes.mp4"
    quiz_clip_path: "assets/smm/endcard_quiz.mp4"
```

- [ ] **Step 10.2: Update `assets/smm/tmp/demo_run/brief.yaml`** the same way.

- [ ] **Step 10.3: Smoke-load both briefs**

Run:

```bash
PYTHONPATH=src .venv/bin/python -c "from smm.brief import load_brief; \
  print(load_brief('briefs/full_color_combos.yaml').compositor.outro_template); \
  print(load_brief('assets/smm/tmp/demo_run/brief.yaml').compositor.outro_template)"
```

Expected: prints two `OutroTemplateConfig(...)` objects with the new paths populated.

- [ ] **Step 10.4: Commit**

```bash
git add briefs/full_color_combos.yaml assets/smm/tmp/demo_run/brief.yaml
git commit -m "chore(smm): migrate briefs to outro_template schema"
```

---

## Task 11: Re-pin cache-key-dependent tests

**Files:**
- Modify: `tests/test_smm_render_pipeline_random_models.py` (re-pin digest)
- Modify: `tests/test_smm_render_pipeline.py` (re-pin `test_spec_cache_key_includes_row_v2_marker` if it asserts a literal hex)

- [ ] **Step 11.1: Run the cache-key tests to see what digests they expect now**

Run: `PYTHONPATH=src poetry run pytest tests/test_smm_render_pipeline_random_models.py tests/test_smm_render_pipeline.py -k "cache_key or pinned" -v`
Expected: FAIL with actual-vs-expected digest mismatches.

- [ ] **Step 11.2: Capture the new digests from failure output and update the literals**

Read each failure message — pytest's `assert actual == expected` prints the actual digest. Paste those into the test source as the new expected values.

- [ ] **Step 11.3: Re-run, verify pass**

Run: same command as 11.1.
Expected: PASS.

- [ ] **Step 11.4: Commit**

```bash
git add tests/test_smm_render_pipeline_random_models.py tests/test_smm_render_pipeline.py
git commit -m "test(smm): re-pin cache-key digests after outro_template payload swap"
```

---

## Task 12: Update sub-spec 06 docs

**Files:**
- Modify: `src/smm/specs/06-compositor.md`

- [ ] **Step 12.1: Replace the FB7 endcard paragraph**

Find the FB7-era paragraph describing `endcard_mockup_state` / `endcard_hero_state` (added by FB7 Task 12 in the previous bundle). Replace with a paragraph describing the new outro-template flow:

- Two video-clip overlays (`outro_clothes_idxs`, `outro_quiz_idxs`) per outro state.
- Phase A: clothes clip overlays full-canvas, gated by `enable='between(t, outro_start, outro_start+1.5)'`.
- Phase B: quiz clip is scaled to `phase_b_quiz_pct` of canvas width, chroma-keyed (green), and overlaid at bottom-left (`x=corner_margin_px:y=H-h-corner_margin_px`).
- Speaker stream is split with `split=2`; one output is overlaid as a PiP (`scale=W*phase_a_pip_pct:-2`) in the bottom-right corner during Phase A; the other is overlaid at natural scale everywhere except Phase A.
- ШАБЛОН clip audio is dropped (HeyGen VO only).

- [ ] **Step 12.2: Commit**

```bash
git add src/smm/specs/06-compositor.md
git commit -m "docs(smm): sub-spec 06 covers outro_template (replaces FB7 endcard)"
```

---

## Task 13: RUN_FFMPEG smoke test

**Files:**
- Create: `tests/test_smm_outro_template_smoke.py`

- [ ] **Step 13.1: Write the smoke test**

```python
"""End-to-end RUN_FFMPEG smoke for the outro template.

Gated by RUN_FFMPEG=1. Renders a short reel with an outro and asserts the
final outro frame has no fully-saturated green pixels (i.e., chromakey
applied successfully).
"""
import os
import subprocess
from pathlib import Path
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_FFMPEG") != "1",
    reason="requires ffmpeg subprocess; set RUN_FFMPEG=1 to run",
)


def test_outro_render_has_no_green(tmp_path):
    """Render a brief and inspect the last frame for chroma-green residue."""
    from smm.brief import load_brief
    from smm.render_pipeline import render_brief

    # Use the committed demo brief
    brief = load_brief("assets/smm/tmp/demo_run/brief.yaml")
    out_mp4 = tmp_path / "smoke.mp4"
    render_brief(brief, out_path=out_mp4, run_dir=tmp_path,
                 recolor_fn=...)  # provide a stub or skip recolor as the fixture pattern allows
    assert out_mp4.exists()

    # Extract the last frame
    last_frame = tmp_path / "last.png"
    subprocess.run(
        ["ffmpeg", "-y", "-sseof", "-0.1", "-i", str(out_mp4),
         "-vframes", "1", str(last_frame)],
        check=True, capture_output=True,
    )

    # Check pixel histogram: count pixels close to chroma-green (0,255,0).
    # The chromakey should have eliminated them entirely.
    from PIL import Image
    img = Image.open(last_frame).convert("RGB")
    pixels = img.load()
    w, h = img.size
    green_count = 0
    for y in range(0, h, 8):  # sample every 8 px for speed
        for x in range(0, w, 8):
            r, g, b = pixels[x, y]
            if g > 200 and r < 100 and b < 100:
                green_count += 1
    assert green_count == 0, f"found {green_count} green pixels in last frame"
```

- [ ] **Step 13.2: Run the smoke test**

Run: `RUN_FFMPEG=1 PYTHONPATH=src poetry run pytest tests/test_smm_outro_template_smoke.py -v -s`
Expected: PASS (real ffmpeg, real render of the demo brief).

- [ ] **Step 13.3: Commit**

```bash
git add tests/test_smm_outro_template_smoke.py
git commit -m "test(smm): RUN_FFMPEG smoke for outro template (no-green-pixels)"
```

---

## Final verification

After all tasks complete:

- [ ] **Run the full test suite**

```bash
PYTHONPATH=src poetry run pytest tests/test_smm_*.py -v
```
Expected: green. SMM count delta: ~+15 new tests, ~-18 deleted tests (net ~-3), with full test file rewrites for compositor and render_pipeline.

- [ ] **Operator render proof**

```bash
SMM_EXTRACT_MODEL=gemini-3.1-flash-lite-preview \
  PYTHONPATH=.:src .venv/bin/python -m smm render \
  assets/smm/tmp/demo_run/brief.yaml \
  -o assets/smm/tmp/demo_run/demo_outro_template.mp4 \
  --rebuild-overlays
```

Open `demo_outro_template.mp4` and confirm:
1. Avatar plays normally through the body.
2. At outro start: avatar shrinks to a ~25 % bottom-right PiP; clothes flatlay animates full-canvas for ~1.5 s.
3. At outro_start + 1.5 s: avatar pops back to full size; a small chroma-clean (no green) quiz card slides into the bottom-left corner; both continue until outro end.
4. No FB7-style static mockup PNG or recolored hero model anywhere in the outro.
