# SMM Standard Reel Speedup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in, per-reel global speedup knob to the standard SMM color-combos reel, applied as an in-graph `setpts`+`atempo` post-process so the default (1.0) path stays byte-identical.

**Architecture:** A new `compositor.speedup` brief field (default `1.0`) and a `--speedup` CLI flag on `smm render`/`smm reel`. The retime is appended to the assembled `filter_complex` string in `build_compose_argv` *after* `build_filter_complex` returns — `build_filter_complex` is never modified, so all existing baselines stay green. Audio has two map cases (SFX-on `[aout]` vs SFX-off raw `{bg_idx}:a:0`) handled explicitly.

**Tech Stack:** Python 3.11, dataclasses, argparse, ffmpeg (subprocess argv), pytest.

**Spec:** `docs/superpowers/specs/2026-05-19-smm-reel-speedup-design.md`

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `src/smm/brief.py` | `CompositorConfig.speedup` field, deserialize, validation | Modify |
| `src/smm/compositor/ffmpeg_graph.py` | `build_compose_argv` + `compose` accept `speedup`; post-process seam | Modify |
| `src/smm/render_pipeline.py` | Read `brief.compositor.speedup`, accept `speedup_override` | Modify |
| `src/smm/cli.py` | `--speedup` arg on `render` + `reel` parsers | Modify |
| `src/smm/cli_render.py` | Pass `speedup_override` to `render_brief` | Modify |
| `src/smm/cli_reel.py` | Pass `speedup` to `orchestrator.reel` | Modify |
| `src/smm/orchestrator.py` | `reel` + `_assemble_brief` thread `speedup` into `CompositorConfig` | Modify |
| `tests/test_smm_brief.py` | Field round-trip + validation tests | Modify |
| `tests/test_smm_compositor_graph.py` | No-op regression + engaged (SFX on/off) graph tests | Modify |
| `tests/test_smm_render_pipeline.py` | `render_brief` threading + override test | Modify |
| `tests/test_smm_cli.py` | CLI arg parsing test | Modify |
| `tests/test_smm_orchestrator.py` | Persistence-through-`reel` test | Modify |
| `tests/integration/test_smm_compose_real.py` | `RUN_FFMPEG` duration smoke | Modify |
| `src/smm/specs/06-compositor.md`, `CLAUDE.md`, `docs/adr/016-*.md` | Docs | Modify/Create |

---

## Task 1: Add `speedup` field to `CompositorConfig` + deserialize

**Files:**
- Modify: `src/smm/brief.py:132-139` (dataclass), `src/smm/brief.py:190-197` (`_brief_from_dict`)
- Test: `tests/test_smm_brief.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_smm_brief.py`:

```python
def test_compositor_speedup_defaults_to_one():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    assert b.compositor.speedup == 1.0


def test_compositor_speedup_roundtrips(tmp_path):
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.compositor.speedup = 1.5
    out = tmp_path / "rt.yaml"
    save_brief(b, out)
    b2 = load_brief(out)
    assert b2.compositor.speedup == 1.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smm_brief.py::test_compositor_speedup_defaults_to_one tests/test_smm_brief.py::test_compositor_speedup_roundtrips -v`
Expected: FAIL — `AttributeError: 'CompositorConfig' object has no attribute 'speedup'`

- [ ] **Step 3: Add the field**

In `src/smm/brief.py`, in `class CompositorConfig` (after the `model_pool_size` line):

```python
@dataclass
class CompositorConfig:
    model_row: ModelRowConfig = field(default_factory=ModelRowConfig)
    transitions: TransitionsConfig = field(default_factory=TransitionsConfig)
    sfx: SfxConfig = field(default_factory=SfxConfig)
    transition_s: float = 0.6
    model_pool_size: int = 12  # FB3: per-segment cutout pool size; 4 are sampled.
    speedup: float = 1.0  # Global reel speedup (opt-in). 1.0 = off (no retime).
    outro_template: OutroTemplateConfig = field(default_factory=OutroTemplateConfig)
```

In `_brief_from_dict`, in the `CompositorConfig(...)` construction, add the `speedup` kwarg (after `model_pool_size=`):

```python
    compositor = CompositorConfig(
        model_row=ModelRowConfig(**comp_d.get("model_row", {})),
        transitions=TransitionsConfig(**comp_d.get("transitions", {})),
        sfx=SfxConfig(**comp_d.get("sfx", {})),
        transition_s=float(comp_d.get("transition_s", 0.6)),
        model_pool_size=int(comp_d.get("model_pool_size", 12)),
        speedup=float(comp_d.get("speedup", 1.0)),
        outro_template=OutroTemplateConfig(**ot_kwargs),
    )
```

(`save_brief` uses `dataclasses.asdict`, so serialization is automatic.)

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_smm_brief.py::test_compositor_speedup_defaults_to_one tests/test_smm_brief.py::test_compositor_speedup_roundtrips -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/smm/brief.py tests/test_smm_brief.py
git commit -m "feat(smm): add compositor.speedup brief field (default 1.0)"
```

---

## Task 2: Validate `speedup` domain in `validate_brief`

**Files:**
- Modify: `src/smm/brief.py:243-245` (insert after the empty-segments check)
- Test: `tests/test_smm_brief.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_smm_brief.py`:

```python
def test_validate_brief_speedup_above_max_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.compositor.speedup = 2.5
    with pytest.raises(BriefValidationError, match="speedup"):
        validate_brief(b, palette=load_palette(),
                        srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_speedup_below_one_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.compositor.speedup = 0.8
    with pytest.raises(BriefValidationError, match="speedup"):
        validate_brief(b, palette=load_palette(),
                        srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_speedup_in_range_ok():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.compositor.speedup = 1.5
    validate_brief(b, palette=load_palette(),
                   srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smm_brief.py -k speedup -v`
Expected: the two `*_raises` tests FAIL (no exception raised)

- [ ] **Step 3: Add the validation**

In `src/smm/brief.py`, in `validate_brief`, immediately after the `if not brief.segments:` block:

```python
    if not brief.segments:
        raise BriefValidationError("brief has no segments")

    sp = brief.compositor.speedup
    if not (1.0 <= sp <= 2.0):
        raise BriefValidationError(
            f"compositor.speedup must be in [1.0, 2.0]; got {sp!r} "
            f"(values >2.0 exceed single-atempo exactness; <1.0 slow-down "
            f"is out of scope)"
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_smm_brief.py -k speedup -v`
Expected: PASS (all five speedup tests)

- [ ] **Step 5: Commit**

```bash
git add src/smm/brief.py tests/test_smm_brief.py
git commit -m "feat(smm): validate compositor.speedup in [1.0, 2.0]"
```

---

## Task 3: Add `speedup` post-process seam to `build_compose_argv`

This is the load-bearing task. The seam is applied to the assembled `fc` string and the `-map` targets — `build_filter_complex` is NOT touched.

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py:600-618` (signature), `:763-775` (cmd assembly)
- Test: `tests/test_smm_compositor_graph.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_smm_compositor_graph.py`:

```python
def _argv_compose(brief, specs, **kw):
    n = len(specs)
    return build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=[Path(f"/tmp/lc_{i}.png") for i in range(n)],
        right_card_overlays=[Path(f"/tmp/rc_{i}.png") for i in range(n)],
        caption_overlays=[Path(f"/tmp/cap_{i}.png") for i in range(n)],
        models_row_overlays=[Path(f"/tmp/mr_{i}.png") for i in range(n)],
        out=Path("/tmp/o.mp4"), transition_s=0.4, blur_sigma=24, fps=25, **kw,
    )


def test_speedup_default_is_byte_identical_noop():
    """speedup=1.0 (default) must not alter argv or filter_complex at all."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    base_cmd, _ = _argv_compose(brief, specs)
    same_cmd, _ = _argv_compose(brief, specs, speedup=1.0)
    assert base_cmd == same_cmd
    fc = base_cmd[base_cmd.index("-filter_complex") + 1]
    assert "setpts=PTS/" not in fc and "atempo=" not in fc
    assert "[voutspd]" not in base_cmd and "[aoutspd]" not in base_cmd


def test_speedup_engaged_sfx_off_appends_video_and_bg_audio_retime():
    """SFX off: audio is raw {bg_idx}:a:0 — must inject an atempo filter."""
    brief = load_brief(FIX / "sample_brief.yaml")
    brief.compositor.sfx.enabled = False
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    cmd, inputs = _argv_compose(brief, specs, speedup=1.5)
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert fc.endswith(
        f";[vout]setpts=PTS/1.5[voutspd];[{inputs.bg_idx}:a:0]atempo=1.5[aoutspd]"
    )
    map_idxs = [i for i, t in enumerate(cmd) if t == "-map"]
    assert cmd[map_idxs[0] + 1] == "[voutspd]"
    assert cmd[map_idxs[1] + 1] == "[aoutspd]"


def test_speedup_engaged_sfx_on_retimes_aout():
    """SFX on: [aout] exists — retime it, not the raw bg stream."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    cmd, _ = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=[Path(f"/tmp/lc_{i}.png") for i in range(n)],
        right_card_overlays=[Path(f"/tmp/rc_{i}.png") for i in range(n)],
        caption_overlays=[Path(f"/tmp/cap_{i}.png") for i in range(n)],
        models_row_overlays=[Path(f"/tmp/mr_{i}.png") for i in range(n)],
        out=Path("/tmp/o.mp4"), transition_s=0.4, blur_sigma=24, fps=25,
        sfx_paths=[Path("/tmp/s0.wav")], speedup=1.25,
    )
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert fc.endswith(";[vout]setpts=PTS/1.25[voutspd];[aout]atempo=1.25[aoutspd]")
    map_idxs = [i for i, t in enumerate(cmd) if t == "-map"]
    assert cmd[map_idxs[0] + 1] == "[voutspd]"
    assert cmd[map_idxs[1] + 1] == "[aoutspd]"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_smm_compositor_graph.py -k speedup -v`
Expected: FAIL — `build_compose_argv() got an unexpected keyword argument 'speedup'`

- [ ] **Step 3: Add `speedup` param + the post-process seam**

In `src/smm/compositor/ffmpeg_graph.py`, add `speedup` to the `build_compose_argv` signature (after `outro_caption_srt_path`):

```python
    sfx_volume_db: float = -10.0,
    outro_caption_srt_path: str | None = None,
    speedup: float = 1.0,
) -> tuple[list[str], FilterInputs]:
```

Replace the `cmd = [ ... ]` block at the end of `build_compose_argv` with:

```python
    # Global reel speedup (opt-in, default 1.0 = no-op so the emitted graph
    # and argv stay byte-identical to the pre-feature output). Applied as a
    # post-process on the assembled filter_complex + -map targets; never
    # inside build_filter_complex (keeps all baseline fixtures green).
    # Mirrors format-2's proven setpts=PTS/SPEED + atempo=SPEED mechanism.
    v_map = "[vout]"
    a_map = "[aout]" if sfx_paths else f"{bg_idx}:a:0"
    if speedup != 1.0:
        fc = fc + f";[vout]setpts=PTS/{speedup:g}[voutspd]"
        v_map = "[voutspd]"
        if sfx_paths:
            # SFX on: [aout] (the amix) exists in fc — retime it.
            fc = fc + f";[aout]atempo={speedup:g}[aoutspd]"
        else:
            # SFX off: no audio filter exists; audio is the raw bg stream.
            # Inject an atempo so the retimed map target is valid.
            fc = fc + f";[{bg_idx}:a:0]atempo={speedup:g}[aoutspd]"
        a_map = "[aoutspd]"

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-stats",
        *args,
        "-filter_complex", fc,
        "-map", v_map,
        "-map", a_map,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out),
    ]
    return cmd, inputs
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_smm_compositor_graph.py -k speedup -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Run the full graph suite for the byte-identical regression guard**

Run: `pytest tests/test_smm_compositor_graph.py tests/test_smm_compositor_sfx.py -q`
Expected: PASS (all existing snapshots — `expected_compose_argv.txt`, `expected_filter_complex*.txt` — unchanged)

- [ ] **Step 6: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "feat(smm): speedup post-process seam in build_compose_argv (1.0 = byte-identical no-op)"
```

---

## Task 4: Thread `speedup` through `compose()`

**Files:**
- Modify: `src/smm/compositor/ffmpeg_graph.py:778-794` (`compose` signature), `:900-913` (`build_compose_argv` call)
- Test: `tests/test_smm_compositor_graph.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_smm_compositor_graph.py`:

```python
def test_compose_passes_speedup_to_argv(monkeypatch):
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    fake = _FakeSubprocess()
    import smm.compositor.ffmpeg_graph as fg
    monkeypatch.setattr(fg.subprocess, "run", fake.run)
    fg.compose(
        brief=brief, srt_cues=cues, matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=[Path(f"/tmp/lc_{i}.png") for i in range(n)],
        right_card_overlays=[Path(f"/tmp/rc_{i}.png") for i in range(n)],
        caption_overlays=[Path(f"/tmp/cap_{i}.png") for i in range(n)],
        models_row_overlays=[Path(f"/tmp/mr_{i}.png") for i in range(n)],
        out=Path("/tmp/o.mp4"), speedup=1.5,
    )
    cmd = fake.calls[0]
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "setpts=PTS/1.5[voutspd]" in fc
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smm_compositor_graph.py::test_compose_passes_speedup_to_argv -v`
Expected: FAIL — `compose() got an unexpected keyword argument 'speedup'`

- [ ] **Step 3: Add `speedup` to `compose` and forward it**

In `src/smm/compositor/ffmpeg_graph.py`, add to the `compose` signature (after `sfx_dir`):

```python
    fps: int = 25,
    sfx_dir: Path | None = None,
    speedup: float = 1.0,
) -> Path:
```

In the `build_compose_argv(...)` call inside `compose`, add `speedup=speedup` (after `outro_caption_srt_path=outro_caption_srt_path,`):

```python
        out=out, transition_s=transition_s, blur_sigma=blur_sigma, fps=fps,
        outro_caption_srt_path=outro_caption_srt_path,
        speedup=speedup,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_smm_compositor_graph.py::test_compose_passes_speedup_to_argv -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py
git commit -m "feat(smm): thread speedup through compose()"
```

---

## Task 5: `render_brief` reads `brief.compositor.speedup` + `speedup_override`

**Files:**
- Modify: `src/smm/render_pipeline.py:162-170` (signature), `:324-336` (`compose` call)
- Test: `tests/test_smm_render_pipeline.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_smm_render_pipeline.py` (uses the same fixture style as the file's existing tests — inspect the top of that file for its `FIX`/recolor-stub fixtures and reuse them; the assertion below only needs to capture the `compose` kwargs):

```python
def test_render_brief_forwards_speedup_from_brief(tmp_path, monkeypatch):
    import smm.render_pipeline as rp
    captured = {}

    def _fake_compose(**kw):
        captured.update(kw)
        return kw["out"]

    monkeypatch.setattr(rp, "compose", _fake_compose)
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: None)
    bp = _write_brief_with(tmp_path, speedup=1.5)  # helper: see Step 3 note
    rp.render_brief(bp, tmp_path / "o.mp4",
                    recolor_fn=lambda b, c, n: _stub_cutouts(n))
    assert captured["speedup"] == 1.5


def test_render_brief_speedup_override_beats_brief(tmp_path, monkeypatch):
    import smm.render_pipeline as rp
    captured = {}
    monkeypatch.setattr(rp, "compose",
                        lambda **kw: captured.update(kw) or kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: None)
    bp = _write_brief_with(tmp_path, speedup=1.5)
    rp.render_brief(bp, tmp_path / "o.mp4", speedup_override=1.25,
                    recolor_fn=lambda b, c, n: _stub_cutouts(n))
    assert captured["speedup"] == 1.25


def test_render_brief_rejects_out_of_range_override(tmp_path, monkeypatch):
    import smm.render_pipeline as rp
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: None)
    bp = _write_brief_with(tmp_path, speedup=1.0)
    with pytest.raises(RuntimeError, match="speedup must be in"):
        rp.render_brief(bp, tmp_path / "o.mp4", speedup_override=3.0,
                        recolor_fn=lambda b, c, n: _stub_cutouts(n))
```

(Add `import pytest` to the test file if not already present.)

Note: `_write_brief_with` / `_stub_cutouts` — reuse the existing brief-writing and recolor-stub helpers already present in `tests/test_smm_render_pipeline.py` (the file already stubs `recolor_fn` and writes briefs from the `sample_brief.yaml` fixture). If no `_write_brief_with` helper exists, copy `FIX/"sample_brief.yaml"`, parse its YAML, set `compositor.speedup`, and re-dump — mirroring the in-place brief mutation pattern used in `tests/integration/test_smm_compose_real.py::test_phase2_compose_renders_with_directional_transitions`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smm_render_pipeline.py -k speedup -v`
Expected: FAIL — `render_brief() got an unexpected keyword argument 'speedup_override'`

- [ ] **Step 3: Add `speedup_override` param + forward effective value**

In `src/smm/render_pipeline.py`, add to the `render_brief` signature (after `recolor_fn`):

```python
    legacy_rng: bool = False,
    recolor_fn: RecolorFn | None = None,
    speedup_override: float | None = None,
) -> Path:
```

Compute and range-check the effective speedup *before* the matte/overlay work (the CLI override bypasses `validate_brief`, which only sees the persisted brief value — this is the single chokepoint that covers both paths). Add this immediately after `validate_brief(...)` succeeds in `render_brief`:

```python
    effective_speedup = (
        speedup_override
        if speedup_override is not None
        else brief.compositor.speedup
    )
    if not (1.0 <= effective_speedup <= 2.0):
        raise RuntimeError(
            f"speedup must be in [1.0, 2.0]; got {effective_speedup!r}"
        )
```

Then in the `compose(...)` call, pass `effective_speedup`:

```python
    try:
        compose(
            brief=brief, srt_cues=cues,
            matted_speaker=matted_tmp,
            left_card_overlays=left_card_paths,
            right_card_overlays=right_card_paths,
            caption_overlays=caption_paths,
            models_row_overlays=models_row_paths,
            outro_clothes_overlays=outro_clothes_paths if has_outro else None,
            outro_quiz_overlays=outro_quiz_paths if has_outro else None,
            out=out_path, fps=FPS,
            transition_s=brief.compositor.transition_s,
            speedup=effective_speedup,
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_smm_render_pipeline.py -k speedup -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/smm/render_pipeline.py tests/test_smm_render_pipeline.py
git commit -m "feat(smm): render_brief honors brief.compositor.speedup + speedup_override"
```

---

## Task 6: `smm render --speedup` CLI wiring

**Files:**
- Modify: `src/smm/cli.py:12-21` (`p_render` args), `src/smm/cli_render.py:17-22` (call)
- Test: `tests/test_smm_cli.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_smm_cli.py` (mirror the existing arg-parsing test style in that file; if the file invokes `main` with a mocked handler, capture `args.speedup`):

```python
def test_render_parser_accepts_speedup():
    import argparse
    from smm.cli import main  # noqa: F401
    parser = argparse.ArgumentParser()
    # Build the same parser the CLI builds and parse a render invocation.
    # Simplest: call main with a patched render_cmd capturing args.
    import smm.cli_render as cr
    captured = {}
    orig = cr.render_cmd
    cr.render_cmd = lambda a: captured.update(vars(a)) or 0
    try:
        from smm.cli import main as cli_main
        cli_main(["render", "b.yaml", "-o", "o.mp4", "--speedup", "1.5"])
    finally:
        cr.render_cmd = orig
    assert captured["speedup"] == 1.5


def test_render_parser_speedup_defaults_to_one():
    import smm.cli_render as cr
    captured = {}
    orig = cr.render_cmd
    cr.render_cmd = lambda a: captured.update(vars(a)) or 0
    try:
        from smm.cli import main as cli_main
        cli_main(["render", "b.yaml", "-o", "o.mp4"])
    finally:
        cr.render_cmd = orig
    assert captured["speedup"] == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smm_cli.py -k speedup -v`
Expected: FAIL — `KeyError: 'speedup'`

- [ ] **Step 3: Add the arg + pass it through**

In `src/smm/cli.py`, in the `p_render` block (after the `--legacy-rng` argument):

```python
    p_render.add_argument(
        "--speedup", type=float, default=1.0,
        help="Global reel speedup multiplier (1.0=off, max 2.0). "
             "Overrides compositor.speedup in the brief for this render.",
    )
```

In `src/smm/cli_render.py`, pass it to `render_brief`:

```python
        out = render_brief(
            args.brief, args.out,
            rebuild_matte=args.rebuild_matte,
            rebuild_overlays=args.rebuild_overlays,
            legacy_rng=args.legacy_rng,
            speedup_override=args.speedup,
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_smm_cli.py -k speedup -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/smm/cli.py src/smm/cli_render.py tests/test_smm_cli.py
git commit -m "feat(smm): smm render --speedup flag (overrides brief value)"
```

---

## Task 7: `smm reel --speedup` → orchestrator → persisted brief

**Files:**
- Modify: `src/smm/cli.py:46-84` (`p_reel` args), `src/smm/cli_reel.py:20-34` (call), `src/smm/orchestrator.py:333-348` (`reel` sig), `:130-149` (`_assemble_brief` sig), `:212-216` (`CompositorConfig`), and the `_assemble_brief(...)` call inside `reel`'s `stage_extract` (~`:536-552`)
- Test: `tests/test_smm_orchestrator.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_smm_orchestrator.py` (reuse the file's existing `_assemble_brief` test helpers/fixtures — that file already constructs `ExtractionResult` + source metadata for `_assemble_brief`):

```python
def test_assemble_brief_persists_speedup():
    from smm.orchestrator import _assemble_brief
    b = _assemble_brief(
        **_assemble_kwargs(),  # existing helper in this test file
        speedup=1.5,
    )
    assert b.compositor.speedup == 1.5


def test_assemble_brief_speedup_defaults_to_one():
    from smm.orchestrator import _assemble_brief
    b = _assemble_brief(**_assemble_kwargs())
    assert b.compositor.speedup == 1.0
```

If `_assemble_kwargs` does not already exist, build the kwargs inline from the existing `_assemble_brief` call in the nearest existing orchestrator test (copy its argument construction).

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smm_orchestrator.py -k speedup -v`
Expected: FAIL — `_assemble_brief() got an unexpected keyword argument 'speedup'`

- [ ] **Step 3: Thread `speedup` through reel → _assemble_brief → CompositorConfig**

In `src/smm/orchestrator.py`, add `speedup: float = 1.0` to the `reel` signature (after `sfx_enabled: bool = True,`):

```python
    transition_style: str = DEFAULT_TRANSITION_STYLE,
    sfx_enabled: bool = True,
    speedup: float = 1.0,
) -> Path:
```

Add `speedup: float = 1.0` to the `_assemble_brief` signature (after `sfx_enabled: bool = True,`):

```python
    transitions: TransitionsConfig | None = None,
    sfx_enabled: bool = True,
    speedup: float = 1.0,
) -> Brief:
```

In `_assemble_brief`, set it on the `CompositorConfig`:

```python
        compositor=CompositorConfig(
            outro_template=outro_template,
            transitions=transitions if transitions is not None else _DEMO_TRANSITIONS,
            sfx=SfxConfig(enabled=sfx_enabled),
            speedup=speedup,
        ),
```

In `reel`'s `stage_extract`, where `_assemble_brief(...)` is called, add `speedup=speedup,` to that call (alongside the existing `transitions=...`, `sfx_enabled=...` kwargs).

In `src/smm/cli.py`, in the `p_reel` block (after `--no-sfx`):

```python
    p_reel.add_argument(
        "--speedup", type=float, default=1.0,
        help="Global reel speedup multiplier (1.0=off, max 2.0). "
             "Persisted into the generated brief.yaml.",
    )
```

In `src/smm/cli_reel.py`, pass it into `reel(...)`:

```python
            transition_style=getattr(args, "transition_style", "slides"),
            sfx_enabled=not getattr(args, "no_sfx", False),
            speedup=getattr(args, "speedup", 1.0),
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_smm_orchestrator.py -k speedup -v`
Expected: PASS

- [ ] **Step 5: Run the SMM suite to confirm no regressions**

Run: `pytest tests/ -k smm -q`
Expected: PASS (no failures; existing baselines unchanged)

- [ ] **Step 6: Commit**

```bash
git add src/smm/cli.py src/smm/cli_reel.py src/smm/orchestrator.py tests/test_smm_orchestrator.py
git commit -m "feat(smm): smm reel --speedup persists into generated brief.yaml"
```

---

## Task 8: `RUN_FFMPEG` duration smoke

**Files:**
- Modify: `tests/integration/test_smm_compose_real.py`

- [ ] **Step 1: Write the gated smoke test**

Add to `tests/integration/test_smm_compose_real.py`:

```python
def _ffprobe_duration(p: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(p)]
    )
    return float(out.strip())


def test_speedup_shrinks_output_duration(tmp_path):
    """speedup=1.5 → output ≈ baseline_duration / 1.5; A/V durations aligned."""
    if not Path("assets/full_sample.mp4").exists():
        pytest.skip("assets/full_sample.mp4 not available; smoke requires it")
    from smm.render_pipeline import render_brief

    base_out = tmp_path / "base.mp4"
    render_brief(FIX / "sample_brief.yaml", base_out,
                 rebuild_overlays=True, legacy_rng=True)
    base_dur = _ffprobe_duration(base_out)

    fast_out = tmp_path / "fast.mp4"
    render_brief(FIX / "sample_brief.yaml", fast_out,
                 rebuild_overlays=True, legacy_rng=True, speedup_override=1.5)
    fast_dur = _ffprobe_duration(fast_out)

    # Output should be ~1.5x shorter (allow 0.3s tolerance for -shortest /
    # frame-boundary rounding). If this fails wide, the spec's optional
    # `-t input_duration/speedup` belt-and-suspenders is required.
    assert abs(fast_dur - base_dur / 1.5) < 0.3, (
        f"base={base_dur:.3f}s fast={fast_dur:.3f}s "
        f"expected≈{base_dur / 1.5:.3f}s"
    )
    # A/V stay aligned: video & audio stream durations within 0.2s.
    streams = _ffprobe_streams(fast_out)
    durs = [float(s["duration"]) for s in streams if "duration" in s]
    assert max(durs) - min(durs) < 0.2, f"A/V drift: {durs}"
```

- [ ] **Step 2: Run the smoke (gated)**

Run: `RUN_FFMPEG=1 pytest tests/integration/test_smm_compose_real.py::test_speedup_shrinks_output_duration -v`
Expected: PASS. If the duration assertion fails by a wide margin (> ~0.5s), STOP and add `-t` per the spec's documented fallback: in `build_compose_argv`, when `speedup != 1.0`, also append `"-t", f"{input_duration/speedup:.3f}"` — but only after confirming the smoke proves it necessary (do not add `-t` speculatively).

- [ ] **Step 3: Commit**

```bash
git add tests/integration/test_smm_compose_real.py
git commit -m "test(smm): RUN_FFMPEG speedup duration + A/V-sync smoke"
```

---

## Task 9: Documentation + ADR-016

**Files:**
- Modify: `src/smm/specs/06-compositor.md`, `CLAUDE.md`
- Create: `docs/adr/016-smm-reel-speedup-graph-postprocess.md`

- [ ] **Step 1: Update sub-spec 06**

In `src/smm/specs/06-compositor.md`, add a section documenting: the `compositor.speedup` field (default 1.0, range [1.0, 2.0]); the post-process seam in `build_compose_argv` (after `build_filter_complex`); the two audio cases (SFX-on `[aout]` retime vs SFX-off raw `{bg_idx}:a:0` injected atempo); and that `speedup=1.0` is a byte-identical no-op preserving all baselines.

- [ ] **Step 2: Update CLAUDE.md**

In `CLAUDE.md`, under the SMM CLI examples, add `--speedup` to the `render`/`reel` lines and note in the speed-knob context that `audio_speedup` is superseded by `compositor.speedup` (the clean final-graph retime; not removed, just no longer the recommended path — cross-reference the spec).

- [ ] **Step 3: Write ADR-016**

Create `docs/adr/016-smm-reel-speedup-graph-postprocess.md`:

```markdown
# ADR-016: SMM standard-reel speedup as filter-graph post-process

## Status
Accepted — 2026-05-19

## Context
The standard color-combos reel had no global speedup. format-2 already uses a
hardcoded SPEED=1.25 baked into its single filter_complex pass. We wanted a
configurable, opt-in equivalent for the standard reel without destabilising the
most baseline-sensitive code in the SMM tree (build_filter_complex and its
snapshot fixtures), and without the generational quality loss of a second
re-encode pass.

## Decision
Apply the retime (`setpts=PTS/speedup` on `[vout]`, `atempo=speedup` on the
mixed audio) as a post-process on the assembled filter_complex string and the
`-map` targets inside `build_compose_argv`, *after* `build_filter_complex`
returns. `build_filter_complex` is never modified. `speedup == 1.0` (default)
appends nothing and changes no map target, so the emitted graph and argv are
byte-identical to the pre-feature output — every existing baseline stays green.
Audio has two cases: SFX-on retimes the existing `[aout]` amix; SFX-off injects
an `atempo` on the otherwise-raw `{bg_idx}:a:0` stream. Scope is standard reel
only; format-2's frame-verified SPEED constant is deliberately left untouched.
The mid-pipeline `audio_speedup` (atempo in silence_trim) is superseded by this.

## Consequences
- Single ffmpeg pass, no second re-encode, no quality loss; captions/SFX/
  transitions retime uniformly and stay in A/V sync for free.
- The 1.0 no-op gate is load-bearing for baseline safety and is regression-
  guarded by `test_speedup_default_is_byte_identical_noop`.
- `-shortest`-only duration bounding is verified by a RUN_FFMPEG smoke; an
  optional `-t input_duration/speedup` is documented as a fallback if drift
  is observed (not added speculatively).
- Domain restricted to [1.0, 2.0] (single-atempo exactness; no slow-down).
```

- [ ] **Step 4: Commit**

```bash
git add src/smm/specs/06-compositor.md CLAUDE.md docs/adr/016-smm-reel-speedup-graph-postprocess.md
git commit -m "docs(smm): ADR-016 + spec-06 + CLAUDE.md for reel speedup"
```

---

## Final Verification

- [ ] Run the full SMM suite: `pytest tests/ -k smm -q` — expect all green, no baseline fixture changes.
- [ ] Run the gated smoke: `RUN_FFMPEG=1 pytest tests/integration/test_smm_compose_real.py -k speedup -v` — expect PASS.
- [ ] `git log --oneline` shows 9 focused commits.
- [ ] Confirm `git diff main -- tests/fixtures/smm/expected_compose_argv.txt tests/fixtures/smm/expected_filter_complex*.txt tests/fixtures/smm_format2_compositor/` is **empty** (no baseline drift).
```
