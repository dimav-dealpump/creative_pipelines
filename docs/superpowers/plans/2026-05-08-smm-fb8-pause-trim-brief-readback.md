# SMM FB8 — Pause-Trim Defaults + Brief Readback Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut shorter pauses by default (`min_silence_s` 0.4 → 0.2) and let the orchestrator pick up brief-recorded trim parameters on re-runs (currently it writes them but doesn't read them).

**Architecture:** The brief already has `Brief.trim: TrimConfig` (with `silence_threshold_db`, `silence_min_s`, `audio_speedup`). The orchestrator currently records these *after* the trim but never reads them *before* the trim. We close that loop: when a brief exists at the canonical path, the orchestrator reads its `trim` block and uses those values; CLI flags still win. The default for `silence_min_s` flips from 0.4 → 0.2 in the one source of truth.

**Tech Stack:** Python 3.11, Pydantic v2 (Settings), pytest, ffmpeg-via-subprocess.

**Spec:** [docs/superpowers/specs/2026-05-08-smm-demo-bundle-2-design.md](../specs/2026-05-08-smm-demo-bundle-2-design.md), Feature 2.

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `src/smm/source_prep/silence_trim.py` | `trim_silence` function + defaults | Modify default `min_silence_s` 0.4 → 0.2 |
| `src/smm/brief.py` | `TrimConfig` defaults | Modify default `silence_min_s` 0.4 → 0.2 |
| `src/smm/orchestrator.py` | `reel()` brief-readback | Modify (read brief.trim before trim runs) |
| `tests/test_smm_silence_trim.py` | Default value assertions | Modify (0.4 → 0.2) |
| `tests/test_smm_orchestrator.py` | New brief-readback tests | Add 2 new tests |
| `tests/test_smm_brief.py` | TrimConfig default assertions | Modify (0.4 → 0.2) if any |

---

## Pre-flight: Verify current state

The spec was written assuming `silence_min_s` was a function-level default only. Reality (verified during planning): `Brief.trim.silence_min_s` already exists with default `0.4`, and orchestrator writes it after trim. The remaining work is smaller than the spec implied — defaults change + readback wiring.

- [ ] **Step 0.1: Verify the existing schema**

```bash
poetry run python -c "from smm.brief import TrimConfig; c = TrimConfig(); print(c.silence_min_s, c.silence_threshold_db, c.audio_speedup)"
```

Expected output: `0.4 -30.0 1.0`. If anything else, the schema diverged from the spec — STOP and consult before continuing.

---

## Task 1: Change default min_silence_s in silence_trim.py

**Files:**
- Modify: `src/smm/source_prep/silence_trim.py:358-359` (function default)

- [ ] **Step 1.1: Read the current function signature**

```bash
sed -n '352,365p' src/smm/source_prep/silence_trim.py
```

You should see `def trim_silence(... min_silence_s: float = 0.4, ...)`.

- [ ] **Step 1.2: Change the default to 0.2**

In `src/smm/source_prep/silence_trim.py`, locate the `trim_silence` function definition and change:

```python
    min_silence_s: float = 0.4,
```

to:

```python
    min_silence_s: float = 0.2,
```

- [ ] **Step 1.3: Run silence_trim tests to find what breaks**

```bash
poetry run pytest tests/test_smm_silence_trim.py -v
```

Expected: any test that explicitly asserts `min_silence_s=0.4` now fails. The most likely casualties:
- `tests/test_smm_silence_trim.py:313` and `:338` — these pass `min_silence_s=0.4` explicitly to `trim_silence`, so they're test-fixtures and continue to pass without change.
- Any test that calls `trim_silence(...)` without specifying `min_silence_s` and asserts behavior tied to the old default → update the test to assert the new default OR pass `min_silence_s=0.4` explicitly to preserve the old behavior the test actually exercises.

- [ ] **Step 1.4: Update assertions to match the new default**

For each failing test, decide between (a) explicitly passing `min_silence_s=0.4` to keep the test's intent, or (b) updating the assertion to the new default. Prefer (a) — it preserves the test's intent.

- [ ] **Step 1.5: Run silence_trim tests again**

```bash
poetry run pytest tests/test_smm_silence_trim.py -v
```

Expected: ALL PASS.

- [ ] **Step 1.6: Commit**

```bash
git add src/smm/source_prep/silence_trim.py tests/test_smm_silence_trim.py
git commit -m "feat(smm): FB8 default min_silence_s 0.4 -> 0.2"
```

---

## Task 2: Change default silence_min_s in TrimConfig

**Files:**
- Modify: `src/smm/brief.py:48` (`TrimConfig.silence_min_s`)

- [ ] **Step 2.1: Update the dataclass default**

In `src/smm/brief.py`, find:

```python
@dataclass
class TrimConfig:
    applied: bool = False
    silence_threshold_db: float = -30.0
    silence_min_s: float = 0.4
```

Change the third line:

```python
    silence_min_s: float = 0.2
```

- [ ] **Step 2.2: Run brief tests**

```bash
poetry run pytest tests/test_smm_brief.py -v
```

Expected: any test that asserts `TrimConfig().silence_min_s == 0.4` fails. Update those to `0.2`.

- [ ] **Step 2.3: Verify**

```bash
poetry run pytest tests/test_smm_brief.py -v
```

Expected: ALL PASS.

- [ ] **Step 2.4: Commit**

```bash
git add src/smm/brief.py tests/test_smm_brief.py
git commit -m "feat(smm): FB8 default TrimConfig.silence_min_s 0.4 -> 0.2"
```

---

## Task 3: Add brief-readback test for the orchestrator (red)

**Files:**
- Test: `tests/test_smm_orchestrator.py` (new test)

- [ ] **Step 3.1: Add the failing test**

Append this to `tests/test_smm_orchestrator.py`:

```python
def test_reel_reads_audio_speedup_from_existing_brief(monkeypatch, tmp_path):
    """FB8: when brief.yaml exists at canonical path, orchestrator uses brief.trim
    values for the trim instead of CLI defaults.
    """
    import yaml
    from smm import orchestrator
    from smm.brief import TrimConfig

    # Stub out HeyGen + extract + render so the orchestrator only exercises
    # the trim-readback path. We capture the audio_speedup that flows into
    # silence_trim.
    captured: dict = {}

    def fake_render_source(*args, **kwargs):
        # Just create the input mp4 + srt that trim_silence expects.
        run_dir = kwargs["run_dir"]
        run_dir.mkdir(parents=True, exist_ok=True)
        mp4 = run_dir / "source.mp4"
        srt = run_dir / "source.srt"
        mp4.write_bytes(b"")
        srt.write_text("")
        return {"video_path": mp4, "srt_path": srt}

    def fake_trim_silence(*, src_video, src_srt, out_video, out_srt, **kwargs):
        captured["trim_kwargs"] = kwargs
        # Touch outputs so downstream stages don't error on missing files.
        out_video.write_bytes(b"")
        out_srt.write_text("")
        from smm.source_prep.silence_trim import TrimResult
        return TrimResult(
            trimmed_video=out_video, retimed_srt=out_srt, removed_total_s=0.0,
            kept_speech_s=10.0, applied_audio_speedup=kwargs.get("audio_speedup", 1.0),
        )

    def fake_extract(*args, **kwargs):
        # Write a brief stub
        run_dir = kwargs.get("run_dir") or args[-1]
        brief_path = run_dir / "brief.yaml"
        brief_path.write_text(yaml.safe_dump({"segments": [], "outro": None}))
        return brief_path

    monkeypatch.setattr(orchestrator, "render_source", fake_render_source)
    monkeypatch.setattr(orchestrator, "trim_silence", fake_trim_silence)
    monkeypatch.setattr(orchestrator, "extract_brief", fake_extract)
    monkeypatch.setattr(orchestrator, "render_brief", lambda *a, **kw: kw["out_path"])

    # Pre-create a brief.yaml at the canonical path with audio_speedup=1.25
    run_dir = tmp_path / "2026-05-08_test"
    run_dir.mkdir()
    pre_existing_brief = run_dir / "brief.yaml"
    brief_data = {
        "trim": {
            "applied": True,
            "silence_threshold_db": -25.0,
            "silence_min_s": 0.15,
            "audio_speedup": 1.25,
        },
    }
    pre_existing_brief.write_text(yaml.safe_dump(brief_data))

    orchestrator.reel(
        script_path=tmp_path / "script.txt",
        out_path=tmp_path / "out.mp4",
        avatar_id="a", voice_id="b", run_dir=run_dir,
        # NO explicit audio_speedup CLI arg — should fall back to brief value.
    )

    assert captured["trim_kwargs"]["audio_speedup"] == 1.25, (
        f"orchestrator did not read audio_speedup from existing brief.trim; "
        f"got {captured['trim_kwargs'].get('audio_speedup')!r}"
    )
    assert captured["trim_kwargs"]["min_silence_s"] == 0.15
    assert captured["trim_kwargs"]["threshold_db"] == -25.0
```

- [ ] **Step 3.2: Run the test to verify it fails**

```bash
poetry run pytest tests/test_smm_orchestrator.py::test_reel_reads_audio_speedup_from_existing_brief -v
```

Expected: FAIL. The orchestrator currently does NOT consult an existing brief before running trim — it uses CLI defaults exclusively.

- [ ] **Step 3.3: Commit the failing test**

```bash
git add tests/test_smm_orchestrator.py
git commit -m "test(smm): FB8 add failing test for brief.trim readback"
```

---

## Task 4: Implement brief readback in the orchestrator

**Files:**
- Modify: `src/smm/orchestrator.py:240-350` (the `reel()` function's pre-trim section)

- [ ] **Step 4.1: Read the current `reel()` flow**

```bash
sed -n '240,350p' src/smm/orchestrator.py
```

Locate the call to `trim_silence` (around line 342-350). Note the variable names used for `audio_speedup`, `silence_threshold_db`, `silence_min_s` — they're function parameters of `reel()`.

- [ ] **Step 4.2: Add a helper to read brief.trim if present**

In `src/smm/orchestrator.py`, near the top of the file (after the existing imports), add:

```python
def _read_existing_brief_trim(run_dir: Path) -> dict[str, float] | None:
    """Return TrimConfig kwargs from <run_dir>/brief.yaml if it exists; else None.

    On parse error or missing 'trim' block, returns None — caller falls back
    to CLI defaults. We deliberately do not raise: re-runs against partial
    state should be tolerant.
    """
    import yaml
    brief_path = run_dir / "brief.yaml"
    if not brief_path.exists():
        return None
    try:
        data = yaml.safe_load(brief_path.read_text()) or {}
    except yaml.YAMLError:
        return None
    trim = data.get("trim")
    if not isinstance(trim, dict):
        return None
    return {
        "min_silence_s": float(trim["silence_min_s"]) if "silence_min_s" in trim else None,
        "threshold_db": float(trim["silence_threshold_db"]) if "silence_threshold_db" in trim else None,
        "audio_speedup": float(trim["audio_speedup"]) if "audio_speedup" in trim else None,
    }
```

- [ ] **Step 4.3: Wire it into `reel()` before the trim**

In the `reel()` function, just before the `trim_silence(...)` call (near line 342-346), insert:

```python
        # FB8: if a brief from a prior partial run exists at the canonical path,
        # use its trim values as the new defaults — CLI args still override.
        brief_trim = _read_existing_brief_trim(run_dir)
        effective_audio_speedup = audio_speedup
        effective_threshold_db = -30.0
        effective_min_silence_s = 0.2
        if brief_trim is not None:
            if audio_speedup == 1.0 and brief_trim["audio_speedup"] is not None:
                effective_audio_speedup = brief_trim["audio_speedup"]
            if brief_trim["threshold_db"] is not None:
                effective_threshold_db = brief_trim["threshold_db"]
            if brief_trim["min_silence_s"] is not None:
                effective_min_silence_s = brief_trim["min_silence_s"]
```

(The "CLI args still override" semantics for `audio_speedup` work because the function signature defaults `audio_speedup=1.0`; we only consult the brief if the caller didn't pass an explicit non-default value. For `threshold_db` and `min_silence_s`, the orchestrator does NOT currently expose CLI flags — we always prefer the brief if present, otherwise use the new 0.2/-30.0 defaults.)

Then change the `trim_silence(...)` call to pass these effective values:

Find:

```python
            trim_silence(
                ...
                audio_speedup=audio_speedup,
                ...
            )
```

Replace with:

```python
            trim_silence(
                ...
                audio_speedup=effective_audio_speedup,
                threshold_db=effective_threshold_db,
                min_silence_s=effective_min_silence_s,
                ...
            )
```

(Preserve all other kwargs that are already there.)

- [ ] **Step 4.4: Run the readback test**

```bash
poetry run pytest tests/test_smm_orchestrator.py::test_reel_reads_audio_speedup_from_existing_brief -v
```

Expected: PASS.

- [ ] **Step 4.5: Run the existing orchestrator tests to verify no regressions**

```bash
poetry run pytest tests/test_smm_orchestrator.py -v
```

Expected: ALL PASS. The existing FB2 tests (`test_reel_threads_audio_speedup_to_trim_silence`, `test_assembled_brief_records_audio_speedup_for_provenance`) should still pass — they create a fresh `run_dir` with no pre-existing brief, so the readback returns `None` and the CLI default is used.

- [ ] **Step 4.6: Commit**

```bash
git add src/smm/orchestrator.py
git commit -m "feat(smm): FB8 orchestrator reads brief.trim on re-run"
```

---

## Task 5: Add CLI-overrides-brief test to lock semantics

**Files:**
- Test: `tests/test_smm_orchestrator.py` (new test)

- [ ] **Step 5.1: Add the test**

Append:

```python
def test_reel_cli_audio_speedup_overrides_existing_brief(monkeypatch, tmp_path):
    """FB8: explicit audio_speedup arg wins over brief.trim.audio_speedup."""
    import yaml
    from smm import orchestrator

    captured: dict = {}

    def fake_render_source(*args, **kwargs):
        run_dir = kwargs["run_dir"]
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "source.mp4").write_bytes(b"")
        (run_dir / "source.srt").write_text("")
        return {"video_path": run_dir / "source.mp4", "srt_path": run_dir / "source.srt"}

    def fake_trim_silence(*, src_video, src_srt, out_video, out_srt, **kwargs):
        captured["trim_kwargs"] = kwargs
        out_video.write_bytes(b""); out_srt.write_text("")
        from smm.source_prep.silence_trim import TrimResult
        return TrimResult(
            trimmed_video=out_video, retimed_srt=out_srt, removed_total_s=0.0,
            kept_speech_s=10.0, applied_audio_speedup=kwargs.get("audio_speedup", 1.0),
        )

    monkeypatch.setattr(orchestrator, "render_source", fake_render_source)
    monkeypatch.setattr(orchestrator, "trim_silence", fake_trim_silence)
    monkeypatch.setattr(orchestrator, "extract_brief",
                        lambda *a, **kw: (kw.get("run_dir") or a[-1]) / "brief.yaml")
    monkeypatch.setattr(orchestrator, "render_brief", lambda *a, **kw: kw["out_path"])

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "brief.yaml").write_text(yaml.safe_dump({
        "trim": {"audio_speedup": 1.25}
    }))

    orchestrator.reel(
        script_path=tmp_path / "s.txt", out_path=tmp_path / "o.mp4",
        avatar_id="a", voice_id="b", run_dir=run_dir, audio_speedup=1.5,
    )

    assert captured["trim_kwargs"]["audio_speedup"] == 1.5, (
        "explicit CLI audio_speedup did not override brief.trim.audio_speedup"
    )
```

- [ ] **Step 5.2: Run the test**

```bash
poetry run pytest tests/test_smm_orchestrator.py::test_reel_cli_audio_speedup_overrides_existing_brief -v
```

Expected: PASS (Task 4's `if audio_speedup == 1.0` guard implements this).

- [ ] **Step 5.3: Commit**

```bash
git add tests/test_smm_orchestrator.py
git commit -m "test(smm): FB8 add CLI-overrides-brief test for audio_speedup"
```

---

## Task 6: Run full SMM suite, fix any incidental fallout, commit

- [ ] **Step 6.1: Full suite**

```bash
poetry run pytest tests/test_smm_*.py
```

Expected: ALL PASS.

- [ ] **Step 6.2: If anything fails, the most likely candidates are**

- A test that asserted the orchestrator's pre-FB8 behavior of always using CLI defaults (no readback). Update such tests to use a fresh `run_dir` without a pre-existing brief so they still exercise the CLI-default path.
- A test that asserts an exact `min_silence_s=0.4` value in some chained config. Update to 0.2.

Each fix lands in its own commit.

- [ ] **Step 6.3: Final verification**

```bash
poetry run pytest tests/test_smm_*.py -v
```

Expected: ALL PASS.

---

## Self-review checklist (before merging)

- [ ] FB8 spec section "Default change" → covered by Tasks 1 + 2
- [ ] FB8 spec section "Brief schema addition" → already in tree (`Brief.trim`); confirmed via Step 0.1
- [ ] FB8 spec section "Wiring" → covered by Tasks 3 + 4
- [ ] FB8 spec section "CLI surface" (priority CLI > brief > default) → covered by Task 5
- [ ] FB8 spec section "Cache invalidation" → no code change needed; behavior preserved through content hashing
- [ ] No placeholders in the merged code
- [ ] `git log --oneline` shows ~7-8 commits, one per task

---

## Out of scope (deferred per spec)

- Allowing `smm render` to re-trim when brief differs from applied. (`render` continues to use the trimmed source as-is.)
- Validation bounds for `silence_min_s`, `silence_threshold_db`, `audio_speedup` (the spec calls for them; existing `_build_filter_complex` already rejects out-of-range `audio_speedup`. Add bounds for the other two only if a real misuse appears.)
- Renaming `Brief.trim` → `Brief.source_prep` — the existing name is fine, the spec used "source_prep" before this plan author found the existing field.
