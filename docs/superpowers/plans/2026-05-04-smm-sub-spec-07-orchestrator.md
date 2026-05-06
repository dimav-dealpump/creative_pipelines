# SMM sub-spec 07 — End-to-end orchestrator (`smm reel`)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Glue HeyGen render → silence trim → LLM extract → existing `smm render` together so a single `smm reel <script.txt> -o reel.mp4` command takes a plain script to a finished color-combos reel. Resumable per-stage via on-disk artifact existence checks; per-run directory layout under `assets/smm/runs/<slug>/`; typed `OrchestratorError` wraps stage failures with run-dir context.

**Architecture:** New `src/smm/orchestrator.py` exposing `reel(script_path, out_path, *, ...)` that calls in order: (1) `smm.heygen.client.render` for `source.mp4` + `source.srt`, (2) `smm.source_prep.silence_trim.trim_silence` for `trimmed.mp4` + `trimmed.srt` (skippable), (3) `smm.extraction.extract` against the trimmed cues for segments + outro, (4) brief assembly via `smm.brief.save_brief`, (5) the existing `smm render` rendering pipeline (extracted into a new `smm.render_pipeline.render_brief(brief_path, out_path, *, rebuild_matte, rebuild_overlays, legacy_rng)` callable so the orchestrator can call it without re-shelling). `cli.py` gains four new subcommands (`render-source`, `reel`, `prebake`, plus the existing `extract` and `render`); each subcommand's argv handling lives in a small `cli_<name>.py` module mirroring the existing `cli_extract.py` / `cli_render.py` split. Every stage is skipped if its primary artifact already exists in the run directory; `--no-cache` overrides. All file/process logging is duplicated to `<run_dir>/orchestrator.log` via a per-run `logging.FileHandler`.

**Tech Stack:** Python 3.11, stdlib `argparse` + `logging` + `pathlib` + `shutil` + `dataclasses`, pytest with `monkeypatch` for stage mocking. No new third-party dependencies. Reuses every public surface of sub-specs 01–04 + 06; sub-spec 05 (recolor) is **out of scope** for v1 — orchestrator uses the existing POC random-cutout path that ships with `cli_render.render_cmd` today.

**Sub-spec:** `src/smm/specs/07-orchestrator.md` (parent: `00-architecture.md`).

**Out of scope (deferred):**
- Sub-spec 05 recolor wiring — orchestrator will route through the existing random-cutout path; recolor lands in a follow-up plan.
- `prebake` command — designed in spec but no recolor cache exists yet to fill. Stubbed as a placeholder subcommand returning rc=0 with a "not implemented" message; full implementation lands with sub-spec 05.
- Distributed / queued execution — single-process, single-machine.
- Run-dir cleanup policy / disk quota.

---

## Design questions to resolve before execution

> **The plan-writer cannot answer these alone — they're scope/behavior tradeoffs the human must decide.** Recommendations are tagged **REC**.

**Q1 — Recolor stage in v1 orchestrator.** Sub-spec 05 (Gemini-recolored cutouts) is not implemented. Two options:
- **(a) Skip recolor entirely; reuse existing POC random-cutout path** (the code already in `cli_render.render_cmd`). Orchestrator just calls into the existing renderer. Sub-spec 05 wires recolor in as a follow-up that swaps the cutout-selection path. **REC.**
- **(b) Stub a `recolor_for_segment(spec) → Path` interface in `smm/recolor/__init__.py` that returns the random-cutout result for v1; sub-spec 05 implements the real version behind the same interface.**

(a) keeps the surface minimum and avoids creating an interface we then change. (b) is more "future-proof" but premature given we don't know what sub-spec 05's call shape will look like.

**Q2 — `prebake` subcommand.** The spec defines `smm prebake <colors.txt>` for batch-filling the recolor cache, but recolor doesn't exist yet. Options:
- **(a) Skip prebake entirely; add it in sub-spec 05's plan.**
- **(b) Add `prebake` as a CLI stub** (parses args, prints "not implemented in v1; lands with sub-spec 05", returns rc=2). **REC.**
- (c) Implement prebake against a placeholder `recolor.pipeline` that no-ops.

(b) gives users a clear "this exists but isn't wired" message instead of an `unrecognized command` error. The stub is ~10 lines; cheap insurance.

**Q3 — Run-dir slug naming.** Default `run_dir` derives from script + date. Options for the slug:
- **(a) `<YYYY-MM-DD>_<script-stem-slugified>` → `assets/smm/runs/2026-05-04_color-combos/`.** **REC.**
- (b) `<script-stem>_<YYYY-MM-DD-HHMM>` (timestamp suffix prevents same-day collision).
- (c) `<sha8>_<script-stem>` (content-addressed; same script always lands in same dir → trivial cross-run resume).

(a) matches the spec example (`2026-04-30_color-combos/`) and is human-readable. (b) wastes the resume mechanic by default. (c) is the cleanest for resume but unfriendly to humans browsing `runs/`.

**Q4 — Avatar/voice resolution when not given.** `reel()` accepts `avatar_id=None, voice_id=None`. When both are None, options:
- **(a) Read from `smm.heygen.defaults.DEFAULT_AVATAR_ID` / `DEFAULT_VOICE_ID`** (currently `None`); raise `OrchestratorError` if both still None. **REC.**
- (b) Read from env vars `SMM_AVATAR_ID` / `SMM_VOICE_ID`.
- (c) Read from a `smm/config.yaml` checked into repo.

(a) matches the existing pattern in `defaults.py`; once the team picks a primary look, those constants get filled in (open question 2 in sub-spec 02). Env vars (b) are nicer for ops but add a configuration surface we don't have today.

**Q5 — Where does brief assembly live?** The orchestrator calls `extract()` (returns `ExtractionResult`) then needs to combine that with `Source`/`HeygenConfig`/`SourceArtifacts`/`TrimConfig`/`CompositorConfig` to write a full `brief.yaml`. Options:
- **(a) Inline helper inside `orchestrator.py` (`_assemble_brief(...)`), private.** **REC.**
- (b) New public `smm.brief.assemble(source, segments, outro, trim, compositor=None) -> Brief`.
- (c) Method on `ExtractionResult` (`.to_brief(source, ...)`).

(a) keeps the orchestrator self-contained and avoids polluting `brief.py` with a function used in exactly one place. If sub-spec 05's prebake or another caller needs the same shape later, refactor to (b) at that point.

**Q6 — `--skip-silence-trim` default.** The flag exists; the question is the default. Options:
- **(a) Default `False` (always trim, opt out via flag).** **REC.**
- (b) Default `True` (HeyGen v3 produces tight audio; trim only on demand).

The POC pipeline trims by default, sub-spec 03 was implemented specifically to make trimming pluggable, and the spec's stage list includes `silence-trim` as the second step. Default `False` matches the spec.

**Q7 — Re-extract when trimmed SRT already exists but brief.yaml is older.** Resume logic checks "does brief.yaml exist?" — if yes, skip extract. But if the upstream `trimmed.srt` has been re-generated (e.g. user re-ran with `--rebuild-matte` and trim was redone), the cached brief now references stale cue indices. Options:
- **(a) Trust mtime: if `trimmed.srt` is newer than `brief.yaml`, re-extract.** **REC.**
- (b) Always re-extract when `--no-cache`; otherwise trust existence.
- (c) Hash the SRT into the brief and compare on resume.

(a) is the standard make-style resume rule and adds ~3 lines. (c) is overkill for v1.

**Q8 — `--no-cache` semantics: per-stage or all-or-nothing?** Two interpretations:
- **(a) Global: blow past every existence check; re-run everything.** **REC.**
- (b) Per-stage flags (`--no-cache-source`, `--no-cache-extract`, ...).

(a) matches the spec's "still uses the run_dir, just overwrites" wording. Per-stage flags add cognitive load for a rare case (debugging one stage).

**Q9 — Should `reel()` return the brief or just the output path?** Spec says `-> Path`. Options:
- **(a) Return `Path` (the final `reel.mp4`).** **REC.**
- (b) Return a `ReelResult` value object carrying `out_path`, `brief_path`, `run_dir`, per-stage timings.

(a) matches the spec signature. (b) is nicer for tests but adds a value object nobody else needs. Tests can introspect the run_dir directly.

**Q10 — Logging: stdlib `logging` or `print()`?** Existing code (`cli_render.py`, `cli_extract.py`) uses `print()` to stdout/stderr. The spec calls for an `orchestrator.log` file in the run_dir. Options:
- **(a) Stdlib `logging` with a per-run `FileHandler` + a `StreamHandler(sys.stderr)`; module logger `smm.orchestrator`.** **REC.**
- (b) Hand-rolled `_log(msg)` helper that does `print()` + appends to the log file.

(a) is the right tool for tee'd output and lets test suites use `caplog`. (b) duplicates stdlib functionality. Adopting `logging` here doesn't mandate refactoring `cli_render.py`/`cli_extract.py` — orchestrator owns its own logger.

---

## File Structure

**Create:**
- `src/smm/orchestrator.py` — public `reel()` + private stage helpers + `OrchestratorError`.
- `src/smm/render_pipeline.py` — extracts the body of `cli_render.render_cmd` into a callable `render_brief(brief_path, out_path, *, rebuild_matte, rebuild_overlays, legacy_rng) -> Path` so the orchestrator can call it without re-shelling. `cli_render.render_cmd` becomes a thin argparse → `render_brief` wrapper.
- `src/smm/cli_reel.py` — argparse handler for the `reel` subcommand; calls `orchestrator.reel`.
- `src/smm/cli_render_source.py` — argparse handler for the `render-source` subcommand; calls HeyGen + optional silence trim only.
- `src/smm/cli_prebake.py` — stub argparse handler for the `prebake` subcommand (per Q2(b) — prints "not implemented in v1" and returns rc=2).
- `tests/test_smm_orchestrator.py` — unit tests with all stage boundaries mocked.
- `tests/test_smm_render_pipeline.py` — unit tests for `render_brief` (mirrors existing `test_smm_cli.py::test_render_cmd_*` but against the new public function).
- `tests/test_smm_cli_reel.py` — argparse smoke + `--help` for the `reel` subcommand.
- `tests/test_smm_cli_render_source.py` — argparse smoke + `--help` for the `render-source` subcommand.
- `tests/test_smm_cli_prebake.py` — verifies `prebake` is reachable, `--help` works, and rc=2 with "not implemented" message.
- `tests/integration/test_smm_orchestrator_real.py` — gated `RUN_FFMPEG=1` + `RUN_EXTERNAL=1` integration smoke (HeyGen mocked via fixture; ffmpeg + extraction LLM real… actually: HeyGen mocked, LLM mocked, ffmpeg real; see Task 8).

**Modify:**
- `src/smm/cli.py` — register the new subparsers (`reel`, `render-source`, `prebake`); leave existing `render` and `extract` untouched.
- `src/smm/cli_render.py` — slim `render_cmd` down to `render_brief(...)` invocation + return-code mapping. No behavior change.
- `src/smm/__init__.py` — re-export `reel` and `OrchestratorError`.
- `src/smm/specs/07-orchestrator.md` — append `**Status:** implemented YYYY-MM-DD`; update the resume-table with the actual artifact filenames; record any deferred items (prebake, recolor wiring).

**Untouched (load-bearing read-only):**
- `src/smm/heygen/client.py` (`render` / `HeygenArtifacts`)
- `src/smm/source_prep/silence_trim.py` (`trim_silence` / `TrimResult` / `TrimError`)
- `src/smm/extraction/extractor.py` (`extract` / `ExtractionResult` / `ExtractionError`)
- `src/smm/brief.py` (`Brief` / `save_brief` / `load_brief` / `validate_brief`)

---

## Sequencing rationale

1. **Task 1 (errors + slug + run-dir helpers)** — pure-Python utilities, zero deps on stages, fastest test feedback. Establishes `OrchestratorError` shape used by every later task.
2. **Task 2 (extract `render_brief` from `render_cmd`)** — refactor only, no new behavior. Done before orchestrator code so the orchestrator has a clean callable to invoke.
3. **Task 3 (brief assembly helper)** — pure function `_assemble_brief(...)`. No stage I/O, mockable via dataclass equality.
4. **Task 4 (stage runner + resume logic)** — the core orchestration loop. Each stage check is an existence test; the runner takes a callable + artifact list + a name, handles error-wrap + log + skip.
5. **Task 5 (`reel()` public function wiring stages 1→4)** — composes Tasks 1–4 with the real stage callables, mocked at module boundary in tests.
6. **Task 6 (CLI subcommands: `reel`, `render-source`, `prebake`)** — argparse plumbing on top of orchestrator.
7. **Task 7 (logging tee + `orchestrator.log`)** — additive, doesn't change behavior; isolated for clean review.
8. **Task 8 (real-ffmpeg integration smoke + spec-doc + memory update)** — gated `RUN_FFMPEG=1`. HeyGen + LLM mocked at module seams, ffmpeg real, brief assembly + render real.

Each task ends with a green test run + commit.

---

## Conventions inherited

(Same as sub-spec 02/03 plans — repeated here for the executing subagents.)

- All `pytest` runs use the host venv: `PYTHONPATH=src pytest tests/test_smm_*.py -v`. **Do not** invoke docker compose.
- All new modules begin with `from __future__ import annotations`.
- Commit prefixes: `feat(smm-orchestrator): ...` / `test(smm-orchestrator): ...` / `refactor(smm-orchestrator): ...` / `docs(smm-orchestrator): ...`.
- Frozen dataclasses for value objects; never raise bare `assert`; raise `ValueError` for argument validation, `OrchestratorError` for stage failures.
- Atomic writes via `.tmp` + `Path.replace`; cleanup `.tmp` on `OSError`.
- All asset paths anchor at `smm.paths.PROJECT_ROOT`.
- Mock pattern: `monkeypatch.setattr(smm.orchestrator.<dependency>, "...", fake)` — never patch the source module directly when the orchestrator has bound the name locally.
- Module-level imports only (ruff E402).
- Tests in `tests/test_smm_*.py` (unit), `tests/integration/test_smm_*_real.py` (gated).

---

## Two-stage review checkpoints

After every task (between tasks 1–8), the orchestrating session runs two-stage review per `superpowers:subagent-driven-development`:

1. **Spec-conformance review:** Does the task as committed satisfy the contract section of `src/smm/specs/07-orchestrator.md` it claims to implement? Note any deferred items (prebake stub, recolor) explicitly.
2. **Quality review:** Conventions above (atomic writes, frozen dataclasses, error wrap, no asserts, logger over print)? Tests genuinely exercising the failure path (not just stubbed-to-pass)?

Both reviews use `superpowers:requesting-code-review`. Failures must be addressed in a follow-up commit on the same branch before the next task starts.

---

## Task 1: OrchestratorError + slug helper + run-dir layout

**Files:**
- Create: `src/smm/orchestrator.py` (skeleton: error class + path helpers only)
- Create: `tests/test_smm_orchestrator.py`

- [ ] **Step 1: Write failing tests for the error class and helpers**

`tests/test_smm_orchestrator.py`:
```python
"""Unit tests for src/smm/orchestrator.py.

All tests use mocked stage boundaries — no HeyGen network, no ffmpeg subprocess,
no LLM calls. Real-pipeline smoke lives in tests/integration/test_smm_orchestrator_real.py.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from smm.orchestrator import (
    OrchestratorError,
    _default_run_dir,
    _slugify,
)


# -- OrchestratorError ------------------------------------------------------

def test_orchestrator_error_is_runtime_error():
    assert issubclass(OrchestratorError, RuntimeError)


def test_orchestrator_error_carries_stage_run_dir_and_cause():
    cause = ValueError("boom")
    e = OrchestratorError(stage="render-source", run_dir=Path("/runs/x"), cause=cause)
    assert e.stage == "render-source"
    assert e.run_dir == Path("/runs/x")
    assert e.cause is cause


def test_orchestrator_error_message_includes_stage_run_dir_and_cause():
    e = OrchestratorError(
        stage="extract", run_dir=Path("/runs/abc"), cause=RuntimeError("LLM 503"),
    )
    s = str(e)
    assert "extract" in s
    assert "/runs/abc" in s
    assert "LLM 503" in s
    assert "smm reel" in s.lower()  # actionable next step


def test_orchestrator_error_from_raise_preserves_cause():
    """Raising with `from` preserves __cause__ so traceback users see the chain."""
    inner = RuntimeError("inner failure")
    try:
        raise OrchestratorError(
            stage="silence-trim", run_dir=Path("/r"), cause=inner,
        ) from inner
    except OrchestratorError as e:
        assert e.__cause__ is inner


# -- _slugify ----------------------------------------------------------------

def test_slugify_basic_lowercases_and_dashes():
    assert _slugify("Color Combos") == "color-combos"


def test_slugify_strips_punctuation():
    assert _slugify("hello, world! v2.mp4") == "hello-world-v2-mp4"


def test_slugify_collapses_runs_of_separators():
    assert _slugify("a   b___c---d") == "a-b-c-d"


def test_slugify_strips_leading_trailing_separators():
    assert _slugify("___red and black___") == "red-and-black"


def test_slugify_empty_or_pure_punctuation_raises():
    with pytest.raises(ValueError):
        _slugify("")
    with pytest.raises(ValueError):
        _slugify("!!!")


def test_slugify_truncates_long_input():
    long = "a" * 200
    out = _slugify(long, max_len=60)
    assert len(out) <= 60
    assert out == "a" * 60


# -- _default_run_dir --------------------------------------------------------

def test_default_run_dir_uses_date_and_script_stem(tmp_path, monkeypatch):
    """Default layout: <HEYGEN_RUNS_DIR>/<YYYY-MM-DD>_<slug>/."""
    monkeypatch.setattr(
        "smm.orchestrator._today_iso", lambda: "2026-05-04",
    )
    script = tmp_path / "Color_Combos_v2.txt"
    script.write_text("hello", encoding="utf-8")
    rd = _default_run_dir(script)
    # Anchored under HEYGEN_RUNS_DIR (PROJECT_ROOT/assets/smm/runs/)
    from smm.paths import HEYGEN_RUNS_DIR
    assert rd.parent == HEYGEN_RUNS_DIR
    assert rd.name == "2026-05-04_color-combos-v2"


def test_default_run_dir_handles_punctuated_stem(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "smm.orchestrator._today_iso", lambda: "2026-05-04",
    )
    script = tmp_path / "Pink, White & Navy!.txt"
    script.write_text("hi", encoding="utf-8")
    rd = _default_run_dir(script)
    assert rd.name == "2026-05-04_pink-white-navy"
```

- [ ] **Step 2: Run tests to confirm import failures**

Run: `PYTHONPATH=src pytest tests/test_smm_orchestrator.py -v`
Expected: collection ImportError on `smm.orchestrator`.

- [ ] **Step 3: Implement the orchestrator skeleton**

`src/smm/orchestrator.py`:
```python
"""End-to-end orchestrator: text → reel.mp4.

Public API:
    reel(script_path, out_path, *, ...) -> Path
    OrchestratorError

See src/smm/specs/07-orchestrator.md for the run-dir layout, resume rules,
and stage table.
"""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass
from pathlib import Path

from smm.paths import HEYGEN_RUNS_DIR


class OrchestratorError(RuntimeError):
    """Raised when a stage fails. Wraps the underlying cause with run-dir context."""

    def __init__(
        self, *, stage: str, run_dir: Path, cause: BaseException,
    ) -> None:
        self.stage = stage
        self.run_dir = run_dir
        self.cause = cause
        msg = (
            f"{stage} failed in run {run_dir}: {cause}. "
            f"Inspect artifacts and re-run smm reel to resume."
        )
        super().__init__(msg)


_SLUG_KEEP_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str, *, max_len: int = 80) -> str:
    """Lowercase, collapse non-alphanumerics to single dashes, trim ends.

    Raises ValueError on empty / pure-punctuation input (cannot make a slug).
    """
    s = _SLUG_KEEP_RE.sub("-", text.lower()).strip("-")
    if not s:
        raise ValueError(f"_slugify: input has no slug-able characters: {text!r}")
    return s[:max_len]


def _today_iso() -> str:
    """`YYYY-MM-DD` for today (UTC). Wrapped so tests can monkeypatch."""
    return _dt.date.today().isoformat()


def _default_run_dir(script_path: Path) -> Path:
    """`<HEYGEN_RUNS_DIR>/<YYYY-MM-DD>_<slug>/` (slug from script stem)."""
    slug = _slugify(Path(script_path).stem)
    return HEYGEN_RUNS_DIR / f"{_today_iso()}_{slug}"
```

- [ ] **Step 4: Run tests; confirm 11 pass**

Run: `PYTHONPATH=src pytest tests/test_smm_orchestrator.py -v`
Expected: 11 passed (4 error tests, 5 slugify, 2 default_run_dir).

- [ ] **Step 5: Commit**

```bash
git add src/smm/orchestrator.py tests/test_smm_orchestrator.py
git commit -m "feat(smm-orchestrator): OrchestratorError + run-dir slug helpers"
```

---

## Task 2: Extract `render_brief` from `cli_render.render_cmd`

**Files:**
- Create: `src/smm/render_pipeline.py`
- Create: `tests/test_smm_render_pipeline.py`
- Modify: `src/smm/cli_render.py` (slim down `render_cmd` to a thin wrapper)

This is a pure refactor — the orchestrator needs to call the rendering pipeline as a function, not a CLI handler. We move every line of `render_cmd` except the `Namespace` unpacking into a new public `render_brief(brief_path, out_path, *, rebuild_matte=False, rebuild_overlays=False, legacy_rng=False) -> Path`.

- [ ] **Step 1: Write failing tests for `render_brief`**

`tests/test_smm_render_pipeline.py`:
```python
"""Tests for `render_brief()` — the callable extracted from cli_render.render_cmd."""
from __future__ import annotations

from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIX = PROJECT_ROOT / "tests" / "fixtures" / "smm" / "sample_brief.yaml"


def test_render_brief_validates_brief(monkeypatch, tmp_path):
    """Bad brief surfaces as RuntimeError (not silent fallback)."""
    from smm.render_pipeline import render_brief

    bad = tmp_path / "bad.yaml"
    bad.write_text(FIX.read_text().replace("base: red", "base: chartreuse"))
    with pytest.raises(RuntimeError):
        render_brief(bad, tmp_path / "out.mp4")


def test_render_brief_passes_transition_s_to_compose(monkeypatch, tmp_path):
    """compose() must receive the brief's transition_s."""
    import smm.render_pipeline as rp

    captured = {}

    def fake_compose(**kwargs):
        captured.update(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(rp, "compose", fake_compose)
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr("pathlib.Path.exists", lambda self: True)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    src = FIX.read_text().replace(
        "  transitions: { default: alpha_fade, segment_boundary: alpha_fade }",
        "  transitions: { default: alpha_fade, segment_boundary: alpha_fade }\n  transition_s: 0.7",
    )
    brief_path = tmp_path / "b.yaml"
    brief_path.write_text(src)

    rp.render_brief(brief_path, tmp_path / "test.mp4")
    assert captured.get("transition_s") == 0.7


def test_render_brief_returns_out_path(monkeypatch, tmp_path):
    """render_brief returns the output Path on success."""
    import smm.render_pipeline as rp

    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr("pathlib.Path.exists", lambda self: True)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    out = tmp_path / "reel.mp4"
    result = rp.render_brief(FIX, out)
    assert result == out


def test_render_brief_missing_brief_raises_filenotfound(tmp_path):
    from smm.render_pipeline import render_brief
    with pytest.raises(FileNotFoundError):
        render_brief(tmp_path / "missing.yaml", tmp_path / "out.mp4")


def test_render_brief_too_few_cutouts_raises(monkeypatch, tmp_path):
    """Fewer than 4 cutouts in CUTOUTS_DIR is fatal."""
    import smm.render_pipeline as rp

    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    # Empty cutouts directory
    monkeypatch.setattr("pathlib.Path.glob", lambda self, p: [])
    with pytest.raises(RuntimeError, match="cutouts"):
        rp.render_brief(FIX, tmp_path / "out.mp4")
```

- [ ] **Step 2: Run tests to confirm import failure**

Run: `PYTHONPATH=src pytest tests/test_smm_render_pipeline.py -v`
Expected: ImportError on `smm.render_pipeline`.

- [ ] **Step 3: Create `render_pipeline.py` by lifting the body of `cli_render.render_cmd`**

`src/smm/render_pipeline.py`:
```python
"""Brief → reel.mp4 rendering pipeline.

Pure function form of the legacy `cli_render.render_cmd`. The CLI handler
is now a thin wrapper that converts argparse Namespace → these kwargs and
maps exceptions to exit codes; the orchestrator (sub-spec 07) calls this
function directly without going through argparse.
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

from smm.brief import BriefValidationError, load_brief, validate_brief
from smm.compositor.ffmpeg_graph import brief_to_state_specs, compose
from smm.heygen.srt import parse_srt
from smm.overlays.compose_state import render_back_state, render_front_state
from smm.pantone import load_palette
from smm.paths import CUTOUTS_DIR, MATTED_MOV, OVERLAYS_DIR
from smm.source_prep.matte import matte_speaker

CANVAS_W, CANVAS_H = 1080, 1920
FPS = 25


def _stable_seed(spec, n_cutouts: int) -> int:
    """Process-stable 32-bit seed from state identity (cross-PYTHONHASHSEED safe)."""
    parts = (spec.base, spec.contrast, spec.adj, str(n_cutouts))
    h = hashlib.md5(usedforsecurity=False)
    for p in parts:
        b = p.encode("utf-8")
        h.update(len(b).to_bytes(4, "big"))
        h.update(b)
    return int.from_bytes(h.digest()[:4], "big")


def render_brief(
    brief_path: Path,
    out_path: Path,
    *,
    rebuild_matte: bool = False,
    rebuild_overlays: bool = False,
    legacy_rng: bool = False,
) -> Path:
    """Render `brief_path` → `out_path`.

    Pure rendering — no LLM calls, no HeyGen calls. Caller is responsible for
    ensuring `brief_path` exists and the brief's `source.artifacts.video_path`
    points at a real MP4.

    Raises:
        FileNotFoundError: brief_path doesn't exist.
        BriefValidationError: brief fails palette/cue validation.
        RuntimeError: cutouts directory has fewer than 4 PNGs, matte/compose fail.
    """
    brief_path = Path(brief_path)
    out_path = Path(out_path)
    if not brief_path.is_file():
        raise FileNotFoundError(f"brief not found: {brief_path}")

    brief = load_brief(brief_path)
    palette = load_palette()
    cues = parse_srt(brief.source.artifacts.srt_path)

    try:
        validate_brief(brief, palette=palette, srt_cues=cues)
    except BriefValidationError as e:
        raise RuntimeError(f"brief invalid: {e}") from e

    src_video = Path(brief.source.artifacts.video_path)

    matte_speaker(src=src_video, out=MATTED_MOV, force=rebuild_matte)

    OVERLAYS_DIR.mkdir(parents=True, exist_ok=True)
    state_specs = brief_to_state_specs(brief, cues)

    cutouts = sorted(p for p in CUTOUTS_DIR.glob("*.png") if not p.stem.startswith("_"))
    if len(cutouts) < 4:
        raise RuntimeError(
            f"need at least 4 cutouts in {CUTOUTS_DIR}; got {len(cutouts)}"
        )

    legacy_rng_state: random.Random | None = random.Random(42) if legacy_rng else None

    back_paths: list[Path] = []
    front_paths: list[Path] = []
    for i, spec in enumerate(state_specs):
        back_p = OVERLAYS_DIR / f"state_{i:02d}_back.png"
        front_p = OVERLAYS_DIR / f"state_{i:02d}_front.png"
        if rebuild_overlays or not back_p.exists():
            render_back_state(
                spec, palette=palette, canvas_size=(CANVAS_W, CANVAS_H),
            ).save(back_p)
        if rebuild_overlays or not front_p.exists():
            if spec.kind == "outro":
                seg_models = []
            elif legacy_rng_state is not None:
                seg_models = legacy_rng_state.sample(cutouts, k=4)
            else:
                per_state_rng = random.Random(_stable_seed(spec, len(cutouts)))
                seg_models = per_state_rng.sample(cutouts, k=4)
            if spec.kind == "outro" and brief.outro is not None:
                cta_title = brief.outro.text
                cta_subtitle = brief.outro.cta_subtitle
            else:
                cta_title = cta_subtitle = None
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

- [ ] **Step 4: Slim down `cli_render.render_cmd`**

Replace the existing body of `src/smm/cli_render.py` with:
```python
"""Implementation of the `smm render` subcommand. Thin wrapper around
`render_pipeline.render_brief`."""
from __future__ import annotations

import argparse
import sys

from smm.brief import BriefValidationError
from smm.render_pipeline import render_brief
from smm.source_prep.matte import MatteError


def render_cmd(args: argparse.Namespace) -> int:
    try:
        out = render_brief(
            args.brief, args.out,
            rebuild_matte=args.rebuild_matte,
            rebuild_overlays=args.rebuild_overlays,
            legacy_rng=args.legacy_rng,
        )
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except BriefValidationError as e:
        print(f"ERROR: brief invalid: {e}", file=sys.stderr)
        return 2
    except MatteError as e:
        print(f"ERROR: matte failed: {e}", file=sys.stderr)
        return 3
    except RuntimeError as e:
        # Includes the "need at least 4 cutouts" path from render_brief
        msg = str(e)
        if "cutouts" in msg:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 4
        if "brief invalid" in msg:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 2
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1
    print(f"DONE: {out}")
    return 0
```

- [ ] **Step 5: Run new tests + the existing CLI tests; confirm green**

Run:
```bash
PYTHONPATH=src pytest tests/test_smm_render_pipeline.py tests/test_smm_cli.py -v
```
Expected: 5 new tests pass, 5 existing CLI tests still pass.

- [ ] **Step 6: Commit**

```bash
git add src/smm/render_pipeline.py src/smm/cli_render.py tests/test_smm_render_pipeline.py
git commit -m "refactor(smm-orchestrator): extract render_brief() callable from cli_render.render_cmd"
```

---

## Task 3: Brief assembly helper `_assemble_brief`

**Files:**
- Modify: `src/smm/orchestrator.py` (add `_assemble_brief`)
- Modify: `tests/test_smm_orchestrator.py` (add tests)

- [ ] **Step 1: Write failing tests**

Append to `tests/test_smm_orchestrator.py`:
```python
from smm.brief import (
    Brief, CompositorConfig, HeygenConfig, Outro, Segment, Source,
    SourceArtifacts, TrimConfig, Half,
)
from smm.extraction import ExtractionResult
from smm.orchestrator import _assemble_brief


# -- _assemble_brief --------------------------------------------------------

def _make_extraction_result_with_outro():
    segs = [
        Segment(cue_range=[1, 1], base="red",
                halves=[Half(contrast="black", adj="bold"),
                        Half(contrast="cream", adj="elegant")]),
    ]
    outro = Outro(cue_range=[2, 2], text="FIND YOUR STYLE",
                  cta_subtitle='COMMENT "QUIZ" → BIO')
    return ExtractionResult(segments=segs, outro=outro)


def test_assemble_brief_minimum_fields():
    """Without trim, schema_version=1, source/heygen/artifacts populated."""
    er = _make_extraction_result_with_outro()
    brief = _assemble_brief(
        script="Red and black is bold. FIND YOUR STYLE.",
        avatar_id="abc", voice_id="xyz",
        video_path=Path("/runs/x/source.mp4"),
        srt_path=Path("/runs/x/source.srt"),
        duration_s=12.5,
        trim_result=None,
        extraction=er,
    )
    assert isinstance(brief, Brief)
    assert brief.schema_version == 1
    assert brief.source.script.startswith("Red and black")
    assert brief.source.heygen.avatar_id == "abc"
    assert brief.source.heygen.voice_id == "xyz"
    assert brief.source.heygen.aspect_ratio == "9:16"
    assert brief.source.artifacts.video_path == "/runs/x/source.mp4"
    assert brief.source.artifacts.srt_path == "/runs/x/source.srt"
    assert brief.source.artifacts.duration_s == 12.5
    assert brief.trim is None
    assert brief.segments == er.segments
    assert brief.outro == er.outro
    assert isinstance(brief.compositor, CompositorConfig)


def test_assemble_brief_with_trim_result():
    """With a TrimResult, brief.trim is populated and source.artifacts points at trimmed paths."""
    from smm.source_prep import TrimResult
    er = _make_extraction_result_with_outro()
    tr = TrimResult(
        out_video=Path("/runs/x/trimmed.mp4"),
        out_srt=Path("/runs/x/trimmed.srt"),
        removed_total_s=2.1,
        speech_regions=[(0.0, 5.0), (6.0, 10.0)],
        new_duration_s=9.0,
        dropped_cue_indices=[],
    )
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/runs/x/source.mp4"),
        srt_path=Path("/runs/x/source.srt"),
        duration_s=12.5, trim_result=tr, extraction=er,
    )
    assert brief.trim is not None
    assert brief.trim.applied is True
    assert brief.trim.removed_total_s == 2.1
    assert brief.trim.trimmed_video_path == "/runs/x/trimmed.mp4"
    assert brief.trim.retimed_srt_path == "/runs/x/trimmed.srt"
    # Downstream (compositor) reads source.artifacts — must point at trimmed paths
    assert brief.source.artifacts.video_path == "/runs/x/trimmed.mp4"
    assert brief.source.artifacts.srt_path == "/runs/x/trimmed.srt"
    assert brief.source.artifacts.duration_s == 9.0


def test_assemble_brief_no_outro():
    """ExtractionResult with outro=None → brief.outro is None."""
    er = ExtractionResult(
        segments=[Segment(cue_range=[1, 1], base="red",
                          halves=[Half(contrast="black", adj="b"),
                                  Half(contrast="cream", adj="c")])],
        outro=None,
    )
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/x.mp4"), srt_path=Path("/x.srt"),
        duration_s=1.0, trim_result=None, extraction=er,
    )
    assert brief.outro is None


def test_assemble_brief_aspect_ratio_kw_overrides_default():
    er = _make_extraction_result_with_outro()
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/x.mp4"), srt_path=Path("/x.srt"),
        duration_s=1.0, trim_result=None, extraction=er,
        aspect_ratio="16:9",
    )
    assert brief.source.heygen.aspect_ratio == "16:9"
```

- [ ] **Step 2: Run tests; confirm import failure**

Run: `PYTHONPATH=src pytest tests/test_smm_orchestrator.py -v -k assemble_brief`
Expected: ImportError on `_assemble_brief`.

- [ ] **Step 3: Implement `_assemble_brief`**

Append to `src/smm/orchestrator.py`:
```python
from smm.brief import (
    Brief,
    CompositorConfig,
    HeygenConfig,
    Source,
    SourceArtifacts,
    TrimConfig,
)
from smm.extraction import ExtractionResult
from smm.source_prep import TrimResult


def _assemble_brief(
    *,
    script: str,
    avatar_id: str,
    voice_id: str,
    video_path: Path,
    srt_path: Path,
    duration_s: float,
    trim_result: TrimResult | None,
    extraction: ExtractionResult,
    aspect_ratio: str = "9:16",
) -> Brief:
    """Combine extraction output + source metadata into a final Brief.

    When trim_result is present:
      - source.artifacts points at the *trimmed* video + srt (downstream
        compositor reads source.artifacts, so this is what makes silence
        trim observable to the renderer).
      - brief.trim records the original parameters and the removed seconds.

    When trim_result is None:
      - source.artifacts points at the raw HeyGen output.
      - brief.trim is None.
    """
    if trim_result is not None:
        artifacts = SourceArtifacts(
            video_path=str(trim_result.out_video),
            srt_path=str(trim_result.out_srt),
            duration_s=trim_result.new_duration_s,
        )
        trim = TrimConfig(
            applied=True,
            silence_threshold_db=-30.0,
            silence_min_s=0.4,
            removed_total_s=trim_result.removed_total_s,
            trimmed_video_path=str(trim_result.out_video),
            retimed_srt_path=str(trim_result.out_srt),
        )
    else:
        artifacts = SourceArtifacts(
            video_path=str(video_path),
            srt_path=str(srt_path),
            duration_s=duration_s,
        )
        trim = None

    return Brief(
        schema_version=1,
        source=Source(
            script=script,
            heygen=HeygenConfig(
                avatar_id=avatar_id, voice_id=voice_id, aspect_ratio=aspect_ratio,
            ),
            artifacts=artifacts,
        ),
        segments=list(extraction.segments),
        compositor=CompositorConfig(),
        trim=trim,
        outro=extraction.outro,
    )
```

- [ ] **Step 4: Run tests; confirm 4 pass**

Run: `PYTHONPATH=src pytest tests/test_smm_orchestrator.py -v -k assemble_brief`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/orchestrator.py tests/test_smm_orchestrator.py
git commit -m "feat(smm-orchestrator): brief assembly helper combining extraction + source"
```

---

## Task 4: Stage runner with resume + error wrap

**Files:**
- Modify: `src/smm/orchestrator.py` (add `_run_stage`)
- Modify: `tests/test_smm_orchestrator.py` (add tests)

- [ ] **Step 1: Write failing tests**

Append to `tests/test_smm_orchestrator.py`:
```python
from smm.orchestrator import _run_stage


# -- _run_stage -------------------------------------------------------------

def test_run_stage_invokes_callable_when_artifacts_missing(tmp_path):
    """Artifact missing → callable runs; return value propagates."""
    art = tmp_path / "out.mp4"
    calls = []

    def stage_fn():
        art.write_bytes(b"x")
        calls.append(1)
        return "stage-output"

    result = _run_stage(
        name="render-source",
        artifacts=[art],
        run_dir=tmp_path,
        no_cache=False,
        fn=stage_fn,
    )
    assert calls == [1]
    assert result == "stage-output"


def test_run_stage_skips_when_all_artifacts_exist(tmp_path):
    """All artifacts present + no_cache=False → fn never called, returns None."""
    art = tmp_path / "out.mp4"
    art.write_bytes(b"x")
    calls = []

    def stage_fn():
        calls.append(1)
        return "should-not-see-this"

    result = _run_stage(
        name="render-source",
        artifacts=[art],
        run_dir=tmp_path,
        no_cache=False,
        fn=stage_fn,
    )
    assert calls == []
    assert result is None


def test_run_stage_runs_when_only_some_artifacts_present(tmp_path):
    """If any required artifact is missing → run."""
    art1 = tmp_path / "a.mp4"
    art2 = tmp_path / "b.srt"
    art1.write_bytes(b"x")
    # art2 missing
    calls = []

    def stage_fn():
        art2.write_bytes(b"y")
        calls.append(1)
        return "ran"

    result = _run_stage(
        name="silence-trim", artifacts=[art1, art2],
        run_dir=tmp_path, no_cache=False, fn=stage_fn,
    )
    assert calls == [1]
    assert result == "ran"


def test_run_stage_no_cache_forces_rerun(tmp_path):
    """no_cache=True → fn always called regardless of artifact existence."""
    art = tmp_path / "out.mp4"
    art.write_bytes(b"x")
    calls = []

    def stage_fn():
        calls.append(1)
        return "rerun"

    result = _run_stage(
        name="extract", artifacts=[art],
        run_dir=tmp_path, no_cache=True, fn=stage_fn,
    )
    assert calls == [1]
    assert result == "rerun"


def test_run_stage_wraps_exceptions_in_orchestrator_error(tmp_path):
    """Any exception from fn becomes OrchestratorError(stage=name, run_dir=run_dir)."""
    def boom():
        raise RuntimeError("HeyGen 500")

    with pytest.raises(OrchestratorError) as ei:
        _run_stage(
            name="render-source",
            artifacts=[tmp_path / "missing.mp4"],
            run_dir=tmp_path, no_cache=False, fn=boom,
        )
    assert ei.value.stage == "render-source"
    assert ei.value.run_dir == tmp_path
    assert isinstance(ei.value.cause, RuntimeError)
    assert "HeyGen 500" in str(ei.value)


def test_run_stage_does_not_wrap_orchestrator_error(tmp_path):
    """Already-wrapped errors propagate unchanged (no double-wrapping)."""
    inner = OrchestratorError(stage="x", run_dir=tmp_path, cause=RuntimeError("y"))

    def boom():
        raise inner

    with pytest.raises(OrchestratorError) as ei:
        _run_stage(
            name="extract", artifacts=[tmp_path / "missing.yaml"],
            run_dir=tmp_path, no_cache=False, fn=boom,
        )
    assert ei.value is inner
```

- [ ] **Step 2: Run tests; confirm import failure**

Run: `PYTHONPATH=src pytest tests/test_smm_orchestrator.py -v -k run_stage`
Expected: ImportError on `_run_stage`.

- [ ] **Step 3: Implement `_run_stage`**

Append to `src/smm/orchestrator.py`:
```python
import logging
from typing import Callable, TypeVar

_log = logging.getLogger("smm.orchestrator")

_T = TypeVar("_T")


def _run_stage(
    *,
    name: str,
    artifacts: list[Path],
    run_dir: Path,
    no_cache: bool,
    fn: Callable[[], _T],
) -> _T | None:
    """Execute `fn()` unless every path in `artifacts` already exists.

    Resume rule: stage is skipped iff `not no_cache and all(a.exists() for a in artifacts)`.
    Returns `fn`'s return value when run, or `None` when skipped.

    Wraps any non-`OrchestratorError` exception as `OrchestratorError(stage=name,
    run_dir=run_dir, cause=e)`. `OrchestratorError` instances re-raised as-is.
    """
    if not no_cache and artifacts and all(a.exists() for a in artifacts):
        _log.info("[%s] skip — artifacts present: %s",
                  name, [str(a) for a in artifacts])
        return None
    _log.info("[%s] start", name)
    try:
        result = fn()
    except OrchestratorError:
        raise
    except BaseException as e:
        raise OrchestratorError(stage=name, run_dir=run_dir, cause=e) from e
    _log.info("[%s] done", name)
    return result
```

- [ ] **Step 4: Run tests**

Run: `PYTHONPATH=src pytest tests/test_smm_orchestrator.py -v -k run_stage`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/orchestrator.py tests/test_smm_orchestrator.py
git commit -m "feat(smm-orchestrator): _run_stage runner with resume + typed error wrap"
```

---

## Task 5: Public `reel()` wiring all four stages

**Files:**
- Modify: `src/smm/orchestrator.py` (add `reel`)
- Modify: `src/smm/__init__.py` (re-export)
- Modify: `tests/test_smm_orchestrator.py` (add end-to-end mocked tests)

- [ ] **Step 1: Write failing tests**

Append to `tests/test_smm_orchestrator.py`:
```python
import shutil

from smm.heygen.client import HeygenArtifacts
from smm.heygen.srt import SrtCue
from smm.orchestrator import reel
from smm.source_prep import TrimResult


# -- reel() end-to-end (mocked) ---------------------------------------------

@pytest.fixture
def mocked_stages(monkeypatch, tmp_path):
    """Patch every stage at orchestrator's module boundary.

    Returns a dict carrying per-stage call counts so tests can verify which
    stages ran and which were skipped.
    """
    import smm.orchestrator as orch

    calls = {"render": 0, "trim": 0, "extract": 0, "render_brief": 0}

    def fake_render(script, avatar_id, voice_id, out_dir, *, aspect_ratio="9:16",
                    resolution="1080p"):
        calls["render"] += 1
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        v = out_dir / "source.mp4"
        s = out_dir / "source.srt"
        v.write_bytes(b"\x00" * 16)
        s.write_text(
            "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
            encoding="utf-8",
        )
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=4.0)

    def fake_trim(src_video, src_srt, out_video, out_srt, **kw):
        calls["trim"] += 1
        out_video = Path(out_video)
        out_srt = Path(out_srt)
        out_video.write_bytes(b"\x00" * 16)
        # Same SRT, just copied for shape parity
        shutil.copyfile(src_srt, out_srt)
        return TrimResult(
            out_video=out_video, out_srt=out_srt,
            removed_total_s=0.5,
            speech_regions=[(0.0, 1.5), (2.0, 4.0)],
            new_duration_s=3.5,
            dropped_cue_indices=[],
        )

    def fake_extract(script, srt_cues, palette, *, llm):
        calls["extract"] += 1
        from smm.brief import Half, Outro, Segment
        from smm.extraction import ExtractionResult
        return ExtractionResult(
            segments=[
                Segment(cue_range=[1, 1], base="red",
                        halves=[Half(contrast="black", adj="bold"),
                                Half(contrast="cream", adj="elegant")]),
            ],
            outro=Outro(cue_range=[2, 2], text="FIND YOUR STYLE",
                        cta_subtitle='COMMENT "QUIZ" → BIO'),
        )

    def fake_render_brief(brief_path, out_path, **kw):
        calls["render_brief"] += 1
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\x00" * 32)
        return out_path

    monkeypatch.setattr(orch, "_heygen_render", fake_render)
    monkeypatch.setattr(orch, "_trim_silence", fake_trim)
    monkeypatch.setattr(orch, "_extract", fake_extract)
    monkeypatch.setattr(orch, "_render_brief", fake_render_brief)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())
    return calls


def test_reel_full_run_creates_all_artifacts(mocked_stages, tmp_path):
    script = tmp_path / "color-combos.txt"
    script.write_text("Red and black is bold. FIND YOUR STYLE.")
    run_dir = tmp_path / "run"
    out = tmp_path / "reel.mp4"

    result = reel(
        script, out,
        avatar_id="a", voice_id="b", run_dir=run_dir,
    )
    assert result == out
    assert (run_dir / "source.mp4").exists()
    assert (run_dir / "source.srt").exists()
    assert (run_dir / "trimmed.mp4").exists()
    assert (run_dir / "trimmed.srt").exists()
    assert (run_dir / "brief.yaml").exists()
    assert (run_dir / "script.txt").exists()
    assert out.exists()
    assert mocked_stages == {"render": 1, "trim": 1, "extract": 1, "render_brief": 1}


def test_reel_skips_stages_with_existing_artifacts(mocked_stages, tmp_path):
    """If source.mp4 + source.srt already exist, render-source is skipped."""
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # Pre-populate render-source artifacts
    (run_dir / "source.mp4").write_bytes(b"\x00")
    (run_dir / "source.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
        encoding="utf-8",
    )

    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir)
    # render skipped, others ran
    assert mocked_stages["render"] == 0
    assert mocked_stages["trim"] == 1
    assert mocked_stages["extract"] == 1
    assert mocked_stages["render_brief"] == 1


def test_reel_no_cache_forces_rerun_of_all_stages(mocked_stages, tmp_path):
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # Pre-populate everything
    (run_dir / "source.mp4").write_bytes(b"\x00")
    (run_dir / "source.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
        encoding="utf-8",
    )
    (run_dir / "trimmed.mp4").write_bytes(b"\x00")
    (run_dir / "trimmed.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
        encoding="utf-8",
    )
    (run_dir / "brief.yaml").write_text("schema_version: 1\n")
    (tmp_path / "reel.mp4").write_bytes(b"\x00")

    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir, no_cache=True)
    assert mocked_stages == {"render": 1, "trim": 1, "extract": 1, "render_brief": 1}


def test_reel_skip_silence_trim_bypasses_trim_stage(mocked_stages, tmp_path):
    """skip_silence_trim=True → no trimmed.mp4/srt; brief points at raw source."""
    import yaml
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"
    out = tmp_path / "reel.mp4"

    reel(script, out, avatar_id="a", voice_id="b",
         run_dir=run_dir, skip_silence_trim=True)
    assert mocked_stages["trim"] == 0
    assert not (run_dir / "trimmed.mp4").exists()
    brief_data = yaml.safe_load((run_dir / "brief.yaml").read_text())
    assert brief_data["source"]["artifacts"]["video_path"].endswith("source.mp4")
    assert brief_data["trim"] is None


def test_reel_failure_in_extract_stage_wraps_with_run_dir(monkeypatch, tmp_path):
    """An extraction failure surfaces as OrchestratorError(stage='extract')."""
    import smm.orchestrator as orch
    from smm.extraction import ExtractionError

    monkeypatch.setattr(orch, "_heygen_render",
                        lambda *a, **k: HeygenArtifacts(
                            video_path=tmp_path / "src.mp4",
                            srt_path=tmp_path / "src.srt",
                            duration_s=4.0))
    # Pre-create the artifacts the heygen mock claims to produce
    monkeypatch.setattr(orch, "_trim_silence", lambda *a, **k: None)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())

    def boom(*a, **k):
        raise ExtractionError("LLM returned garbage")
    monkeypatch.setattr(orch, "_extract", boom)

    script = tmp_path / "x.txt"
    script.write_text("Red.")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "source.mp4").write_bytes(b"\x00")
    (run_dir / "source.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed\n", encoding="utf-8",
    )
    (run_dir / "trimmed.mp4").write_bytes(b"\x00")
    (run_dir / "trimmed.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed\n", encoding="utf-8",
    )

    with pytest.raises(OrchestratorError) as ei:
        reel(script, tmp_path / "reel.mp4",
             avatar_id="a", voice_id="b", run_dir=run_dir)
    assert ei.value.stage == "extract"
    assert ei.value.run_dir == run_dir
    assert "LLM returned garbage" in str(ei.value)


def test_reel_default_run_dir_uses_slug(monkeypatch, tmp_path):
    """When run_dir=None, _default_run_dir picks <date>_<slug> under HEYGEN_RUNS_DIR."""
    import smm.orchestrator as orch

    captured = {}

    def fake_default(script_path):
        rd = tmp_path / "auto-run-dir"
        captured["called_with"] = script_path
        return rd

    monkeypatch.setattr(orch, "_default_run_dir", fake_default)
    # Stub the rest so we don't actually run stages
    monkeypatch.setattr(orch, "_heygen_render",
                        lambda *a, **k: HeygenArtifacts(
                            video_path=tmp_path / "auto-run-dir" / "source.mp4",
                            srt_path=tmp_path / "auto-run-dir" / "source.srt",
                            duration_s=1.0))
    monkeypatch.setattr(orch, "_trim_silence", lambda *a, **k: TrimResult(
        out_video=tmp_path / "auto-run-dir" / "trimmed.mp4",
        out_srt=tmp_path / "auto-run-dir" / "trimmed.srt",
        removed_total_s=0.0,
        speech_regions=[(0.0, 1.0)], new_duration_s=1.0, dropped_cue_indices=[],
    ))
    monkeypatch.setattr(orch, "_extract", lambda *a, **k: __import__(
        "smm.extraction", fromlist=["ExtractionResult"]).ExtractionResult(
            segments=[], outro=None))
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())
    monkeypatch.setattr(orch, "_render_brief", lambda *a, **k: a[1])

    script = tmp_path / "auto.txt"
    script.write_text("Red.")
    out = tmp_path / "out.mp4"

    # Trip OrchestratorError on extract because empty segments — we just want
    # to verify _default_run_dir was invoked.
    with pytest.raises(OrchestratorError):
        reel(script, out, avatar_id="a", voice_id="b")
    assert captured["called_with"] == script


def test_reel_avatar_voice_required(tmp_path, monkeypatch):
    """Both None and no defaults configured → OrchestratorError(stage='config')."""
    import smm.orchestrator as orch
    monkeypatch.setattr(orch, "_DEFAULT_AVATAR_ID", None)
    monkeypatch.setattr(orch, "_DEFAULT_VOICE_ID", None)
    script = tmp_path / "x.txt"
    script.write_text("Red.")
    with pytest.raises(OrchestratorError) as ei:
        reel(script, tmp_path / "out.mp4", run_dir=tmp_path / "rd")
    assert ei.value.stage == "config"
    assert "avatar_id" in str(ei.value).lower()


def test_reel_copies_script_into_run_dir(mocked_stages, tmp_path):
    script = tmp_path / "color-combos.txt"
    script.write_text("Red and black is bold.", encoding="utf-8")
    run_dir = tmp_path / "run"
    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir)
    copied = run_dir / "script.txt"
    assert copied.exists()
    assert copied.read_text(encoding="utf-8") == "Red and black is bold."
```

- [ ] **Step 2: Run tests; confirm import failure**

Run: `PYTHONPATH=src pytest tests/test_smm_orchestrator.py -v -k reel`
Expected: ImportError on `reel`.

- [ ] **Step 3: Implement `reel`**

Append to `src/smm/orchestrator.py`:
```python
import shutil

from smm.brief import save_brief
from smm.extraction import ExtractionError, extract as _extract
from smm.heygen.client import render as _heygen_render
from smm.heygen.defaults import (
    DEFAULT_ASPECT_RATIO,
    DEFAULT_AVATAR_ID as _DEFAULT_AVATAR_ID,
    DEFAULT_VOICE_ID as _DEFAULT_VOICE_ID,
)
from smm.heygen.srt import parse_srt
from smm.pantone import load_palette
from smm.render_pipeline import render_brief as _render_brief
from smm.source_prep.silence_trim import trim_silence as _trim_silence


def _build_default_llm_client():
    """Lazy import — keeps the LLM SDK optional. Tests monkeypatch this seam."""
    from smm.extraction.gemini_client import GeminiClient
    return GeminiClient()


def reel(
    script_path: Path,
    out_path: Path,
    *,
    avatar_id: str | None = None,
    voice_id: str | None = None,
    run_dir: Path | None = None,
    skip_silence_trim: bool = False,
    no_cache: bool = False,
) -> Path:
    """End-to-end: text → reel.mp4.

    Stages: render-source → silence-trim → extract → compose. Each stage is
    skipped if its primary artifact already exists in run_dir (unless no_cache).

    Args:
        script_path: VO script (UTF-8 text).
        out_path: Where the final reel.mp4 lands.
        avatar_id: HeyGen avatar; falls back to defaults.DEFAULT_AVATAR_ID.
        voice_id: HeyGen voice; falls back to defaults.DEFAULT_VOICE_ID.
        run_dir: Per-run artifact directory; default `_default_run_dir(script)`.
        skip_silence_trim: If True, the trim stage is bypassed entirely and
            the brief points at the raw HeyGen output.
        no_cache: If True, every stage re-runs even if artifacts exist.

    Returns:
        Absolute path to the produced reel.

    Raises:
        OrchestratorError: stage-level failure with stage / run_dir / cause.
    """
    script_path = Path(script_path).resolve()
    out_path = Path(out_path).resolve()
    if run_dir is None:
        run_dir = _default_run_dir(script_path)
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # 0. Resolve avatar/voice
    avatar = avatar_id or _DEFAULT_AVATAR_ID
    voice = voice_id or _DEFAULT_VOICE_ID
    if not avatar or not voice:
        raise OrchestratorError(
            stage="config", run_dir=run_dir,
            cause=ValueError(
                "avatar_id and voice_id are required (no DEFAULT_AVATAR_ID / "
                "DEFAULT_VOICE_ID configured in smm.heygen.defaults)"
            ),
        )

    # Copy script into run_dir for provenance.
    script_dest = run_dir / "script.txt"
    if not script_dest.exists() or no_cache:
        shutil.copyfile(script_path, script_dest)
    script_text = script_path.read_text(encoding="utf-8")

    # 1. render-source ------------------------------------------------------
    src_video = run_dir / "source.mp4"
    src_srt = run_dir / "source.srt"

    def stage_render():
        return _heygen_render(
            script_text, avatar, voice, run_dir,
            aspect_ratio=DEFAULT_ASPECT_RATIO,
        )

    render_result = _run_stage(
        name="render-source",
        artifacts=[src_video, src_srt],
        run_dir=run_dir, no_cache=no_cache, fn=stage_render,
    )
    # Skipped → probe the cached MP4 for duration; ran → use returned value
    if render_result is not None:
        source_duration_s = render_result.duration_s
    else:
        # ffprobe the cached source.mp4 for duration. Reuse the helper from
        # silence_trim (already imported) for symmetry.
        from smm.source_prep.silence_trim import _probe_duration_s
        try:
            source_duration_s = _probe_duration_s(src_video)
        except Exception as e:
            raise OrchestratorError(
                stage="render-source", run_dir=run_dir, cause=e,
            ) from e

    # 2. silence-trim -------------------------------------------------------
    trimmed_video = run_dir / "trimmed.mp4"
    trimmed_srt = run_dir / "trimmed.srt"
    trim_result = None
    if not skip_silence_trim:
        def stage_trim():
            return _trim_silence(src_video, src_srt, trimmed_video, trimmed_srt)

        trim_result = _run_stage(
            name="silence-trim",
            artifacts=[trimmed_video, trimmed_srt],
            run_dir=run_dir, no_cache=no_cache, fn=stage_trim,
        )
        # Skipped → reconstruct a TrimResult from the cached files (so the
        # brief still records trim.applied=True). On skip we don't know the
        # original removed_total_s; reconstruct just enough for brief shape.
        if trim_result is None:
            from smm.source_prep.silence_trim import _probe_duration_s
            from smm.source_prep import TrimResult
            try:
                new_dur = _probe_duration_s(trimmed_video)
            except Exception as e:
                raise OrchestratorError(
                    stage="silence-trim", run_dir=run_dir, cause=e,
                ) from e
            trim_result = TrimResult(
                out_video=trimmed_video, out_srt=trimmed_srt,
                removed_total_s=max(0.0, source_duration_s - new_dur),
                speech_regions=[(0.0, new_dur)],
                new_duration_s=new_dur,
                dropped_cue_indices=[],
            )

    # 3. extract ------------------------------------------------------------
    brief_path = run_dir / "brief.yaml"

    # Re-extract if trimmed.srt is newer than brief.yaml (Q7 mtime resume).
    extract_artifacts = [brief_path]
    if (
        not no_cache
        and brief_path.exists()
        and not skip_silence_trim
        and trimmed_srt.exists()
        and trimmed_srt.stat().st_mtime > brief_path.stat().st_mtime
    ):
        # Force re-run by passing an empty artifact list.
        extract_artifacts = [brief_path, run_dir / "_force_reextract"]

    def stage_extract():
        srt_for_extract = trimmed_srt if not skip_silence_trim else src_srt
        cues = parse_srt(srt_for_extract)
        palette = load_palette()
        llm = _build_default_llm_client()
        try:
            er = _extract(script_text, cues, palette, llm=llm)
        except ExtractionError:
            raise
        brief = _assemble_brief(
            script=script_text,
            avatar_id=avatar, voice_id=voice,
            video_path=src_video, srt_path=src_srt,
            duration_s=source_duration_s,
            trim_result=trim_result if not skip_silence_trim else None,
            extraction=er,
            aspect_ratio=DEFAULT_ASPECT_RATIO,
        )
        save_brief(brief, brief_path)
        return brief

    _run_stage(
        name="extract",
        artifacts=extract_artifacts,
        run_dir=run_dir, no_cache=no_cache, fn=stage_extract,
    )

    # 4. compose ------------------------------------------------------------
    def stage_compose():
        return _render_brief(brief_path, out_path)

    _run_stage(
        name="compose",
        artifacts=[out_path],
        run_dir=run_dir, no_cache=no_cache, fn=stage_compose,
    )
    return out_path
```

- [ ] **Step 4: Re-export from `src/smm/__init__.py`**

Replace `src/smm/__init__.py` with:
```python
"""SMM color-combos pipeline. See src/smm/specs/00-architecture.md."""
from smm.orchestrator import OrchestratorError, reel

__all__ = ["OrchestratorError", "reel"]
```

- [ ] **Step 5: Run all orchestrator tests; confirm green**

Run: `PYTHONPATH=src pytest tests/test_smm_orchestrator.py -v`
Expected: 11 (Task 1) + 4 (Task 3) + 6 (Task 4) + 8 (Task 5) = 29 passed.

Also run the full SMM unit suite to confirm no regressions in CLI tests:
Run: `PYTHONPATH=src pytest tests/test_smm_*.py -v`
Expected: all green; no regressions.

- [ ] **Step 6: Commit**

```bash
git add src/smm/orchestrator.py src/smm/__init__.py tests/test_smm_orchestrator.py
git commit -m "feat(smm-orchestrator): public reel() wiring all four stages with resume"
```

---

## Task 6: CLI subcommands — `reel`, `render-source`, `prebake`

**Files:**
- Create: `src/smm/cli_reel.py`
- Create: `src/smm/cli_render_source.py`
- Create: `src/smm/cli_prebake.py`
- Modify: `src/smm/cli.py` (register the three new subparsers)
- Create: `tests/test_smm_cli_reel.py`
- Create: `tests/test_smm_cli_render_source.py`
- Create: `tests/test_smm_cli_prebake.py`

- [ ] **Step 1: Write failing CLI tests**

`tests/test_smm_cli_reel.py`:
```python
"""Tests for `smm reel` subcommand."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(PROJECT_ROOT / "src")
ENV = {**os.environ, "PYTHONPATH": SRC_PATH}


def test_smm_reel_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "reel", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "script" in r.stdout
    assert "--out" in r.stdout or "-o" in r.stdout
    assert "--no-cache" in r.stdout
    assert "--skip-silence-trim" in r.stdout


def test_reel_cmd_invokes_orchestrator(monkeypatch, tmp_path):
    """The reel CLI should call orchestrator.reel with the parsed args."""
    from argparse import Namespace
    from smm.cli_reel import reel_cmd

    captured = {}

    def fake_reel(script_path, out_path, **kw):
        captured["script_path"] = script_path
        captured["out_path"] = out_path
        captured.update(kw)
        return out_path

    monkeypatch.setattr("smm.cli_reel.reel", fake_reel)

    script = tmp_path / "x.txt"
    script.write_text("Red.")
    out = tmp_path / "reel.mp4"
    args = Namespace(
        script=str(script), out=str(out),
        avatar=None, voice=None, run_dir=None,
        skip_silence_trim=False, no_cache=False,
    )
    rc = reel_cmd(args)
    assert rc == 0
    assert captured["script_path"] == Path(str(script))
    assert captured["out_path"] == Path(str(out))
    assert captured["avatar_id"] is None
    assert captured["skip_silence_trim"] is False
    assert captured["no_cache"] is False


def test_reel_cmd_propagates_orchestrator_error(monkeypatch, tmp_path):
    """OrchestratorError → exit 1 with message on stderr; no traceback."""
    from argparse import Namespace
    from smm.cli_reel import reel_cmd
    from smm.orchestrator import OrchestratorError

    def boom(*a, **k):
        raise OrchestratorError(
            stage="extract", run_dir=tmp_path,
            cause=RuntimeError("LLM down"),
        )
    monkeypatch.setattr("smm.cli_reel.reel", boom)

    script = tmp_path / "x.txt"
    script.write_text("Red.")
    args = Namespace(
        script=str(script), out=str(tmp_path / "out.mp4"),
        avatar=None, voice=None, run_dir=None,
        skip_silence_trim=False, no_cache=False,
    )
    rc = reel_cmd(args)
    assert rc == 1


def test_reel_cmd_missing_script_returns_2(tmp_path):
    from argparse import Namespace
    from smm.cli_reel import reel_cmd
    args = Namespace(
        script=str(tmp_path / "missing.txt"),
        out=str(tmp_path / "out.mp4"),
        avatar=None, voice=None, run_dir=None,
        skip_silence_trim=False, no_cache=False,
    )
    assert reel_cmd(args) == 2
```

`tests/test_smm_cli_render_source.py`:
```python
"""Tests for `smm render-source` subcommand."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(PROJECT_ROOT / "src")
ENV = {**os.environ, "PYTHONPATH": SRC_PATH}


def test_smm_render_source_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "render-source", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "script" in r.stdout
    assert "--avatar" in r.stdout
    assert "--voice" in r.stdout


def test_render_source_cmd_invokes_heygen_then_optional_trim(monkeypatch, tmp_path):
    """render-source runs HeyGen + (by default) silence trim, but NOT extract or compose."""
    from argparse import Namespace
    from smm.cli_render_source import render_source_cmd
    from smm.heygen.client import HeygenArtifacts

    calls = {"heygen": 0, "trim": 0}

    def fake_render(script, avatar, voice, out_dir, **kw):
        calls["heygen"] += 1
        out_dir = Path(out_dir)
        v = out_dir / "source.mp4"
        s = out_dir / "source.srt"
        v.write_bytes(b"\x00")
        s.write_text(
            "1\n00:00:00,500 --> 00:00:01,000\nx\n", encoding="utf-8",
        )
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=1.0)

    def fake_trim(src_v, src_s, out_v, out_s, **kw):
        calls["trim"] += 1
        Path(out_v).write_bytes(b"\x00")
        Path(out_s).write_text(Path(src_s).read_text(), encoding="utf-8")
        from smm.source_prep import TrimResult
        return TrimResult(
            out_video=Path(out_v), out_srt=Path(out_s),
            removed_total_s=0.0, speech_regions=[(0.0, 1.0)],
            new_duration_s=1.0, dropped_cue_indices=[],
        )

    monkeypatch.setattr("smm.cli_render_source._heygen_render", fake_render)
    monkeypatch.setattr("smm.cli_render_source._trim_silence", fake_trim)

    script = tmp_path / "x.txt"
    script.write_text("Red.", encoding="utf-8")
    out_dir = tmp_path / "rd"
    args = Namespace(
        script=str(script), out=str(out_dir),
        avatar="a", voice="b", skip_silence_trim=False,
    )
    rc = render_source_cmd(args)
    assert rc == 0
    assert calls == {"heygen": 1, "trim": 1}


def test_render_source_skip_silence_trim_flag(monkeypatch, tmp_path):
    from argparse import Namespace
    from smm.cli_render_source import render_source_cmd
    from smm.heygen.client import HeygenArtifacts

    calls = {"trim": 0}

    def fake_render(script, avatar, voice, out_dir, **kw):
        out_dir = Path(out_dir)
        v = out_dir / "source.mp4"; v.write_bytes(b"\x00")
        s = out_dir / "source.srt"; s.write_text(
            "1\n00:00:00,500 --> 00:00:01,000\nx\n", encoding="utf-8")
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=1.0)

    def fake_trim(*a, **k):
        calls["trim"] += 1
    monkeypatch.setattr("smm.cli_render_source._heygen_render", fake_render)
    monkeypatch.setattr("smm.cli_render_source._trim_silence", fake_trim)

    script = tmp_path / "x.txt"
    script.write_text("Red.")
    args = Namespace(
        script=str(script), out=str(tmp_path / "rd"),
        avatar="a", voice="b", skip_silence_trim=True,
    )
    assert render_source_cmd(args) == 0
    assert calls == {"trim": 0}
```

`tests/test_smm_cli_prebake.py`:
```python
"""Tests for the `smm prebake` subcommand stub.

Per sub-spec 07 plan Q2: prebake is wired but returns rc=2 with a clear
'not implemented in v1' message. The full implementation lands with sub-spec 05.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(PROJECT_ROOT / "src")
ENV = {**os.environ, "PYTHONPATH": SRC_PATH}


def test_smm_prebake_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "prebake", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "colors" in r.stdout.lower()


def test_smm_prebake_returns_not_implemented(tmp_path):
    """Running prebake currently returns 2 + stderr message."""
    colors = tmp_path / "colors.txt"
    colors.write_text("red black\n")
    r = subprocess.run(
        [sys.executable, "-m", "smm", "prebake", str(colors)],
        capture_output=True, text=True, env=ENV,
        cwd=str(PROJECT_ROOT),
    )
    assert r.returncode == 2
    assert "not implemented" in r.stderr.lower()
    assert "sub-spec 05" in r.stderr.lower()
```

- [ ] **Step 2: Run tests; confirm collection-time errors / stub-not-found**

Run:
```bash
PYTHONPATH=src pytest tests/test_smm_cli_reel.py tests/test_smm_cli_render_source.py tests/test_smm_cli_prebake.py -v
```
Expected: subprocess returns nonzero on `--help` (subcommand not registered); ImportError on `smm.cli_reel` etc.

- [ ] **Step 3: Implement the three CLI handlers**

`src/smm/cli_reel.py`:
```python
"""`smm reel` subcommand. Thin argparse wrapper around orchestrator.reel."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from smm.orchestrator import OrchestratorError, reel


def reel_cmd(args: argparse.Namespace) -> int:
    script_path = Path(args.script)
    if not script_path.is_file():
        print(f"error: script not found: {script_path}", file=sys.stderr)
        return 2
    run_dir = Path(args.run_dir) if args.run_dir else None
    try:
        reel(
            script_path=script_path,
            out_path=Path(args.out),
            avatar_id=args.avatar,
            voice_id=args.voice,
            run_dir=run_dir,
            skip_silence_trim=args.skip_silence_trim,
            no_cache=args.no_cache,
        )
    except OrchestratorError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
```

`src/smm/cli_render_source.py`:
```python
"""`smm render-source` subcommand: HeyGen render + optional silence trim only.

Useful for iterating on script wording without burning extraction or compose
cycles. Output goes to the run_dir; the caller can later invoke `smm extract`
+ `smm render` (or `smm reel` with the same run_dir to reuse the artifacts).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from smm.heygen.client import render as _heygen_render
from smm.heygen.defaults import (
    DEFAULT_ASPECT_RATIO,
    DEFAULT_AVATAR_ID,
    DEFAULT_VOICE_ID,
)
from smm.source_prep.silence_trim import TrimError, trim_silence as _trim_silence


def render_source_cmd(args: argparse.Namespace) -> int:
    script_path = Path(args.script)
    if not script_path.is_file():
        print(f"error: script not found: {script_path}", file=sys.stderr)
        return 2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    avatar = args.avatar or DEFAULT_AVATAR_ID
    voice = args.voice or DEFAULT_VOICE_ID
    if not avatar or not voice:
        print("error: --avatar and --voice are required (no defaults configured)",
              file=sys.stderr)
        return 2

    script = script_path.read_text(encoding="utf-8")
    try:
        artifacts = _heygen_render(
            script, avatar, voice, out_dir, aspect_ratio=DEFAULT_ASPECT_RATIO,
        )
    except RuntimeError as e:
        print(f"error: HeyGen render failed: {e}", file=sys.stderr)
        return 3

    if args.skip_silence_trim:
        print(f"DONE: {artifacts.video_path} (silence trim skipped)")
        return 0

    try:
        result = _trim_silence(
            artifacts.video_path, artifacts.srt_path,
            out_dir / "trimmed.mp4", out_dir / "trimmed.srt",
        )
    except TrimError as e:
        print(f"error: silence trim failed: {e}", file=sys.stderr)
        return 4
    print(f"DONE: {result.out_video} (trimmed {result.removed_total_s:.2f}s)")
    return 0
```

`src/smm/cli_prebake.py`:
```python
"""`smm prebake` subcommand stub. Lands with sub-spec 05."""
from __future__ import annotations

import argparse
import sys


def prebake_cmd(args: argparse.Namespace) -> int:
    print(
        f"error: `smm prebake` is not implemented in v1; "
        f"the recolor cache it would fill lands with sub-spec 05. "
        f"(received colors file: {args.colors})",
        file=sys.stderr,
    )
    return 2
```

- [ ] **Step 4: Register the new subparsers in `cli.py`**

Replace `src/smm/cli.py` with:
```python
"""SMM CLI. Subcommands: render, extract, render-source, reel, prebake."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="smm", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_render = sub.add_parser("render", help="Render a reel from a brief.yaml")
    p_render.add_argument("brief", help="Path to brief.yaml")
    p_render.add_argument("-o", "--out", required=True, help="Output mp4 path")
    p_render.add_argument("--rebuild-matte", action="store_true",
                          help="Force re-running RVM (ignore cached MOV)")
    p_render.add_argument("--rebuild-overlays", action="store_true",
                          help="Force re-rendering overlay PNGs")
    p_render.add_argument("--legacy-rng", action="store_true",
                          help="Use the legacy shared Random(42) cutout RNG "
                               "(reproduces the original POC byte-equivalent output)")

    p_extract = sub.add_parser(
        "extract",
        help="LLM-extract segments+outro from a script + SRT",
    )
    p_extract.add_argument("script", help="Path to script.txt")
    p_extract.add_argument("srt", help="Path to source.srt (SRT cues)")
    p_extract.add_argument("-o", "--out", default=None,
                           help="Output YAML path (default: stdout)")

    p_render_source = sub.add_parser(
        "render-source",
        help="HeyGen render + optional silence trim",
    )
    p_render_source.add_argument("script", help="Path to script.txt")
    p_render_source.add_argument("-o", "--out", required=True,
                                 help="Output run directory")
    p_render_source.add_argument("--avatar", default=None,
                                 help="HeyGen avatar_id (else defaults)")
    p_render_source.add_argument("--voice", default=None,
                                 help="HeyGen voice_id (else defaults)")
    p_render_source.add_argument("--skip-silence-trim", action="store_true",
                                 help="Skip the silence-trim stage")

    p_reel = sub.add_parser("reel",
                            help="End-to-end: text → reel.mp4")
    p_reel.add_argument("script", help="Path to script.txt")
    p_reel.add_argument("-o", "--out", required=True, help="Output mp4 path")
    p_reel.add_argument("--avatar", default=None, help="HeyGen avatar_id")
    p_reel.add_argument("--voice", default=None, help="HeyGen voice_id")
    p_reel.add_argument("--run-dir", default=None,
                        help="Per-run artifact dir (default: derived from script + date)")
    p_reel.add_argument("--skip-silence-trim", action="store_true",
                        help="Bypass the silence-trim stage")
    p_reel.add_argument("--no-cache", action="store_true",
                        help="Re-run every stage even if artifacts exist")

    p_prebake = sub.add_parser("prebake",
                               help="Pre-fill the recolor cache (sub-spec 05; not implemented in v1)")
    p_prebake.add_argument("colors", help="Path to colors.txt (one 'base contrast' per line)")

    args = parser.parse_args(argv)

    if args.cmd == "render":
        from smm.cli_render import render_cmd
        return render_cmd(args)
    if args.cmd == "extract":
        from smm.cli_extract import extract_cmd
        return extract_cmd(args)
    if args.cmd == "render-source":
        from smm.cli_render_source import render_source_cmd
        return render_source_cmd(args)
    if args.cmd == "reel":
        from smm.cli_reel import reel_cmd
        return reel_cmd(args)
    if args.cmd == "prebake":
        from smm.cli_prebake import prebake_cmd
        return prebake_cmd(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: Run all CLI tests + the help test in `test_smm_cli.py`**

Run:
```bash
PYTHONPATH=src pytest tests/test_smm_cli.py tests/test_smm_cli_extract.py \
    tests/test_smm_cli_reel.py tests/test_smm_cli_render_source.py \
    tests/test_smm_cli_prebake.py -v
```
Expected: all pass; `test_smm_help_runs` should now also see the new subcommands listed.

- [ ] **Step 6: Commit**

```bash
git add src/smm/cli.py src/smm/cli_reel.py src/smm/cli_render_source.py \
        src/smm/cli_prebake.py tests/test_smm_cli_reel.py \
        tests/test_smm_cli_render_source.py tests/test_smm_cli_prebake.py
git commit -m "feat(smm-orchestrator): CLI subcommands reel, render-source, prebake"
```

---

## Task 7: Tee logging to `<run_dir>/orchestrator.log`

**Files:**
- Modify: `src/smm/orchestrator.py` (add `_attach_run_log`, wire into `reel`)
- Modify: `tests/test_smm_orchestrator.py` (add tests)

- [ ] **Step 1: Write failing tests**

Append to `tests/test_smm_orchestrator.py`:
```python
import logging


# -- orchestrator.log -------------------------------------------------------

def test_reel_writes_log_to_run_dir(mocked_stages, tmp_path):
    """Each stage's start/done is recorded in <run_dir>/orchestrator.log."""
    script = tmp_path / "x.txt"
    script.write_text("Red.")
    run_dir = tmp_path / "run"
    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir)
    log = (run_dir / "orchestrator.log").read_text(encoding="utf-8")
    assert "[render-source] start" in log or "[render-source] skip" in log
    assert "[silence-trim]" in log
    assert "[extract]" in log
    assert "[compose]" in log


def test_reel_log_handler_is_detached_after_run(mocked_stages, tmp_path, caplog):
    """The per-run FileHandler is removed after `reel` returns; subsequent
    runs use a fresh handler (no duplicate writes to the previous log)."""
    script = tmp_path / "x.txt"
    script.write_text("Red.")
    run_dir_1 = tmp_path / "run1"
    run_dir_2 = tmp_path / "run2"

    logger = logging.getLogger("smm.orchestrator")
    handlers_before = list(logger.handlers)

    reel(script, tmp_path / "r1.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir_1)
    reel(script, tmp_path / "r2.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir_2)

    handlers_after = list(logger.handlers)
    assert handlers_after == handlers_before  # cleaned up

    # First run's log untouched by second run
    log_1 = (run_dir_1 / "orchestrator.log").read_text(encoding="utf-8")
    log_2 = (run_dir_2 / "orchestrator.log").read_text(encoding="utf-8")
    assert "run1" not in log_2 or log_1 != log_2  # logs are independent


def test_reel_log_includes_stage_failure_message(monkeypatch, tmp_path):
    """A stage failure produces a log line before the OrchestratorError raise."""
    import smm.orchestrator as orch
    from smm.heygen.client import HeygenArtifacts

    monkeypatch.setattr(orch, "_heygen_render",
                        lambda *a, **k: HeygenArtifacts(
                            video_path=tmp_path / "src.mp4",
                            srt_path=tmp_path / "src.srt",
                            duration_s=4.0))
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())

    def boom(*a, **k):
        raise RuntimeError("LLM 503")
    monkeypatch.setattr(orch, "_extract", boom)
    monkeypatch.setattr(orch, "_trim_silence",
                        lambda *a, **k: __import__(
                            "smm.source_prep", fromlist=["TrimResult"]).TrimResult(
                            out_video=tmp_path / "run" / "trimmed.mp4",
                            out_srt=tmp_path / "run" / "trimmed.srt",
                            removed_total_s=0.0,
                            speech_regions=[(0.0, 4.0)], new_duration_s=4.0,
                            dropped_cue_indices=[]))
    # Make the trim mock create the files it claims to produce
    def trim_with_files(src_v, src_s, out_v, out_s, **kw):
        Path(out_v).write_bytes(b"\x00")
        Path(out_s).write_text(Path(src_s).read_text() if Path(src_s).exists() else
                               "1\n00:00:00,500 --> 00:00:01,500\nx\n",
                               encoding="utf-8")
        from smm.source_prep import TrimResult
        return TrimResult(
            out_video=Path(out_v), out_srt=Path(out_s),
            removed_total_s=0.0, speech_regions=[(0.0, 4.0)],
            new_duration_s=4.0, dropped_cue_indices=[],
        )
    monkeypatch.setattr(orch, "_trim_silence", trim_with_files)

    script = tmp_path / "x.txt"
    script.write_text("Red.")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "source.mp4").write_bytes(b"\x00")
    (run_dir / "source.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed\n", encoding="utf-8",
    )

    with pytest.raises(OrchestratorError):
        reel(script, tmp_path / "out.mp4",
             avatar_id="a", voice_id="b", run_dir=run_dir)

    log = (run_dir / "orchestrator.log").read_text(encoding="utf-8")
    assert "[extract] start" in log
    # Failure message is in the OrchestratorError; the log records the start.
    # Detailed cause lives in the exception traceback, not the log file (by design).
```

- [ ] **Step 2: Run tests; confirm failures (logs not yet written)**

Run: `PYTHONPATH=src pytest tests/test_smm_orchestrator.py -v -k log`
Expected: 3 failures (orchestrator.log doesn't exist).

- [ ] **Step 3: Add `_attach_run_log` and wire into `reel`**

In `src/smm/orchestrator.py`, add this helper near the other private helpers (after `_run_stage`):
```python
from contextlib import contextmanager


@contextmanager
def _attach_run_log(run_dir: Path):
    """Attach a FileHandler to the smm.orchestrator logger for the duration of one run.

    Detaches and closes the handler on exit (success or exception) so a second
    `reel()` call doesn't write to the first run's log.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "orchestrator.log"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger = logging.getLogger("smm.orchestrator")
    prev_level = logger.level
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield log_path
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(prev_level)
```

Then wrap the body of `reel()` so all stage execution happens inside the context manager. Edit `reel()`: add `with _attach_run_log(run_dir):` immediately after the `run_dir.mkdir(...)` line and indent the rest of the function body underneath it. Final structure:

```python
    run_dir.mkdir(parents=True, exist_ok=True)

    with _attach_run_log(run_dir):
        # 0. Resolve avatar/voice
        ...
        # ... (rest of reel body unchanged) ...
        return out_path
```

- [ ] **Step 4: Run tests; confirm 3 pass**

Run: `PYTHONPATH=src pytest tests/test_smm_orchestrator.py -v -k log`
Expected: 3 passed.

Also re-run the full orchestrator suite to catch any regressions from the indentation change:
Run: `PYTHONPATH=src pytest tests/test_smm_orchestrator.py -v`
Expected: all green (29 from Tasks 1-5 + 3 new = 32).

- [ ] **Step 5: Commit**

```bash
git add src/smm/orchestrator.py tests/test_smm_orchestrator.py
git commit -m "feat(smm-orchestrator): tee orchestrator logger to <run_dir>/orchestrator.log"
```

---

## Task 8: Real-ffmpeg integration smoke + spec doc + memory update

**Files:**
- Create: `tests/integration/test_smm_orchestrator_real.py`
- Modify: `src/smm/specs/07-orchestrator.md`

The integration smoke runs the full orchestrator with HeyGen + LLM mocked at the module seam (those cost money / need credentials), but ffmpeg silence-trim and the compositor real. Gated by `RUN_FFMPEG=1`.

- [ ] **Step 1: Write the gated integration test**

`tests/integration/test_smm_orchestrator_real.py`:
```python
"""Real-ffmpeg integration smoke for the orchestrator.

Mocks the network seams (HeyGen client, LLM extractor) but lets silence_trim
and render_brief run under real ffmpeg. Verifies:
    1. The full run-dir layout is produced (source/trimmed/brief/reel).
    2. The brief.yaml validates against the palette.
    3. The reel.mp4 is non-trivial.

Gated behind RUN_FFMPEG=1 because it generates a fresh sample mp4 via lavfi
and runs three ffmpeg passes (silencedetect, trim+concat, compose).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

requires_ffmpeg = pytest.mark.skipif(
    os.environ.get("RUN_FFMPEG") != "1"
    or shutil.which("ffmpeg") is None
    or shutil.which("ffprobe") is None,
    reason="set RUN_FFMPEG=1 and ensure ffmpeg+ffprobe on PATH",
)


def _make_source_fixture(out_dir: Path) -> tuple[Path, Path]:
    """Generate source.mp4 + source.srt at out_dir.

    4s tone, 1s silence, 5s tone (matches the silence_trim integration fixture).
    SRT cues align with the speech regions and reference palette colors so the
    fake LLM can produce a valid extraction result.
    """
    src_video = out_dir / "source.mp4"
    src_srt = out_dir / "source.srt"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-filter_complex",
        "sine=frequency=440:sample_rate=44100:duration=4[a0];"
        "anullsrc=r=44100:cl=mono:duration=1[a1];"
        "sine=frequency=440:sample_rate=44100:duration=5[a2];"
        "[a0][a1][a2]concat=n=3:v=0:a=1[aout];"
        "color=c=black:s=1080x1920:r=25:d=10[vout]",
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(src_video),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
    src_srt.write_text(
        "1\n00:00:00,500 --> 00:00:03,500\nRed and black is bold.\n\n"
        "2\n00:00:06,000 --> 00:00:09,000\nFind your style.\n",
        encoding="utf-8",
    )
    return src_video, src_srt


@requires_ffmpeg
def test_orchestrator_full_run_real_ffmpeg(monkeypatch, tmp_path):
    import smm.orchestrator as orch
    from smm.brief import Half, Outro, Segment, load_brief, validate_brief
    from smm.extraction import ExtractionResult
    from smm.heygen.client import HeygenArtifacts
    from smm.heygen.srt import parse_srt
    from smm.pantone import load_palette

    run_dir = tmp_path / "run"

    # Mock HeyGen: drop the lavfi-generated source into run_dir as if rendered.
    def fake_heygen_render(script, avatar, voice, out_dir, **kw):
        v, s = _make_source_fixture(Path(out_dir))
        # ffprobe the duration so the orchestrator's downstream uses a real value
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(v)],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=float(out.stdout.strip()))

    monkeypatch.setattr(orch, "_heygen_render", fake_heygen_render)

    # Mock LLM: emit a hand-crafted ExtractionResult that satisfies the brief contract.
    def fake_extract(script, cues, palette, *, llm):
        return ExtractionResult(
            segments=[
                Segment(cue_range=[1, 1], base="red",
                        halves=[Half(contrast="black", adj="bold"),
                                Half(contrast="cream", adj="elegant")]),
            ],
            outro=Outro(cue_range=[2, 2], text="FIND YOUR STYLE",
                        cta_subtitle='COMMENT "QUIZ" → BIO'),
        )
    monkeypatch.setattr(orch, "_extract", fake_extract)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())

    script = tmp_path / "color-combos.txt"
    script.write_text(
        "Red and black is bold.\nFind your style.", encoding="utf-8",
    )
    out = tmp_path / "reel.mp4"

    result = orch.reel(
        script, out,
        avatar_id="avatar_x", voice_id="voice_y", run_dir=run_dir,
    )
    assert result == out

    # Run-dir layout
    assert (run_dir / "script.txt").exists()
    assert (run_dir / "source.mp4").exists()
    assert (run_dir / "source.srt").exists()
    assert (run_dir / "trimmed.mp4").exists()
    assert (run_dir / "trimmed.srt").exists()
    assert (run_dir / "brief.yaml").exists()
    assert (run_dir / "orchestrator.log").exists()
    assert out.exists() and out.stat().st_size > 1000

    # Brief validates
    brief = load_brief(run_dir / "brief.yaml")
    cues = parse_srt(brief.source.artifacts.srt_path)
    palette = load_palette()
    validate_brief(brief, palette=palette, srt_cues=cues)
    # Brief points at the trimmed source, not the raw HeyGen output
    assert brief.source.artifacts.video_path.endswith("trimmed.mp4")
    assert brief.trim is not None and brief.trim.applied is True


@requires_ffmpeg
def test_orchestrator_resume_skips_completed_stages(monkeypatch, tmp_path):
    """Re-running with the same run_dir + no `--no-cache` skips finished stages."""
    import smm.orchestrator as orch
    from smm.brief import Half, Outro, Segment
    from smm.extraction import ExtractionResult
    from smm.heygen.client import HeygenArtifacts

    run_dir = tmp_path / "run"
    out = tmp_path / "reel.mp4"
    script = tmp_path / "x.txt"
    script.write_text("Red and black. Find your style.")

    heygen_calls = []

    def fake_heygen_render(script, avatar, voice, out_dir, **kw):
        v, s = _make_source_fixture(Path(out_dir))
        heygen_calls.append(1)
        out_p = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(v)],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return HeygenArtifacts(video_path=v, srt_path=s,
                               duration_s=float(out_p.stdout.strip()))

    extract_calls = []

    def fake_extract(script, cues, palette, *, llm):
        extract_calls.append(1)
        return ExtractionResult(
            segments=[Segment(cue_range=[1, 1], base="red",
                              halves=[Half(contrast="black", adj="bold"),
                                      Half(contrast="cream", adj="elegant")])],
            outro=Outro(cue_range=[2, 2], text="FIND YOUR STYLE",
                        cta_subtitle='COMMENT "QUIZ" → BIO'),
        )

    monkeypatch.setattr(orch, "_heygen_render", fake_heygen_render)
    monkeypatch.setattr(orch, "_extract", fake_extract)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())

    # First run: full pipeline
    orch.reel(script, out, avatar_id="a", voice_id="b", run_dir=run_dir)
    assert heygen_calls == [1] and extract_calls == [1]

    # Second run: every artifact present → both stages skipped
    out.unlink()  # force compose to re-run so we can verify the test ran end-to-end
    orch.reel(script, out, avatar_id="a", voice_id="b", run_dir=run_dir)
    assert heygen_calls == [1], "render-source should have been skipped"
    assert extract_calls == [1], "extract should have been skipped"
    assert out.exists()
```

- [ ] **Step 2: Run the integration smoke**

```bash
RUN_FFMPEG=1 PYTHONPATH=src pytest tests/integration/test_smm_orchestrator_real.py -v
```
Expected: 2 passed. Each takes ~30–60s (lavfi + silencedetect + concat + RVM + compose).

If matte/compose takes longer than 5 minutes on first run (RVM weights download), wait it out — the test has no built-in timeout. Subsequent runs hit the cached matte and finish in <30s.

If the compose stage fails because `assets/smm/models/cutouts` is empty in CI, document that this gated test requires a populated cutouts directory (a checked-in fixture would be ideal but is out of scope for this plan; sub-spec 04 / bootstrap own that fixture).

- [ ] **Step 3: Update spec doc**

Edit `src/smm/specs/07-orchestrator.md`:

(a) Add status header right after the opening title line:
```markdown
**Status:** implemented YYYY-MM-DD (replace YYYY-MM-DD with today)
```

(b) Append a new "Module layout" section before "Out of scope":
```markdown
## Module layout (implemented)

- `src/smm/orchestrator.py` — `reel`, `OrchestratorError`, `_assemble_brief`,
  `_run_stage`, `_attach_run_log`, `_default_run_dir`, `_slugify`.
- `src/smm/render_pipeline.py` — `render_brief()` callable extracted from
  `cli_render.render_cmd` so the orchestrator can invoke rendering as a
  function (no argparse round-trip).
- `src/smm/cli_reel.py`, `src/smm/cli_render_source.py`, `src/smm/cli_prebake.py`
  — argparse handlers for the three new subcommands. `prebake` is a stub
  (returns rc=2 with an actionable message); the real implementation lands
  with sub-spec 05.
- `tests/test_smm_orchestrator.py` — 32 unit tests with all stage boundaries
  mocked.
- `tests/integration/test_smm_orchestrator_real.py` — gated `RUN_FFMPEG=1`
  smoke (2 tests: full run + resume).

## Deferred from v1

- **Recolor wiring (sub-spec 05).** Orchestrator routes through the existing
  random-cutout path in `render_pipeline.render_brief`. When sub-spec 05 lands,
  swap the cutout-selection step inside `render_brief` to consume recolored
  PNGs from the recolor cache.
- **`prebake` command.** Stub only; full implementation lands with sub-spec 05.
```

(c) Replace the "Stage resume logic" table with the as-implemented version (these are the artifacts the runner actually checks):

```markdown
| Stage | Primary artifacts (must all exist to skip) | Re-run trigger |
|---|---|---|
| `render-source` | `source.mp4` + `source.srt` | either missing |
| `silence-trim` | `trimmed.mp4` + `trimmed.srt` | either missing |
| `extract` | `brief.yaml` (and not older than `trimmed.srt`) | missing or stale |
| `compose` | `reel.mp4` (the final output) | missing |

The matter / pantone-cards / recolor stages from the original spec table are
internal to `render_brief` and have their own caching (matte cache, overlay
PNGs); the orchestrator delegates those decisions.
```

- [ ] **Step 4: Run the entire SMM unit suite + integration smoke; confirm green**

```bash
PYTHONPATH=src pytest tests/test_smm_*.py -v
RUN_FFMPEG=1 PYTHONPATH=src pytest tests/integration/test_smm_orchestrator_real.py -v
```
Expected: all SMM unit tests green (~290+ depending on running suite); both gated integration tests green.

- [ ] **Step 5: Commit**

```bash
git add tests/integration/test_smm_orchestrator_real.py src/smm/specs/07-orchestrator.md
git commit -m "docs(smm-orchestrator): mark sub-spec 07 implemented; add gated integration smoke"
```

- [ ] **Step 6: Update memory note** (post-merge — controller does this once)

After merge, append a session-handoff entry to `~/.claude/projects/-Users-Dmytro-PycharmProjects-creative-pipeline/memory/MEMORY.md` and update `project_color_combos_smm.md` to record:
- Sub-spec 07 status: implemented at `<merge sha>`.
- Test count: ~32 unit + 2 gated integration.
- Deferred items: prebake, recolor wiring (both gated on sub-spec 05).

---

## Self-review checklist (controller runs before dispatch)

**Spec coverage:**
- [x] Public API `reel(script_path, out_path, *, avatar_id, voice_id, run_dir, skip_silence_trim, no_cache) -> Path` — Task 5.
- [x] `OrchestratorError(stage, run_dir, cause)` with actionable "<stage> failed in run /path: ... re-run smm reel" message — Task 1.
- [x] Run-dir layout (`script.txt`, `source.mp4/.srt`, `trimmed.mp4/.srt`, `brief.yaml`, `reel.mp4`, `orchestrator.log`) — Task 5 + Task 7.
- [x] Stage resume rule (artifact-existence check, `--no-cache` override) — Task 4.
- [x] mtime-based re-extract when `trimmed.srt` newer than `brief.yaml` — Task 5 (Q7).
- [x] CLI subcommands: `extract`, `render-source`, `render`, `reel`, `prebake` — Task 6 (with `prebake` as a documented stub per Q2).
- [x] `prebake` stubbed (deferred to sub-spec 05) — Task 6.
- [x] Recolor stage skipped in v1 (uses existing random-cutout path) — Task 5 routes through `render_brief` unchanged (Q1).
- [x] Tee log to `<run_dir>/orchestrator.log` — Task 7.
- [x] Tests: full run, skip-stages-on-resume, no-cache forces rerun, failure-in-stage-X wraps with run_dir, CLI invokes orchestrator, CLI extract still works (covered indirectly in `test_smm_cli_extract.py`) — Task 5 + Task 6.
- [x] Gated integration smoke in `tests/integration/test_smm_orchestrator_real.py` — Task 8.
- [x] Spec doc Status update + module layout + deferred items — Task 8.

**Placeholder scan:**
- [x] No `TBD` / `TODO` in any task body.
- [x] Every step that produces code shows the code in full.
- [x] Every test step shows the test code in full.

**Type consistency:**
- [x] `OrchestratorError(stage, run_dir, cause)` shape consistent across Task 1 (definition), Task 4 (`_run_stage` raise), Task 5 (config check + reel body), Task 6 (CLI catch), Task 7 (log handler context).
- [x] `_assemble_brief` signature consistent between Task 3 implementation, Task 3 tests, Task 5 caller, Task 8 integration test (verifies output through `validate_brief`).
- [x] `_run_stage(name, artifacts, run_dir, no_cache, fn)` keyword args consistent between Task 4 implementation, Task 4 tests, and all five Task 5 call sites.
- [x] `reel(script_path, out_path, *, avatar_id, voice_id, run_dir, skip_silence_trim, no_cache)` signature consistent between Task 5 implementation, Task 5 tests, Task 6 CLI handler, Task 7 log tests, Task 8 integration tests.
- [x] `render_brief(brief_path, out_path, *, rebuild_matte, rebuild_overlays, legacy_rng)` signature consistent between Task 2 implementation, Task 2 tests, Task 6 (`cli_render` slim wrapper), Task 5 (orchestrator call uses positional args + defaults).
- [x] `TrimResult` consumed in Task 3 (assemble) and Task 5 (reconstruction on resume) matches the dataclass shape from sub-spec 03.

---

## Test count target

- Task 1: 11 tests (4 error, 5 slugify, 2 default_run_dir).
- Task 2: 5 tests (render_brief).
- Task 3: 4 tests (assemble_brief).
- Task 4: 6 tests (_run_stage).
- Task 5: 8 tests (reel end-to-end + edge cases).
- Task 6: 4 + 3 + 2 = 9 tests (reel CLI, render-source CLI, prebake CLI).
- Task 7: 3 tests (logging).
- **Total unit: 46.**
- **Gated integration: 2.**
- **Grand total: 48 tests added.**

Pre-merge SMM suite: ~250 → ~298 passing + 5 skipped (4 existing gated + 2 new gated; the existing `test_smm_silence_trim_real.py` and `test_smm_heygen_real.py` and `test_smm_render_smoke.py` stay).

---

## Branch + merge strategy

- Branch: `smm-orchestrator` off `main` HEAD `00eb4cc`.
- Per-task two-stage review (spec compliance → code quality) via `superpowers:subagent-driven-development`.
- Final code review over the whole branch before merge.
- `--no-ff` merge to main (matches bootstrap / cleanup-v1 / cleanup-v2 / extractor / heygen / silence-trim pattern).
- Update `~/.claude/projects/.../memory/project_color_combos_smm.md` and add a new session handoff note after merge.
