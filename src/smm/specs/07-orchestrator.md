# Sub-spec 07 — End-to-end orchestrator

**Status:** implemented 2026-05-04
**Parent:** `00-architecture.md`
**Module:** `src/smm/orchestrator.py` + `src/smm/cli.py`
**Depends on:** every other sub-spec.

## Goal

Glue the stages together so `smm reel <script.txt> -o reel.mp4` runs end-to-end with no manual steps. Resumable: if a stage fails, re-running picks up from the last successful artifact.

## Public API

```python
# src/smm/orchestrator.py

def reel(
    script_path: Path,
    out_path: Path,
    *,
    avatar_id: str | None = None,
    voice_id: str | None = None,
    run_dir: Path | None = None,             # default: derived from script name + date
    skip_silence_trim: bool = False,
    no_cache: bool = False,
) -> Path:
    """End-to-end: text → reel.mp4.

    Stages: render-source → silence-trim → extract → compose.
    Each stage is skipped if its output artifact already exists in run_dir.

    Raises:
        OrchestratorError: stage-level failure with context (which stage,
            which artifact, run_dir for inspection).
    """
```

## Run directory layout

```
assets/smm/runs/2026-04-30_color-combos/
├── script.txt                       # copy of input
├── source.mp4                       # HeyGen output
├── source.srt
├── trimmed.mp4                      # after silence trim
├── trimmed.srt
├── matted.mov                       # RVM speaker matte
├── brief.yaml                       # extractor output (final)
├── overlays/
│   ├── state_00_back.png
│   ├── state_00_front.png
│   └── ...
├── reel.mp4                         # final output
└── orchestrator.log
```

## Stage resume logic

For each stage, check whether its primary artifact already exists in run_dir. If yes, skip the stage and log; if no, run it.

| Stage | Primary artifacts (must all exist to skip) | Re-run trigger |
|---|---|---|
| `render-source` | `source.mp4` + `source.srt` | either missing |
| `silence-trim` | `trimmed.mp4` + `trimmed.srt` | either missing |
| `extract` | `brief.yaml` (and not older than `trimmed.srt`) | missing or stale |
| `compose` | `reel.mp4` (the final output) | missing |

The matter / pantone-cards / recolor stages from the original spec table are
internal to `render_brief` and have their own caching (matte cache, overlay
PNGs); the orchestrator delegates those decisions.

`--no-cache` flag forces re-run of all stages (still uses the run_dir, just overwrites).

## CLI surface

`src/smm/cli.py`:

```python
import argparse

def main():
    parser = argparse.ArgumentParser(prog="smm")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_extract = sub.add_parser("extract")
    # ... (per CLI table in 00-architecture.md)

    p_render_source = sub.add_parser("render-source")
    p_render = sub.add_parser("render")
    p_reel = sub.add_parser("reel")
    p_prebake = sub.add_parser("prebake")

    args = parser.parse_args()
    args.func(args)
```

Each subcommand maps to one orchestrator function. `reel` is the all-in-one; the others are individual stages for debugging.

## prebake command

`smm prebake <colors.txt>` — one-time Gemini batch fill of the recolor cache.

Input format (`colors.txt`):
```
red black
pink white
pink navy
blue white
blue brown
yellow white
yellow black
gray black
gray burgundy
purple white
purple black
```

For each line, generate all `(base, contrast, src_idx)` combinations across the source cutout pool. Logs progress and skips entries already in the cache.

Reuses `src/smm/recolor/pipeline.py` directly — prebake is just a batch invocation, not new logic.

## Tests

```
tests/test_orchestrator.py
  - test_reel_skips_stages_with_existing_artifacts
  - test_reel_full_run_creates_run_dir_layout
  - test_reel_no_cache_forces_rerun
  - test_reel_failure_in_stage_X_leaves_earlier_artifacts
  - test_cli_reel_invokes_orchestrator
  - test_cli_extract_does_not_render
```

Stages are mocked at module boundaries (`heygen.client.render`, `extraction.extractor.extract`, etc.) so orchestrator tests don't hit external APIs or run real ffmpeg.

Integration test in `tests/integration/test_reel_end_to_end.py` runs the full pipeline against a fixture script and pre-warmed caches; gated by `RUN_EXTERNAL=0` for compositor-only or `RUN_EXTERNAL=1` for full pipeline.

## Failure handling

- Each stage raises its own typed error.
- Orchestrator catches at stage boundaries and re-raises as `OrchestratorError(stage=..., run_dir=..., cause=...)` with a clear message: `"render-source failed in run /path/to/run_dir: <cause>. Inspect artifacts and re-run smm reel to resume."`
- Logs every stage start/end + duration to `orchestrator.log` in the run_dir.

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
- `tests/test_smm_orchestrator.py` — 33 unit tests with all stage boundaries
  mocked.
- `tests/integration/test_smm_orchestrator_real.py` — gated `RUN_FFMPEG=1`
  smoke (2 tests: full run + resume).

## Deferred from v1

- **Recolor wiring (sub-spec 06 cutover).** Sub-spec 05 (color-matched models,
  merged 2026-05-05 at `d5d6792` + cleanup at `f9364f9`) shipped
  `recolor_for_segment(base, contrast, n, *, source_cutouts=None, cache_dir=None,
  gemini=None, rematte_fn=None, palette=None)`
  and the persistent cache, but the orchestrator's `render_pipeline.render_brief`
  still selects cutouts via the legacy random-pool path (`_stable_seed`). Wiring
  this in is sub-spec 06's (compositor R3+R5) job. Integration notes:
  - Recolor cache lives at `assets/smm/recolored_cache/` — global, shared across
    runs (good: amortizes cost across briefs).
  - `--no-cache` clears per-run render artifacts but does NOT touch the recolor
    cache; the only in-code invalidation is bumping `_PROMPT_VERSION` in
    `src/smm/recolor/pipeline.py`. Document this in the orchestrator's `--help`
    when wiring lands.
  - Brief mtime resume (extract re-runs if `trimmed.srt.mtime > brief.yaml.mtime`):
    a re-extracted brief may emit different `(base, contrast)` pairs; the cache
    serves new combos correctly and old combos stay on disk forever (acceptable —
    cost is bounded by the 12×12 palette × source-pool size).
  - First-run cost surface: ~24 Gemini calls (~$1) for a 6-segment brief. RVM
    weight load adds ~1-3s + ~50MB torch.hub download on first ever run.
- **`prebake` command.** Stub only; full implementation deferred to a future
  sub-spec. Lazy-fill via `smm reel` is the v1 workaround.

## Out of scope

- Distributed execution / queue runner — v1 is single-process, single-machine. Batch generation = a shell loop calling `smm reel` per script.
- Run dir cleanup policy — v1 keeps everything; user manages disk.
- Per-stage retry/backoff — handled inside individual stages (e.g., HeyGen client retries 5xx); orchestrator doesn't add a retry layer on top.
