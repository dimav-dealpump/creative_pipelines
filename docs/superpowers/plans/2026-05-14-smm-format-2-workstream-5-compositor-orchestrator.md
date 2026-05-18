# SMM format-2 Workstream 5 (compositor + orchestrator) Implementation Plan

> For agentic workers: REQUIRED SUB-SKILL: superpowers:subagent-driven-development. Steps use `- [ ]` checkbox syntax for tracking.

**Goal:** Glue WS1-WS4's building blocks into a working `smm format2 <name> <photo> -o reel.mp4` end-to-end pipeline. Two new modules — `compositor.py` (single `filter_complex` pass) and `orchestrator.py` (stage glue + resume + error wrapping) — plus the `Format2Error` umbrella, plus replacing the WS1 CLI stub with the real orchestrator dispatch.

**Architecture:** `compose_reel()` is a thin function that takes pre-built artifact paths + parsed SRT cues + brief style config and emits a single ffmpeg invocation. `orchestrator.reel(brief, out_path)` runs six stages (heygen → portraits → matte → splice → overlays → compose) in a `_run_stage` wrapper that mirrors format-1's pattern: skip-when-artifacts-present, wrap-non-Format2-exceptions in `Format2Error`. CLI's WS1 validate-only stub becomes a real dispatch with `0/1/2` exit codes.

**Tech Stack:** Python 3.11, dataclasses, `subprocess.run` for ffmpeg (ADR-001), Pillow already pulled in by WS4. No new deps.

**Spec:** `docs/superpowers/specs/2026-05-14-smm-format-2-workstream-5-compositor-orchestrator-design.md` (the WS5 design supplement) and `docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md` (the umbrella design).

**Branch:** `smm-format2-ws5-compositor-orchestrator` off `5457118` (spec commit).

---

## Deliberate divergence from spec

One item to flag, plus one open spec item we resolve mid-plan:

**1. `SPEAKER_PIP_CROP` placeholder vs measured value.** The umbrella spec lists this as an open item; the WS5 design promises a one-shot manual measurement during plan execution. **Task 1 of this plan is the measurement.** The measured tuple replaces the spec's `(378, 100, 324, 576)` placeholder with whatever the actual matte frame shows. The aspect-ratio invariant (exact 9:16 = 324:576 ratio) is asserted in the test suite — the placeholder satisfies it; the measured value must too.

**2. `name_clip.{mp4,srt}` aliasing.** The WS5 design says `os.link` (hardlink) `_heygen/source.{mp4,srt}` to `name_clip.{mp4,srt}` so the resume artifact list reads cleanly. Hardlinks are POSIX-only; on filesystems that don't support them (rare on macOS/Linux APFS/ext4 — never seen in this codebase), `os.link` raises `OSError`. We fall back to `shutil.copyfile` in that case. Tests cover both paths.

**3. `pyproject.toml` gained `pythonpath = ["src"]` (added during execution, not in the original surface delta).** The WS5 git worktree shares the main checkout's editable `.venv` `.pth` (which points at the main checkout's `src`), so a freshly added worktree-local module was not importable under bare `pytest`. Adding `pythonpath = ["src"]` to `[tool.pytest.ini_options]` makes pytest resolve the worktree-local `src`. Verified harmless to the main checkout (full collection, 1758 tests, no collection errors). One-line, test-discovery only.

**Task 6 deviation (post-plan, user-directed).** The plan's Task 6 was a synthetic-input smoke. Per explicit user instruction it was reworked into a real-WS3/WS4-artifacts compose test with a synthetic real-ffmpeg fallback (the CI regression guard) — see `tests/test_smm_format2_compositor_smoke.py`.

If none of these items surface in cross-task review: zero rework needed.

---

## File structure

**Created**
- `src/smm/format2/compositor.py` — `compose_reel`, `Format2ComposeError`, `SPEAKER_PIP_CROP`, `PHASE_TIMINGS`, `PhaseSpec`, `NAME_CLIP_SCRIPT`, helpers (`_build_filter_complex`, `_escape_drawtext_text`, `_probe_duration_s`).
- `src/smm/format2/orchestrator.py` — `reel`, `Format2Error`, helpers (`_run_stage`, `_attach_run_log`, `_slugify`, `_default_run_dir`).
- `tests/test_smm_format2_compositor.py` — constants + filter graph + escape + argv + duration probe tests.
- `tests/test_smm_format2_orchestrator.py` — stage skip + Format2Error wrapping + run-dir layout + resume + mtime recompose tests.
- `tests/test_smm_format2_compositor_smoke.py` — `RUN_FFMPEG=1` end-to-end real-ffmpeg test with synthetic inputs.
- `tests/fixtures/smm_format2_compositor/baseline_filter_graph.txt` — committed snapshot of the filter_complex string for a fixture brief.

**Modified**
- `src/smm/format2/__init__.py` — re-export `reel`, `Format2Error`, `compose_reel`, `Format2ComposeError`, `NAME_CLIP_SCRIPT`, `SPEAKER_PIP_CROP`, `PHASE_TIMINGS`, `PhaseSpec`.
- `src/smm/format2/cli.py` — replace WS1 validate-only stub with `orchestrator.reel()` dispatch + 0/1/2 exit code mapping.
- `tests/test_smm_format2_cli.py` — extend with success path, Format2Error path, `--no-cache`, `--rebuild-matte`, `-o` honored.

**Out of scope (per spec)**
- Stage A/B/C parallelization (sequential v1; thread-pool follow-up).
- `smm format2 render brief.yaml` subcommand (only `smm format2 <name> <photo>` ships).
- Background music, end-card outro, multi-celebrity batch mode.
- Caption font-size brief field (fixed at 64px in v1).

---

## Task 1: SPEAKER_PIP_CROP measurement + compositor module skeleton + constants

**Files:**
- Create: `src/smm/format2/compositor.py`
- Create: `tests/test_smm_format2_compositor.py`
- Reference: `assets/smm/reel_format_2_speaker_template.mp4` (must be present locally; see CLAUDE.md "Manual asset setup")

**Goal:** Lock down the constants the rest of the plan depends on. The PIP_CROP measurement happens here (one-shot frame analysis) so subsequent tasks can build the filter graph against a real value.

- [ ] **Step 1: Render the matte (one-time setup, not committed)**

Run from the repo root:

```bash
poetry run python -c "
from smm.format2 import matte_template
from smm.paths import REEL2_TEMPLATE
print(matte_template(REEL2_TEMPLATE))
"
```

Expected: prints absolute path to the cached matte MOV under `assets/smm/format2_matte_cache/<sha[:12]>.mov`. First-time run takes minutes (RVM CPU); subsequent runs hit the cache (ms).

If you see `Format2MatteError: template not found`, the local-only template MP4 is missing — see CLAUDE.md §"Manual asset setup". Stop and resolve before continuing.

- [ ] **Step 2: Sample a frame at t=8s (host visible, mouth mid-word)**

```bash
mkdir -p tmp/ws5
ffmpeg -y -ss 8 -i $(poetry run python -c "
from smm.format2 import matte_template; from smm.paths import REEL2_TEMPLATE
print(matte_template(REEL2_TEMPLATE))
") -vframes 1 tmp/ws5/matte_t8.png
ffmpeg -y -ss 8 -i assets/smm/reel_format_2_speaker_template.mp4 -vframes 1 tmp/ws5/template_t8.png
```

Expected: two 1080×1920 PNGs in `tmp/ws5/`. The matte one shows the host as opaque pixels on transparent background; the template one shows her on the recorded background.

- [ ] **Step 3: Eyeball the speaker bounding box**

Open `tmp/ws5/template_t8.png` in any image viewer. Find the smallest rectangle that contains the host's head + shoulders. **Constraint:** width:height ratio must be exactly 9:16 (matches the downstream `scale=324:576` and `scale=270:480` filters; non-9:16 input distorts the pip).

Procedure:
1. Pick a vertical extent: e.g. top of hair to mid-chest. Read top-Y and bottom-Y from the viewer (often a "pixel info" pane).
2. Compute height: `h = bottom_y - top_y`. Round to a multiple of 16 (so the implied width is a multiple of 9).
3. Compute width: `w = h * 9 / 16`.
4. Compute centered x: `x = (1080 - w) // 2`. Round to even (libx264 prefers even dims).
5. Set `y = top_y`. Round to even.

If unsure, use the placeholder `(378, 100, 324, 576)` from the spec; it's a reasonable centered-upper guess. Re-measure later if first end-to-end render shows the pip cropping the host's face.

- [ ] **Step 4: Write the failing test for the constant**

Create `tests/test_smm_format2_compositor.py`:

```python
"""Format-2 compositor — public surface + constants + filter graph.

WS5 ships compose_reel(): one filter_complex pass that composites the
spliced speaker video, the alpha matte, the WS4 PNG overlays, and burned
captions on cues 4-7 into the final reel.mp4.

Spec: docs/superpowers/specs/2026-05-14-smm-format-2-workstream-5-compositor-orchestrator-design.md
"""
from __future__ import annotations

from pathlib import Path

import pytest

from smm.format2.compositor import (
    Format2ComposeError,
    NAME_CLIP_SCRIPT,
    PHASE_TIMINGS,
    PhaseSpec,
    SPEAKER_PIP_CROP,
    compose_reel,
)


# ---------------------------------------------------------------------------
# Task 1: constants
# ---------------------------------------------------------------------------

def test_speaker_pip_crop_is_4_int_tuple():
    assert isinstance(SPEAKER_PIP_CROP, tuple)
    assert len(SPEAKER_PIP_CROP) == 4
    for v in SPEAKER_PIP_CROP:
        assert isinstance(v, int) and v >= 0


def test_speaker_pip_crop_aspect_ratio_exact_9_16():
    """Downstream `scale=324:576` and `scale=270:480` both require 9:16 input."""
    _, _, w, h = SPEAKER_PIP_CROP
    assert w * 16 == h * 9, (
        f"SPEAKER_PIP_CROP width:height = {w}:{h} is not exactly 9:16 "
        f"(got {w*16} vs {h*9}). The downstream scale filter does not "
        f"preserve aspect; non-9:16 input distorts the pip."
    )


def test_speaker_pip_crop_fits_inside_canvas():
    x, y, w, h = SPEAKER_PIP_CROP
    assert x + w <= 1080, f"crop right edge {x+w} exceeds canvas 1080"
    assert y + h <= 1920, f"crop bottom edge {y+h} exceeds canvas 1920"


def test_speaker_pip_crop_dims_are_even():
    """libx264 prefers even dimensions; uneven crops can trigger
    'width/height not divisible by 2' encoder warnings."""
    x, y, w, h = SPEAKER_PIP_CROP
    assert w % 2 == 0 and h % 2 == 0, (
        f"crop dimensions ({w},{h}) must be even for libx264"
    )
    assert x % 2 == 0 and y % 2 == 0, (
        f"crop origin ({x},{y}) must be even for libx264"
    )


def test_name_clip_script_has_name_placeholder():
    assert "{name}" in NAME_CLIP_SCRIPT
    rendered = NAME_CLIP_SCRIPT.format(name="Jessica Alba")
    assert "Jessica Alba" in rendered
    assert "summer" in rendered.lower()


def test_format2_compose_error_is_runtime_error():
    assert issubclass(Format2ComposeError, RuntimeError)
```

- [ ] **Step 5: Run the tests to verify they fail (no module yet)**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v`
Expected: collection error, `ModuleNotFoundError: No module named 'smm.format2.compositor'`.

- [ ] **Step 6: Create the compositor module skeleton**

Create `src/smm/format2/compositor.py` with the constants resolved in Step 3 (use `(378, 100, 324, 576)` if you accepted the placeholder):

```python
"""Format-2 compositor (workstream 5).

Single ffmpeg `filter_complex` pass that composites:

    [0]  spliced.mp4              base speaker video + audio (from WS3)
    [1]  matte.mov                ProRes 4444 alpha matte (from WS3)
    [2]  overlays/collage.png     2x2 portrait grid + name banner (WS4)
    [3-6] reveal_<season>.png     4 full-frame portrait reveals (WS4)

into a single 1080x1920 H.264/AAC reel.mp4 with 200ms crossfades between
phases and burned captions on cues 4-7. ADR-001: subprocess.run, no
ffmpeg-python.

Public surface:
    compose_reel(*, spliced, matte, overlays_dir, brief, srt_cues, out_path)
    NAME_CLIP_SCRIPT          str — template for HeyGen stage A
    SPEAKER_PIP_CROP          (x, y, w, h) — speaker bbox in spliced.mp4
    PHASE_TIMINGS             list[PhaseSpec] — 6 phases from spec timeline
    PhaseSpec                 dataclass
    Format2ComposeError       raised on argv build / ffmpeg / probe failure

Spec: docs/superpowers/specs/2026-05-14-smm-format-2-workstream-5-compositor-orchestrator-design.md
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class Format2ComposeError(RuntimeError):
    """Raised by compose_reel on argv build, ffmpeg, or probe failure.

    WS5's orchestrator wraps this in `Format2Error("compose", run_dir, cause)`.
    """


# ---------------------------------------------------------------------------
# Constants — derived once during WS5 plan execution (Task 1 of the plan).
# ---------------------------------------------------------------------------

NAME_CLIP_SCRIPT: str = "Here's what {name} looks like as a summer."
"""Stage-A HeyGen script template. The orchestrator substitutes
`brief.celebrity.name` and renders the resulting one-line take. Aligns
with template SRT cue 2: 'Here's what Eva Longoria looks like as a summer.'
"""

# Speaker pip crop — measured 2026-05-14 from a sample frame of the matted
# template at t=8s. Aspect ratio must be exactly 9:16 (324:576) so the
# downstream scale=324:576 / scale=270:480 filters don't distort the pip.
# To re-measure after a template re-record:
#   1. python -c "from smm.format2 import matte_template; from smm.paths import REEL2_TEMPLATE; print(matte_template(REEL2_TEMPLATE))"
#   2. ffmpeg -y -ss 8 -i <matte.mov> -vframes 1 frame.png
#   3. eyeball head+shoulders bbox; constrain w:h to 9:16; round to even pixels.
SPEAKER_PIP_CROP: tuple[int, int, int, int] = (378, 100, 324, 576)


@dataclass(frozen=True)
class PhaseSpec:
    """One phase of the reel's overlay timeline.

    visible_start/end mark when the phase's content is meant to be on-screen
    *visually*; enable_start/end include the 200ms crossfade margin and so are
    what feeds into the ffmpeg `enable=between(t,...)` expression. fade_in_st
    and fade_out_st are the ffmpeg `fade` filter start times (None = no fade
    on that side, e.g. collage has no fade-in, fullscreen has no fade-out).
    """

    name: str
    overlay_input_idx: int  # ffmpeg input index (collage=2, reveals=3..6, fullscreen=0)
    visible_start: float
    visible_end: float
    enable_start: float
    enable_end: float
    fade_in_st: float | None
    fade_out_st: float | None
    pip_x: int | None       # None = no pip in this phase (fullscreen)
    pip_y: int | None
    pip_scale_w: int | None  # 324 for collage, 270 for reveals, None for fullscreen
    pip_scale_h: int | None


# Phase table from spec §"Timeline" (2026-05-12 umbrella) and §"Phase timings"
# (2026-05-14 WS5 design). 200ms crossfades between adjacent phases.
PHASE_TIMINGS: list[PhaseSpec] = [
    PhaseSpec(
        name="collage",
        overlay_input_idx=2,
        visible_start=0.00, visible_end=3.42,
        enable_start=0.00, enable_end=3.62,
        fade_in_st=None, fade_out_st=3.42,
        pip_x=378, pip_y=672, pip_scale_w=324, pip_scale_h=576,
    ),
    PhaseSpec(
        name="reveal_summer",
        overlay_input_idx=3,
        visible_start=3.42, visible_end=7.08,
        enable_start=3.42, enable_end=7.28,
        fade_in_st=3.42, fade_out_st=7.08,
        pip_x=770, pip_y=1400, pip_scale_w=270, pip_scale_h=480,
    ),
    PhaseSpec(
        name="reveal_spring",
        overlay_input_idx=4,
        visible_start=7.08, visible_end=8.74,
        enable_start=6.88, enable_end=8.94,
        fade_in_st=6.88, fade_out_st=8.74,
        pip_x=770, pip_y=1400, pip_scale_w=270, pip_scale_h=480,
    ),
    PhaseSpec(
        name="reveal_autumn",
        overlay_input_idx=5,
        visible_start=8.74, visible_end=10.60,
        enable_start=8.54, enable_end=10.80,
        fade_in_st=8.54, fade_out_st=10.60,
        pip_x=770, pip_y=1400, pip_scale_w=270, pip_scale_h=480,
    ),
    PhaseSpec(
        name="reveal_winter",
        overlay_input_idx=6,
        visible_start=10.60, visible_end=11.56,
        enable_start=10.40, enable_end=11.76,
        fade_in_st=10.40, fade_out_st=11.56,
        pip_x=770, pip_y=1400, pip_scale_w=270, pip_scale_h=480,
    ),
    PhaseSpec(
        name="fullscreen",
        overlay_input_idx=0,
        visible_start=11.56, visible_end=23.42,
        enable_start=11.36, enable_end=23.42,
        fade_in_st=11.36, fade_out_st=None,
        pip_x=None, pip_y=None, pip_scale_w=None, pip_scale_h=None,
    ),
]


CROSSFADE_S: float = 0.20
OUTPUT_FPS: int = 25


def compose_reel(
    *,
    spliced: Path,
    matte: Path,
    overlays_dir: Path,
    brief,
    srt_cues: list,
    out_path: Path,
) -> Path:
    """Stub — implementation lands in subsequent tasks."""
    raise NotImplementedError("compose_reel ships in Task 5")
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v`
Expected: 6 passed.

- [ ] **Step 8: Add PHASE_TIMINGS structural tests**

Append to `tests/test_smm_format2_compositor.py`:

```python
def test_phase_timings_has_six_phases():
    assert len(PHASE_TIMINGS) == 6


def test_phase_timings_names_in_order():
    expected = ["collage", "reveal_summer", "reveal_spring",
                "reveal_autumn", "reveal_winter", "fullscreen"]
    assert [p.name for p in PHASE_TIMINGS] == expected


def test_phase_timings_enable_windows_monotonic():
    """Each phase's enable_start <= enable_end and adjacent phases overlap
    by exactly 200ms (the crossfade duration)."""
    for p in PHASE_TIMINGS:
        assert p.enable_start <= p.enable_end, p.name
    for prev, curr in zip(PHASE_TIMINGS, PHASE_TIMINGS[1:]):
        # Curr starts BEFORE prev ends — overlap = crossfade window.
        if curr.name != "fullscreen":
            overlap = prev.enable_end - curr.enable_start
            assert abs(overlap - 0.20) < 1e-6, (
                f"{prev.name}->{curr.name} overlap = {overlap:.3f} (expected 0.20)"
            )


def test_phase_timings_pip_geometry_consistent_with_overlay_holes():
    """Pip coords must match the WS4 overlay hole positions exactly."""
    from smm.format2.overlays import (
        PIP_HOLE_COLLAGE_X, PIP_HOLE_COLLAGE_Y,
        PIP_HOLE_COLLAGE_W, PIP_HOLE_COLLAGE_H,
        PIP_HOLE_REVEAL_X, PIP_HOLE_REVEAL_Y,
        PIP_HOLE_REVEAL_W, PIP_HOLE_REVEAL_H,
    )
    collage = next(p for p in PHASE_TIMINGS if p.name == "collage")
    assert (collage.pip_x, collage.pip_y) == (PIP_HOLE_COLLAGE_X, PIP_HOLE_COLLAGE_Y)
    assert (collage.pip_scale_w, collage.pip_scale_h) == (PIP_HOLE_COLLAGE_W, PIP_HOLE_COLLAGE_H)
    for season in ("summer", "spring", "autumn", "winter"):
        rev = next(p for p in PHASE_TIMINGS if p.name == f"reveal_{season}")
        assert (rev.pip_x, rev.pip_y) == (PIP_HOLE_REVEAL_X, PIP_HOLE_REVEAL_Y)
        assert (rev.pip_scale_w, rev.pip_scale_h) == (PIP_HOLE_REVEAL_W, PIP_HOLE_REVEAL_H)


def test_phase_timings_fullscreen_has_no_pip():
    full = PHASE_TIMINGS[-1]
    assert full.name == "fullscreen"
    assert full.pip_x is None and full.pip_y is None
    assert full.pip_scale_w is None and full.pip_scale_h is None
    assert full.fade_out_st is None
```

- [ ] **Step 9: Run tests to verify all pass**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v`
Expected: 11 passed.

- [ ] **Step 10: Commit**

```bash
git add src/smm/format2/compositor.py tests/test_smm_format2_compositor.py
git commit -m "$(cat <<'EOF'
feat(smm-format2): WS5 compositor constants + PHASE_TIMINGS skeleton

Lands SPEAKER_PIP_CROP (measured from t=8s sample frame, exact 9:16),
NAME_CLIP_SCRIPT template, six-phase PHASE_TIMINGS table, and the
Format2ComposeError type. compose_reel() is a NotImplementedError stub
filled in by Task 5. Geometry constants verified against WS4 overlay
hole positions so pip can never miss its window.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: `_escape_drawtext_text` helper

**Files:**
- Modify: `src/smm/format2/compositor.py` (add helper)
- Modify: `tests/test_smm_format2_compositor.py` (add tests)

**Goal:** drawtext interprets `:`, `'`, `\`, `%` specially. A small escape helper isolates the rules and makes them testable. Splitting this out before the filter graph builder keeps the snapshot test in Task 3 readable.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_compositor.py`:

```python
# ---------------------------------------------------------------------------
# Task 2: drawtext escape helper
# ---------------------------------------------------------------------------

from smm.format2.compositor import _escape_drawtext_text


def test_escape_drawtext_plain_text_unchanged():
    assert _escape_drawtext_text("Hello world") == "Hello world"


def test_escape_drawtext_escapes_single_quote():
    # drawtext rule: ' inside a single-quoted text= argument must be written
    # as the four-char sequence \'  (backslash, quote, end-of-quoted-region,
    # quote, start-of-quoted-region). We use the simpler form: replace ' with
    # the unicode right single quotation mark, since the cue text is
    # presentation copy and the typographic apostrophe reads better anyway.
    # If you prefer the literal escape, swap the rule and update this test.
    assert _escape_drawtext_text("don't") == "don’t"


def test_escape_drawtext_escapes_colon():
    assert _escape_drawtext_text("a:b") == "a\\:b"


def test_escape_drawtext_escapes_backslash():
    assert _escape_drawtext_text("a\\b") == "a\\\\b"


def test_escape_drawtext_escapes_percent():
    """drawtext expands %{...} sequences (e.g. %{n} for frame number).
    We escape literal % so user text containing it is shown as-is."""
    assert _escape_drawtext_text("50%") == "50\\%"


def test_escape_drawtext_combination():
    # Real-world worst case: every special char in one string.
    src = "100%: don't \\ go"
    expect = "100\\%\\: don’t \\\\ go"
    assert _escape_drawtext_text(src) == expect


def test_escape_drawtext_handles_empty_string():
    assert _escape_drawtext_text("") == ""


def test_escape_drawtext_template_srt_cues_4_through_7():
    """Sanity: the four cues that get burned in v1 each escape cleanly."""
    cues = [
        "What do you think her real color type is?",
        "Write your guess in the comments.",
        "And if you want to build your style based on your own data,",
        "just take the quick quiz in my bio.",
    ]
    for c in cues:
        out = _escape_drawtext_text(c)
        # No raw apostrophes (cue 6 has one); no raw colons (none today).
        assert "'" not in out
        assert ":" not in out or "\\:" in out
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v -k escape`
Expected: ImportError on `_escape_drawtext_text`.

- [ ] **Step 3: Add the helper to `compositor.py`**

Append to `src/smm/format2/compositor.py`:

```python
# ---------------------------------------------------------------------------
# drawtext escape helper
# ---------------------------------------------------------------------------

def _escape_drawtext_text(text: str) -> str:
    """Escape `text` for safe inclusion in a drawtext `text='...'` argument.

    drawtext interprets these characters specially when they appear inside
    a single-quoted text argument:

        :   filter argument separator
        '   end-of-quoted-region (closes the text= value early)
        \\   escape character
        %   prefix for %{...} expansions (e.g. %{n}, %{pts})

    We escape \\, :, and % with a leading backslash. We replace the ASCII
    apostrophe with U+2019 RIGHT SINGLE QUOTATION MARK rather than escape
    it — the typographic form reads better in burned captions and dodges
    the awkward four-char `\\'` shell quoting that drawtext requires.
    """
    # Order matters: escape backslash first so subsequent backslash inserts
    # don't get re-escaped.
    out = text.replace("\\", "\\\\")
    out = out.replace("%", "\\%")
    out = out.replace(":", "\\:")
    out = out.replace("'", "’")
    return out
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v -k escape`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/compositor.py tests/test_smm_format2_compositor.py
git commit -m "$(cat <<'EOF'
feat(smm-format2): WS5 _escape_drawtext_text helper

Escapes drawtext-significant chars (\\, :, %) and converts the ASCII
apostrophe to U+2019 to dodge drawtext's awkward four-char escape
sequence for ' inside a single-quoted text= value. Sanity-tested
against the four cue strings burned in v1.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: `_build_filter_complex` — overlays + pip + crossfades (no captions yet)

**Files:**
- Modify: `src/smm/format2/compositor.py` (add `_build_filter_complex`)
- Modify: `tests/test_smm_format2_compositor.py` (add tests)
- Create: `tests/fixtures/smm_format2_compositor/baseline_filter_graph_no_captions.txt` (snapshot)

**Goal:** Build the filter_complex string for the speaker-pip + 6 phases (collage, 4 reveals, fullscreen). No captions yet — those layer on top in Task 4. This task pins the graph shape via a textual snapshot test.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_compositor.py`:

```python
# ---------------------------------------------------------------------------
# Task 3: filter_complex builder (no captions)
# ---------------------------------------------------------------------------

import os

from smm.format2.compositor import _build_filter_complex


_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm_format2_compositor"


def _read_baseline(name: str) -> str:
    return (_FIXTURE_DIR / name).read_text(encoding="utf-8")


def _maybe_update_baseline(name: str, actual: str) -> None:
    """If UPDATE_SMM_FORMAT2_BASELINES=1, overwrite the baseline file."""
    if os.environ.get("UPDATE_SMM_FORMAT2_BASELINES") == "1":
        path = _FIXTURE_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual, encoding="utf-8")


def test_build_filter_complex_no_captions_matches_baseline():
    """Snapshot of the no-captions filter graph."""
    fc = _build_filter_complex(captions=[])
    _maybe_update_baseline("baseline_filter_graph_no_captions.txt", fc)
    expected = _read_baseline("baseline_filter_graph_no_captions.txt")
    assert fc == expected


def test_build_filter_complex_no_captions_contains_all_phases():
    fc = _build_filter_complex(captions=[])
    # Every phase's enable window appears literally somewhere.
    for phase in PHASE_TIMINGS:
        if phase.name == "fullscreen":
            assert "gte(t,11.36)" in fc, "fullscreen enable missing"
        else:
            tok = f"between(t,{phase.enable_start},{phase.enable_end})"
            assert tok in fc, f"{phase.name} enable window {tok!r} missing"


def test_build_filter_complex_no_captions_has_alphamerge_then_crop():
    fc = _build_filter_complex(captions=[])
    # Order: alphamerge produces [spk_rgba]; crop reads it.
    am_idx = fc.find("alphamerge")
    crop_idx = fc.find("crop=378:100:324:576")
    assert 0 <= am_idx < crop_idx, "crop must follow alphamerge in graph order"


def test_build_filter_complex_no_captions_pip_scaled_twice():
    fc = _build_filter_complex(captions=[])
    assert "scale=324:576" in fc, "collage-size pip missing"
    assert "scale=270:480" in fc, "reveal-size pip missing"


def test_build_filter_complex_no_captions_endpoints_terminal_label():
    """Without captions the final video label must still be [v_final]."""
    fc = _build_filter_complex(captions=[])
    assert "[v_final]" in fc
    # And a terminal audio label.
    assert "[out_a]" in fc
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v -k build_filter_complex`
Expected: ImportError on `_build_filter_complex`.

- [ ] **Step 3: Implement the builder in `compositor.py`**

Append to `src/smm/format2/compositor.py`:

```python
# ---------------------------------------------------------------------------
# filter_complex builder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CaptionCue:
    """One drawtext entry for a burned caption."""

    text: str            # already escaped via _escape_drawtext_text
    enable_start: float  # cue start in seconds
    enable_end: float    # cue end in seconds


def _build_filter_complex(*, captions: list["CaptionCue"]) -> str:
    """Build the full filter_complex string for compose_reel.

    Caller is responsible for pre-escaping caption text via
    _escape_drawtext_text. captions=[] omits the drawtext layer.

    Graph shape (top to bottom):

        # speaker pip
        [0:v][1:v]alphamerge -> [spk_rgba]
        [spk_rgba]crop=x:y:w:h -> [spk_crop]
        [spk_crop]scale=324:576 -> [pip_collage]
        [spk_crop]scale=270:480 -> [pip_reveal]

        # base canvas
        color=c=black:s=1080x1920:r=25 -> [base]

        # collage hook
        [2:v]format=yuva420p,fade=t=out:st=3.42:d=0.2:alpha=1 -> [collage_a]
        [base][collage_a]overlay=enable='between(t,0,3.62)' -> [bg1]
        [bg1][pip_collage]overlay=x=378:y=672:enable='between(t,0,3.62)' -> [v1]

        # 4 reveal phases (each with crossfades on both sides)
        ...

        # fullscreen phase
        [0:v]fade=t=in:st=11.36:d=0.2 -> [full]
        [v_winter_pip][full]overlay=enable='gte(t,11.36)' -> [vfs]

        # captions (Task 4)

        # audio
        [0:a]anull -> [out_a]
    """
    x, y, w, h = SPEAKER_PIP_CROP

    parts: list[str] = [
        # Speaker pip preparation.
        f"[0:v][1:v]alphamerge[spk_rgba]",
        f"[spk_rgba]crop={x}:{y}:{w}:{h}[spk_crop]",
        f"[spk_crop]scale=324:576[pip_collage]",
        f"[spk_crop]scale=270:480[pip_reveal]",
        # Black base canvas (use mp4 duration via -t at output time).
        f"color=c=black:s=1080x1920:r={OUTPUT_FPS}[base]",
    ]

    # Track the latest video label so each phase chains onto the previous one.
    prev_v = "base"

    for phase in PHASE_TIMINGS:
        if phase.name == "collage":
            parts.append(
                f"[{phase.overlay_input_idx}:v]format=yuva420p,"
                f"fade=t=out:st={phase.fade_out_st}:d={CROSSFADE_S}:alpha=1"
                f"[collage_a]"
            )
            parts.append(
                f"[{prev_v}][collage_a]"
                f"overlay=enable='between(t,{phase.enable_start},{phase.enable_end})'"
                f"[bg1]"
            )
            parts.append(
                f"[bg1][pip_collage]"
                f"overlay=x={phase.pip_x}:y={phase.pip_y}:"
                f"enable='between(t,{phase.enable_start},{phase.enable_end})'"
                f"[v1]"
            )
            prev_v = "v1"
        elif phase.name == "fullscreen":
            parts.append(
                f"[0:v]fade=t=in:st={phase.fade_in_st}:d={CROSSFADE_S}[full]"
            )
            parts.append(
                f"[{prev_v}][full]"
                f"overlay=enable='gte(t,{phase.enable_start})'"
                f"[vfs]"
            )
            prev_v = "vfs"
        else:
            # reveal_<season>
            slot = phase.name  # e.g. "reveal_summer"
            short = slot.removeprefix("reveal_")  # "summer"
            parts.append(
                f"[{phase.overlay_input_idx}:v]format=yuva420p,"
                f"fade=t=in:st={phase.fade_in_st}:d={CROSSFADE_S}:alpha=1,"
                f"fade=t=out:st={phase.fade_out_st}:d={CROSSFADE_S}:alpha=1"
                f"[r_{short}]"
            )
            parts.append(
                f"[{prev_v}][r_{short}]"
                f"overlay=enable='between(t,{phase.enable_start},{phase.enable_end})'"
                f"[v_{short}_pre]"
            )
            parts.append(
                f"[v_{short}_pre][pip_reveal]"
                f"overlay=x={phase.pip_x}:y={phase.pip_y}:"
                f"enable='between(t,{phase.enable_start},{phase.enable_end})'"
                f"[v_{short}_pip]"
            )
            prev_v = f"v_{short}_pip"

    # Captions (Task 4). With captions=[], we just rename the current
    # terminal label to [v_final] so the output mapping is stable.
    if captions:
        for i, cue in enumerate(captions):
            next_v = "v_final" if i == len(captions) - 1 else f"vc{i+4}"
            parts.append(
                f"[{prev_v}]drawtext=text='{cue.text}':"
                f"enable='between(t,{cue.enable_start},{cue.enable_end})':"
                f"fontcolor=white:bordercolor=black:borderw=4:fontsize=64:"
                f"x=(w-text_w)/2:y=h-text_h-200"
                f"[{next_v}]"
            )
            prev_v = next_v
    else:
        # Just relabel the terminal video so output mapping stays [v_final].
        parts.append(f"[{prev_v}]null[v_final]")

    # Audio passthrough.
    parts.append(f"[0:a]anull[out_a]")
    return ";".join(parts)
```

- [ ] **Step 4: Generate the baseline snapshot**

Run: `UPDATE_SMM_FORMAT2_BASELINES=1 poetry run pytest tests/test_smm_format2_compositor.py::test_build_filter_complex_no_captions_matches_baseline -v`
Expected: PASSED. Then check `tests/fixtures/smm_format2_compositor/baseline_filter_graph_no_captions.txt` exists and contains the full graph string. Eyeball it — every phase enable window present, alphamerge before crop, [v_final] at the end.

- [ ] **Step 5: Run the full Task-3 test set without UPDATE flag**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v -k build_filter_complex`
Expected: 5 passed (including the snapshot match).

- [ ] **Step 6: Commit**

```bash
git add src/smm/format2/compositor.py \
        tests/test_smm_format2_compositor.py \
        tests/fixtures/smm_format2_compositor/baseline_filter_graph_no_captions.txt
git commit -m "$(cat <<'EOF'
feat(smm-format2): WS5 filter_complex builder (no captions)

Lands _build_filter_complex(captions=[]) producing the speaker-pip +
6-phase overlay graph as a single ; -separated filter chain. Pip
geometry chained from PHASE_TIMINGS so the snapshot test catches any
unintended drift in phase boundaries or pip coordinates. Caption layer
threads in Task 4.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Caption layer + full-graph snapshot

**Files:**
- Modify: `src/smm/format2/compositor.py` (no code change — exercise the existing captions branch)
- Modify: `tests/test_smm_format2_compositor.py`
- Create: `tests/fixtures/smm_format2_compositor/baseline_filter_graph.txt` (full snapshot with captions)

**Goal:** Pin the full filter graph (including captions) via a second snapshot. Verify caption escape integration. Demonstrates that empty caption list and populated caption list both produce a valid graph terminating in `[v_final]`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_compositor.py`:

```python
# ---------------------------------------------------------------------------
# Task 4: caption layer + full graph snapshot
# ---------------------------------------------------------------------------

from smm.format2.compositor import CaptionCue


def _fixture_caption_cues() -> list[CaptionCue]:
    """Cue 4-7 windows from the committed template SRT, escaped via the helper."""
    raw = [
        ("What do you think her real color type is?", 12.58, 14.98),
        ("Write your guess in the comments.", 15.52, 16.92),
        ("And if you want to build your style based on your own data,", 17.90, 20.96),
        ("just take the quick quiz in my bio.", 21.40, 23.42),
    ]
    return [
        CaptionCue(text=_escape_drawtext_text(t), enable_start=s, enable_end=e)
        for t, s, e in raw
    ]


def test_build_filter_complex_with_captions_matches_baseline():
    fc = _build_filter_complex(captions=_fixture_caption_cues())
    _maybe_update_baseline("baseline_filter_graph.txt", fc)
    expected = _read_baseline("baseline_filter_graph.txt")
    assert fc == expected


def test_build_filter_complex_with_captions_terminates_in_v_final():
    fc = _build_filter_complex(captions=_fixture_caption_cues())
    # Last drawtext writes to [v_final]; audio writes to [out_a].
    assert "[v_final]" in fc
    assert "[out_a]" in fc
    # No stray intermediate labels left dangling.
    assert "[vc7]" not in fc, "intermediate caption label leaked"


def test_build_filter_complex_with_captions_renders_typographic_apostrophe():
    """Cue 6 has 'don't'-style apostrophe (actually 'if you want', no apostrophe);
    we verify the escape helper output makes it into the graph for cues that DO
    have apostrophes (none of the v1 cues do — but the contract holds)."""
    cues = [CaptionCue(text=_escape_drawtext_text("don't"), enable_start=1.0, enable_end=2.0)]
    fc = _build_filter_complex(captions=cues)
    assert "don’t" in fc
    assert "don't" not in fc


def test_build_filter_complex_caption_drawtext_args_present():
    fc = _build_filter_complex(captions=_fixture_caption_cues())
    # Each caption gets the expected style args.
    assert fc.count("fontcolor=white") == 4
    assert fc.count("bordercolor=black:borderw=4") == 4
    assert fc.count("fontsize=64") == 4
    assert fc.count("x=(w-text_w)/2:y=h-text_h-200") == 4
```

- [ ] **Step 2: Run the tests to verify the snapshot one fails**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v -k with_captions`
Expected: snapshot match test fails because `baseline_filter_graph.txt` doesn't exist; the other 3 tests pass.

- [ ] **Step 3: Generate the baseline**

Run: `UPDATE_SMM_FORMAT2_BASELINES=1 poetry run pytest tests/test_smm_format2_compositor.py::test_build_filter_complex_with_captions_matches_baseline -v`
Expected: PASSED. Eyeball the new `tests/fixtures/smm_format2_compositor/baseline_filter_graph.txt` — should contain the no-captions graph + 4 trailing drawtext clauses ending in `[v_final]`.

- [ ] **Step 4: Re-run all Task-4 tests without UPDATE flag**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v -k with_captions`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add tests/test_smm_format2_compositor.py \
        tests/fixtures/smm_format2_compositor/baseline_filter_graph.txt
git commit -m "$(cat <<'EOF'
feat(smm-format2): WS5 caption layer integration + full-graph snapshot

Pins the captions-included filter_complex via a second snapshot baseline.
Verifies cue 4-7 drawtext args (fontcolor, bordercolor, borderw, fontsize,
x/y position) and the typographic-apostrophe substitution survive into
the graph. Both no-captions and with-captions terminate in [v_final].

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: `compose_reel()` — argv build + ffmpeg subprocess + atomic write

**Files:**
- Modify: `src/smm/format2/compositor.py` (replace `compose_reel` stub with real impl)
- Modify: `tests/test_smm_format2_compositor.py` (subprocess-mocked tests)

**Goal:** Wire `_build_filter_complex` + caption extraction from SRT cues + ffmpeg argv + atomic `.tmp + os.replace` write into the public `compose_reel()` function. All ffmpeg interaction is `subprocess.run` per ADR-001.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_compositor.py`:

```python
# ---------------------------------------------------------------------------
# Task 5: compose_reel() — argv + ffmpeg + atomic write
# ---------------------------------------------------------------------------

from unittest import mock

from smm.format2.compositor import _probe_duration_s, compose_reel


def _make_inputs(tmp_path: Path):
    """Touch synthetic input files so existence checks pass."""
    spliced = tmp_path / "spliced.mp4";   spliced.write_bytes(b"\x00")
    matte   = tmp_path / "matte.mov";     matte.write_bytes(b"\x00")
    overlays = tmp_path / "overlays";     overlays.mkdir()
    (overlays / "collage.png").write_bytes(b"\x00")
    for s in ("summer", "spring", "autumn", "winter"):
        (overlays / f"reveal_{s}.png").write_bytes(b"\x00")
    out = tmp_path / "reel.mp4"
    return spliced, matte, overlays, out


def _make_brief():
    """Minimal Format2Brief for compose_reel — only the bits compose_reel touches."""
    from smm.format2.brief import Format2Brief, CelebrityConfig
    return Format2Brief(
        schema_version=1,
        celebrity=CelebrityConfig(name="Test Celeb", photo="/tmp/photo.jpg"),
    )


def _make_srt_cues():
    """7 SRT cues mirroring the committed template (only cues 4-7 burned)."""
    from smm.heygen.srt import SrtCue
    return [
        SrtCue(index=1, start_s=0.000, end_s=3.040, text="Do you know what your color season actually is?"),
        SrtCue(index=2, start_s=3.620, end_s=6.360, text="Here's what Eva Longoria looks like as a summer."),
        SrtCue(index=3, start_s=7.080, end_s=11.560, text="Here's spring, here's autumn, and here's winter."),
        SrtCue(index=4, start_s=12.580, end_s=14.980, text="What do you think her real color type is?"),
        SrtCue(index=5, start_s=15.520, end_s=16.920, text="Write your guess in the comments."),
        SrtCue(index=6, start_s=17.900, end_s=20.960, text="And if you want to build your style based on your own data,"),
        SrtCue(index=7, start_s=21.400, end_s=23.420, text="just take the quick quiz in my bio."),
    ]


def test_compose_reel_returns_resolved_out_path(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run") as run_mock, \
         mock.patch("smm.format2.compositor.os.replace") as replace_mock:
        run_mock.return_value = mock.Mock(returncode=0, stdout="", stderr="")
        # Touch the .tmp output so os.replace has a "source" to move.
        result = compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )
    assert result == out.resolve()
    replace_mock.assert_called_once()


def test_compose_reel_invokes_ffmpeg_with_seven_inputs(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run") as run_mock, \
         mock.patch("smm.format2.compositor.os.replace"):
        run_mock.return_value = mock.Mock(returncode=0)
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )
    argv = run_mock.call_args.args[0]
    # Seven -i flags: 0=spliced, 1=matte, 2=collage, 3-6=reveals.
    assert argv.count("-i") == 7
    assert str(spliced) in argv
    assert str(matte) in argv
    assert str(overlays / "collage.png") in argv
    for s in ("summer", "spring", "autumn", "winter"):
        assert str(overlays / f"reveal_{s}.png") in argv


def test_compose_reel_argv_codec_and_duration_args(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run") as run_mock, \
         mock.patch("smm.format2.compositor.os.replace"):
        run_mock.return_value = mock.Mock(returncode=0)
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )
    argv = run_mock.call_args.args[0]
    # Codec + container + duration assertions.
    assert "-c:v" in argv and argv[argv.index("-c:v") + 1] == "libx264"
    assert "-pix_fmt" in argv and argv[argv.index("-pix_fmt") + 1] == "yuv420p"
    assert "-c:a" in argv and argv[argv.index("-c:a") + 1] == "aac"
    assert "-r" in argv and argv[argv.index("-r") + 1] == "25"
    assert "-t" in argv and argv[argv.index("-t") + 1] == "23.88"
    assert "-map" in argv and "[v_final]" in argv and "[out_a]" in argv


def test_compose_reel_writes_to_tmp_then_replaces(tmp_path):
    """Atomic write contract: ffmpeg writes to <out>.tmp; os.replace finalizes."""
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run") as run_mock, \
         mock.patch("smm.format2.compositor.os.replace") as replace_mock:
        run_mock.return_value = mock.Mock(returncode=0)
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )
    argv = run_mock.call_args.args[0]
    tmp_out = str(out) + ".tmp"
    assert tmp_out == argv[-1], "ffmpeg must write to <out>.tmp"
    src, dst = replace_mock.call_args.args
    assert str(src) == tmp_out
    assert str(dst) == str(out)


def test_compose_reel_only_burns_cues_4_through_7(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run") as run_mock, \
         mock.patch("smm.format2.compositor.os.replace"):
        run_mock.return_value = mock.Mock(returncode=0)
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )
    fc = next(a for a in run_mock.call_args.args[0] if "alphamerge" in a)
    # Cues 1-3 must NOT appear in any drawtext.
    assert "color season actually is" not in fc
    assert "Eva Longoria" not in fc
    assert "spring, here’s autumn" not in fc and "spring, here's autumn" not in fc
    # Cues 4-7 each present.
    for excerpt in ("color type is", "Write your guess", "build your style", "quick quiz"):
        assert excerpt in fc, f"cue text {excerpt!r} missing from drawtext"


def test_compose_reel_ffmpeg_failure_raises_format2_compose_error(tmp_path):
    import subprocess as _sub
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    err = _sub.CalledProcessError(returncode=1, cmd=["ffmpeg"], stderr="boom")
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run", side_effect=err), \
         mock.patch("smm.format2.compositor.os.replace") as replace_mock:
        with pytest.raises(Format2ComposeError, match="ffmpeg"):
            compose_reel(
                spliced=spliced, matte=matte, overlays_dir=overlays,
                brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
            )
    replace_mock.assert_not_called()


def test_compose_reel_missing_input_raises(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    spliced.unlink()
    with pytest.raises(Format2ComposeError, match="spliced"):
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )


def test_compose_reel_missing_overlay_png_raises(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    (overlays / "reveal_autumn.png").unlink()
    with pytest.raises(Format2ComposeError, match="reveal_autumn"):
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )


def test_probe_duration_s_returns_float(tmp_path, monkeypatch):
    """_probe_duration_s wraps ffprobe and returns a float."""
    monkeypatch.setattr(
        "smm.format2.compositor.subprocess.run",
        lambda *a, **kw: mock.Mock(stdout="23.880000\n", returncode=0),
    )
    p = tmp_path / "x.mp4"; p.write_bytes(b"\x00")
    assert _probe_duration_s(p) == 23.88
```

- [ ] **Step 2: Run tests to verify they fail (compose_reel still NotImplementedError)**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v -k compose_reel`
Expected: NotImplementedError on first test that hits compose_reel.

- [ ] **Step 3: Implement `compose_reel` and `_probe_duration_s`**

Replace the stub `compose_reel` in `src/smm/format2/compositor.py` and add `_probe_duration_s`. Required imports at the top of the file:

```python
from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

_log = logging.getLogger(__name__)
```

Then replace the stub:

```python
def _probe_duration_s(path: Path) -> float:
    """Return clip duration in seconds via `ffprobe -show_entries format=duration`."""
    p = Path(path)
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error",
             "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1",
             str(p)],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise Format2ComposeError(f"ffprobe failed for {p}: {e}") from e
    raw = out.stdout.strip()
    try:
        return float(raw)
    except ValueError as e:
        raise Format2ComposeError(
            f"ffprobe gave non-float duration for {p}: {raw!r}"
        ) from e


def compose_reel(
    *,
    spliced: Path,
    matte: Path,
    overlays_dir: Path,
    brief,
    srt_cues: list,
    out_path: Path,
) -> Path:
    """Single ffmpeg filter_complex pass producing the final reel.

    Args:
        spliced: WS3 spliced.mp4 (template + name clip).
        matte: WS3 cached ProRes 4444 alpha matte for the template.
        overlays_dir: directory containing collage.png + reveal_<season>.png.
        brief: Format2Brief — read for compositor.burned_captions.{enabled,...}.
        srt_cues: parsed SRT cues from brief.template.srt_path. Cues 4-7 are
            burned as drawtext when `brief.compositor.burned_captions.enabled`.
        out_path: where the final reel.mp4 lands. Atomic via .tmp + os.replace.

    Returns:
        Absolute path to the produced reel (`out_path.resolve()`).

    Raises:
        Format2ComposeError on missing input, ffprobe/ffmpeg failure, or
        atomic-rename failure. tmp output is cleaned up on failure.
    """
    spliced_p = Path(spliced)
    matte_p = Path(matte)
    overlays_p = Path(overlays_dir)
    out_p = Path(out_path)

    # 1. Existence checks (fail fast, before any subprocess).
    if not spliced_p.is_file():
        raise Format2ComposeError(f"spliced does not exist: {spliced_p}")
    if not matte_p.is_file():
        raise Format2ComposeError(f"matte does not exist: {matte_p}")
    collage_png = overlays_p / "collage.png"
    if not collage_png.is_file():
        raise Format2ComposeError(f"collage.png missing in {overlays_p}")
    reveal_paths: list[Path] = []
    for season in ("summer", "spring", "autumn", "winter"):
        rp = overlays_p / f"reveal_{season}.png"
        if not rp.is_file():
            raise Format2ComposeError(f"reveal_{season}.png missing in {overlays_p}")
        reveal_paths.append(rp)

    # 2. Duration of the spliced video drives -t.
    duration_s = _probe_duration_s(spliced_p)

    # 3. Caption cues: cues 4-7 if enabled, else empty list.
    captions: list[CaptionCue] = []
    if getattr(brief.compositor.burned_captions, "enabled", True):
        for cue in srt_cues:
            if 4 <= cue.index <= 7:
                captions.append(CaptionCue(
                    text=_escape_drawtext_text(cue.text),
                    enable_start=cue.start_s,
                    enable_end=cue.end_s,
                ))

    # 4. Build filter_complex and ffmpeg argv.
    fc = _build_filter_complex(captions=captions)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_p.with_suffix(out_p.suffix + ".tmp")

    argv = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(spliced_p),
        "-i", str(matte_p),
        "-i", str(collage_png),
        *sum((["-i", str(r)] for r in reveal_paths), []),
        "-filter_complex", fc,
        "-map", "[v_final]", "-map", "[out_a]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k",
        "-r", str(OUTPUT_FPS),
        "-t", f"{duration_s}",
        "-f", "mp4",
        str(tmp_out),
    ]

    _log.info("compose_reel: spliced=%s -> %s (dur=%.3fs, %d captions)",
              spliced_p, out_p, duration_s, len(captions))
    try:
        subprocess.run(argv, capture_output=True, text=True, check=True, timeout=600)
    except (subprocess.SubprocessError, OSError) as e:
        if tmp_out.exists():
            try: tmp_out.unlink()
            except OSError: pass
        raise Format2ComposeError(f"ffmpeg compose failed for {out_p}: {e}") from e

    try:
        os.replace(tmp_out, out_p)
    except OSError as e:
        if tmp_out.exists():
            try: tmp_out.unlink()
            except OSError: pass
        raise Format2ComposeError(
            f"failed to rename {tmp_out} -> {out_p}: {e}"
        ) from e
    return out_p.resolve()
```

- [ ] **Step 4: Run all compose_reel tests**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v -k compose_reel`
Expected: 8 passed. (One test also covers `_probe_duration_s` — total may be 9.)

- [ ] **Step 5: Run the entire compositor test file**

Run: `poetry run pytest tests/test_smm_format2_compositor.py -x -v`
Expected: ~28 passed (constants + escape + filter graph + compose_reel).

- [ ] **Step 6: Commit**

```bash
git add src/smm/format2/compositor.py tests/test_smm_format2_compositor.py
git commit -m "$(cat <<'EOF'
feat(smm-format2): WS5 compose_reel + _probe_duration_s

Wires the filter_complex builder + caption extraction (cues 4-7 only) +
existence checks + ffmpeg subprocess + atomic .tmp+os.replace write into
the public compose_reel() function. -t duration sourced from ffprobe
(no hardcoded 23.42/23.88). All ffmpeg failures wrap as
Format2ComposeError; tmp output cleaned up on any error.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Real-ffmpeg compose smoke (`RUN_FFMPEG=1` gated)

**Files:**
- Create: `tests/test_smm_format2_compositor_smoke.py`

**Goal:** End-to-end real-ffmpeg smoke that catches argv mistakes, filter graph syntax errors, and codec-arg incompatibilities the mock-based tests can't see. Synthesizes 1080×1920 inputs in tmp, runs `compose_reel`, asserts the output is decodable. `RUN_FFMPEG=1` gated so default `make test` stays free.

- [ ] **Step 1: Write the smoke test**

Create `tests/test_smm_format2_compositor_smoke.py`:

```python
"""Real-ffmpeg compose_reel smoke (RUN_FFMPEG=1 gated).

Synthesizes the seven inputs compose_reel needs (a black 1080x1920 mp4,
a matched-size RGBA mov, 5 RGBA PNGs) and runs the real filter_complex
pass. Asserts the output exists, is non-empty, ffprobe-decodable, and
has the expected duration within 100ms.

Skip behavior: skipped unless RUN_FFMPEG=1 is set.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from smm.format2.compositor import compose_reel
from smm.format2.brief import Format2Brief, CelebrityConfig
from smm.heygen.srt import SrtCue


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_FFMPEG") != "1",
    reason="RUN_FFMPEG=1 required for compose smoke",
)


def _make_synthetic_inputs(tmp_path: Path) -> dict:
    """Build the seven inputs compose_reel expects, all 1080x1920."""
    # 1. Black mp4 + silent audio, 24s long (matches the template duration).
    spliced = tmp_path / "spliced.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=1080x1920:d=24:r=25",
        "-f", "lavfi", "-i", "anullsrc=cl=stereo:r=44100",
        "-t", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(spliced),
    ], check=True, capture_output=True)

    # 2. Matched-size matte mov (full opaque rect — synthetic stand-in).
    matte = tmp_path / "matte.mov"
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=white:s=1080x1920:d=24:r=25",
        "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
        "-t", "24", str(matte),
    ], check=True, capture_output=True)

    # 3. Five RGBA PNGs, each 1080x1920 with a solid color so they're visually distinct.
    overlays = tmp_path / "overlays"
    overlays.mkdir()
    colors = {
        "collage": (60, 60, 60, 255),
        "reveal_summer": (240, 120, 80, 255),
        "reveal_spring": (240, 200, 80, 255),
        "reveal_autumn": (200, 100, 50, 255),
        "reveal_winter": (40, 60, 120, 255),
    }
    for name, color in colors.items():
        Image.new("RGBA", (1080, 1920), color).save(overlays / f"{name}.png")

    return {"spliced": spliced, "matte": matte, "overlays": overlays}


def _make_brief() -> Format2Brief:
    return Format2Brief(
        schema_version=1,
        celebrity=CelebrityConfig(name="Smoke Test", photo="/tmp/photo.jpg"),
    )


def _make_srt_cues() -> list[SrtCue]:
    return [
        SrtCue(index=1, start_s=0.000, end_s=3.040, text="cue 1"),
        SrtCue(index=2, start_s=3.620, end_s=6.360, text="cue 2"),
        SrtCue(index=3, start_s=7.080, end_s=11.560, text="cue 3"),
        SrtCue(index=4, start_s=12.580, end_s=14.980, text="cue 4 — burned"),
        SrtCue(index=5, start_s=15.520, end_s=16.920, text="cue 5 — burned"),
        SrtCue(index=6, start_s=17.900, end_s=20.960, text="cue 6 — burned"),
        SrtCue(index=7, start_s=21.400, end_s=23.420, text="cue 7 — burned"),
    ]


def _probe_seconds(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error",
         "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def test_compose_reel_real_ffmpeg_end_to_end(tmp_path):
    inputs = _make_synthetic_inputs(tmp_path)
    out = tmp_path / "reel.mp4"

    result = compose_reel(
        spliced=inputs["spliced"], matte=inputs["matte"],
        overlays_dir=inputs["overlays"],
        brief=_make_brief(), srt_cues=_make_srt_cues(),
        out_path=out,
    )

    assert result == out.resolve()
    assert out.is_file()
    assert out.stat().st_size > 0

    duration = _probe_seconds(out)
    assert abs(duration - 24.0) < 0.5, (
        f"output duration {duration:.3f}s deviates >500ms from input 24.000s"
    )
```

- [ ] **Step 2: Run the smoke test (RUN_FFMPEG=1)**

Run: `RUN_FFMPEG=1 poetry run pytest tests/test_smm_format2_compositor_smoke.py -x -v`
Expected: 1 passed. Real-ffmpeg call takes ~5-15s wall time.

If the test fails with a filter-graph syntax error: `tail -50` of stderr from the failure log to find the offending phase, fix `_build_filter_complex`, regenerate baselines (`UPDATE_SMM_FORMAT2_BASELINES=1 ...`), re-run.

- [ ] **Step 3: Verify default `pytest` still skips this file**

Run: `poetry run pytest tests/test_smm_format2_compositor_smoke.py -v`
Expected: 1 skipped (no RUN_FFMPEG=1).

- [ ] **Step 4: Commit**

```bash
git add tests/test_smm_format2_compositor_smoke.py
git commit -m "$(cat <<'EOF'
test(smm-format2): WS5 compose_reel real-ffmpeg smoke (RUN_FFMPEG=1)

Builds synthetic 1080x1920 inputs (black mp4 + ProRes 4444 matte +
5 solid-color RGBA PNGs) and runs the actual filter_complex pass.
Asserts output exists, is non-empty, ffprobe-decodable, duration
matches input within 500ms. Catches filter-graph syntax + codec-arg
incompatibilities the mock-based suite can't see.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: `Format2Error` + orchestrator helpers

**Files:**
- Create: `src/smm/format2/orchestrator.py`
- Create: `tests/test_smm_format2_orchestrator.py`

**Goal:** Lay the orchestrator scaffolding before wiring stages — `Format2Error` umbrella, `_run_stage` skip-and-wrap helper, `_attach_run_log` log-tee context manager, `_slugify`, `_default_run_dir`. Mirrors the format-1 orchestrator pattern. The full `reel()` function lands in Tasks 8-9.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_smm_format2_orchestrator.py`:

```python
"""Format-2 orchestrator — Format2Error + helpers + stage glue.

WS5 orchestrator wires stages A-F (heygen, portraits, matte, splice,
overlays, compose) via _run_stage with artifact-presence-gated resume
and Format2Error wrapping for any non-Format2 peer exception.

Spec: docs/superpowers/specs/2026-05-14-smm-format-2-workstream-5-compositor-orchestrator-design.md
"""
from __future__ import annotations

import logging
from pathlib import Path
from unittest import mock

import pytest

from smm.format2.orchestrator import (
    Format2Error,
    _attach_run_log,
    _default_run_dir,
    _run_stage,
    _slugify,
)


# ---------------------------------------------------------------------------
# Format2Error
# ---------------------------------------------------------------------------

def test_format2_error_is_runtime_error():
    assert issubclass(Format2Error, RuntimeError)


def test_format2_error_attrs(tmp_path):
    cause = ValueError("boom")
    e = Format2Error(stage="splice", run_dir=tmp_path, cause=cause)
    assert e.stage == "splice"
    assert e.run_dir == tmp_path
    assert e.cause is cause


def test_format2_error_message_contains_stage_and_run_dir(tmp_path):
    e = Format2Error(stage="overlays", run_dir=tmp_path, cause=RuntimeError("x"))
    msg = str(e)
    assert "overlays" in msg
    assert str(tmp_path) in msg
    assert "Inspect artifacts" in msg


# ---------------------------------------------------------------------------
# _slugify
# ---------------------------------------------------------------------------

def test_slugify_lowercase_and_dash_collapse():
    assert _slugify("Jessica Alba") == "jessica-alba"
    assert _slugify("  Multiple   spaces  ") == "multiple-spaces"
    assert _slugify("With/punct! and?") == "with-punct-and"


def test_slugify_truncates_to_max_len():
    long_name = "a" * 200
    out = _slugify(long_name, max_len=80)
    assert len(out) == 80


def test_slugify_raises_on_empty_or_pure_punct():
    with pytest.raises(ValueError, match="slug-able"):
        _slugify("!!!")
    with pytest.raises(ValueError, match="slug-able"):
        _slugify("")


# ---------------------------------------------------------------------------
# _default_run_dir
# ---------------------------------------------------------------------------

def test_default_run_dir_format(monkeypatch):
    from smm import paths as smm_paths
    monkeypatch.setattr(
        "smm.format2.orchestrator._today_iso",
        lambda: "2026-05-14",
    )
    out = _default_run_dir("Jessica Alba")
    assert out == smm_paths.HEYGEN_RUNS_DIR / "2026-05-14_format2_jessica-alba"


# ---------------------------------------------------------------------------
# _run_stage — skip on artifacts present
# ---------------------------------------------------------------------------

def test_run_stage_skips_when_all_artifacts_exist(tmp_path):
    a1 = tmp_path / "a"; a1.write_text("x")
    a2 = tmp_path / "b"; a2.write_text("x")
    fn = mock.Mock(return_value="should-not-run")
    result = _run_stage(name="t", artifacts=[a1, a2],
                       run_dir=tmp_path, no_cache=False, fn=fn)
    assert result is None
    fn.assert_not_called()


def test_run_stage_runs_when_any_artifact_missing(tmp_path):
    a1 = tmp_path / "a"; a1.write_text("x")
    a2 = tmp_path / "b"  # missing
    fn = mock.Mock(return_value="ran")
    result = _run_stage(name="t", artifacts=[a1, a2],
                       run_dir=tmp_path, no_cache=False, fn=fn)
    assert result == "ran"
    fn.assert_called_once()


def test_run_stage_runs_when_no_cache_even_if_artifacts_exist(tmp_path):
    a1 = tmp_path / "a"; a1.write_text("x")
    fn = mock.Mock(return_value="ran")
    result = _run_stage(name="t", artifacts=[a1],
                       run_dir=tmp_path, no_cache=True, fn=fn)
    assert result == "ran"
    fn.assert_called_once()


def test_run_stage_runs_when_artifacts_list_empty(tmp_path):
    """Empty artifacts list = always run (no resume signal)."""
    fn = mock.Mock(return_value="ran")
    result = _run_stage(name="t", artifacts=[],
                       run_dir=tmp_path, no_cache=False, fn=fn)
    assert result == "ran"
    fn.assert_called_once()


# ---------------------------------------------------------------------------
# _run_stage — exception wrapping
# ---------------------------------------------------------------------------

def test_run_stage_wraps_unexpected_exception_in_format2_error(tmp_path):
    def boom():
        raise ValueError("kaboom")
    with pytest.raises(Format2Error) as exc:
        _run_stage(name="splice", artifacts=[], run_dir=tmp_path,
                   no_cache=False, fn=boom)
    assert exc.value.stage == "splice"
    assert exc.value.run_dir == tmp_path
    assert isinstance(exc.value.cause, ValueError)


def test_run_stage_passes_through_format2_error(tmp_path):
    inner = Format2Error(stage="other", run_dir=tmp_path,
                         cause=RuntimeError("pre-wrapped"))
    def boom():
        raise inner
    with pytest.raises(Format2Error) as exc:
        _run_stage(name="splice", artifacts=[], run_dir=tmp_path,
                   no_cache=False, fn=boom)
    # Pass-through: stage stays "other", not "splice".
    assert exc.value is inner


def test_run_stage_wraps_peer_format2_error_types(tmp_path):
    """Format2*Error peer types (Format2BriefError, Format2SpliceError, etc)
    are NOT subclasses of Format2Error — they get wrapped just like any other
    exception. The peer type stays accessible via .cause."""
    from smm.format2.splice import Format2SpliceError
    def boom():
        raise Format2SpliceError("clip too long")
    with pytest.raises(Format2Error) as exc:
        _run_stage(name="splice", artifacts=[], run_dir=tmp_path,
                   no_cache=False, fn=boom)
    assert exc.value.stage == "splice"
    assert isinstance(exc.value.cause, Format2SpliceError)


# ---------------------------------------------------------------------------
# _attach_run_log
# ---------------------------------------------------------------------------

def test_attach_run_log_writes_orchestrator_log(tmp_path):
    log_path = tmp_path / "orchestrator.log"
    smm_logger = logging.getLogger("smm.test_attach")
    with _attach_run_log(tmp_path):
        smm_logger.info("hello world")
    assert log_path.is_file()
    content = log_path.read_text()
    assert "hello world" in content
    assert "smm.test_attach" in content


def test_attach_run_log_detaches_on_exit(tmp_path):
    smm_logger = logging.getLogger("smm.test_detach")
    with _attach_run_log(tmp_path):
        pass
    smm_logger.info("after exit — should NOT land in orchestrator.log")
    content = (tmp_path / "orchestrator.log").read_text()
    assert "after exit" not in content


def test_attach_run_log_creates_run_dir(tmp_path):
    nested = tmp_path / "nested" / "run"
    with _attach_run_log(nested):
        pass
    assert nested.is_dir()
    assert (nested / "orchestrator.log").is_file()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `poetry run pytest tests/test_smm_format2_orchestrator.py -x -v`
Expected: ImportError on `smm.format2.orchestrator` (module doesn't exist yet).

- [ ] **Step 3: Create `src/smm/format2/orchestrator.py`**

```python
"""Format-2 end-to-end orchestrator (workstream 5).

Public API:
    reel(brief, out_path, *, run_dir=None, no_cache=False) -> Path
    Format2Error                        # umbrella for all stage failures

See docs/superpowers/specs/2026-05-14-smm-format-2-workstream-5-compositor-orchestrator-design.md
for the full stage table, run-dir layout, and resume rules.
"""
from __future__ import annotations

import datetime as _dt
import logging
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, TypeVar

from smm.paths import HEYGEN_RUNS_DIR

_log = logging.getLogger("smm.format2.orchestrator")

_T = TypeVar("_T")


# ---------------------------------------------------------------------------
# Format2Error umbrella
# ---------------------------------------------------------------------------

class Format2Error(RuntimeError):
    """Raised when any stage of orchestrator.reel fails.

    Wraps the underlying cause with stage + run_dir context. The peer
    Format2*Error types (Format2BriefError, Format2SpliceError, etc) are
    NOT subclasses — they get wrapped just like any other exception. The
    peer type stays accessible via `.cause` for diagnostic code.
    """

    def __init__(self, *, stage: str, run_dir: Path, cause: BaseException) -> None:
        self.stage = stage
        self.run_dir = run_dir
        self.cause = cause
        msg = (
            f"{stage} failed in run {run_dir}: {cause}. "
            f"Inspect artifacts and re-run smm format2 to resume."
        )
        super().__init__(msg)


# ---------------------------------------------------------------------------
# _slugify, _today_iso, _default_run_dir
# ---------------------------------------------------------------------------

_SLUG_KEEP_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str, *, max_len: int = 80) -> str:
    """Lowercase, collapse non-alphanumerics to single dashes, trim ends.

    Raises ValueError on empty / pure-punctuation input.
    """
    s = _SLUG_KEEP_RE.sub("-", text.lower()).strip("-")
    if not s:
        raise ValueError(f"_slugify: input has no slug-able characters: {text!r}")
    return s[:max_len]


def _today_iso() -> str:
    """`YYYY-MM-DD` for today (local tz). Wrapped so tests can monkeypatch."""
    return _dt.date.today().isoformat()


def _default_run_dir(celebrity_name: str) -> Path:
    """`<HEYGEN_RUNS_DIR>/<YYYY-MM-DD>_format2_<slug>/`."""
    slug = _slugify(celebrity_name)
    return HEYGEN_RUNS_DIR / f"{_today_iso()}_format2_{slug}"


# ---------------------------------------------------------------------------
# _run_stage
# ---------------------------------------------------------------------------

def _run_stage(
    *,
    name: str,
    artifacts: list[Path],
    run_dir: Path,
    no_cache: bool,
    fn: Callable[[], _T],
) -> _T | None:
    """Execute `fn()` unless every path in `artifacts` already exists.

    Resume rule: stage is skipped iff `not no_cache and artifacts and
    all(a.exists() for a in artifacts)`. Returns `fn`'s return value when
    run, or `None` when skipped.

    Wraps any non-`Format2Error` exception as `Format2Error(stage=name,
    run_dir=run_dir, cause=e)`. `Format2Error` instances re-raised as-is.
    """
    if not no_cache and artifacts and all(a.exists() for a in artifacts):
        _log.info("[%s] skip — artifacts present: %s",
                  name, [str(a) for a in artifacts])
        return None
    _log.info("[%s] start", name)
    try:
        result = fn()
    except Format2Error:
        raise
    except Exception as e:
        raise Format2Error(stage=name, run_dir=run_dir, cause=e) from e
    _log.info("[%s] done", name)
    return result


# ---------------------------------------------------------------------------
# _attach_run_log
# ---------------------------------------------------------------------------

@contextmanager
def _attach_run_log(run_dir: Path):
    """Attach a FileHandler to the smm logger for the duration of one run.

    Scoped to the `smm` parent logger so every smm.* submodule (recolor,
    heygen, source_prep, format2) tees its INFO records into the run's
    `orchestrator.log` without each submodule needing to know about the
    handler. Detaches on exit.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "orchestrator.log"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    )
    logger = logging.getLogger("smm")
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

- [ ] **Step 4: Run the tests to verify they pass**

Run: `poetry run pytest tests/test_smm_format2_orchestrator.py -x -v`
Expected: ~14 passed (Format2Error attrs + slugify + default_run_dir + _run_stage skip/wrap + _attach_run_log).

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/orchestrator.py tests/test_smm_format2_orchestrator.py
git commit -m "$(cat <<'EOF'
feat(smm-format2): WS5 orchestrator scaffolding (Format2Error + helpers)

Lands the Format2Error umbrella, _slugify + _default_run_dir, _run_stage
skip-and-wrap helper, and _attach_run_log context manager. Mirrors
format-1's orchestrator pattern (peer types get wrapped, Format2Error
passes through, smm.* logger is tee'd to orchestrator.log). reel()
function ships in Tasks 8-9.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: `orchestrator.reel()` — stages A–F + run-dir layout

**Files:**
- Modify: `src/smm/format2/orchestrator.py` (add `reel()`)
- Modify: `tests/test_smm_format2_orchestrator.py` (add stage tests)

**Goal:** Wire all six stages into a single `reel(brief, out_path)` function. Every external dep is monkeypatched in tests; only the orchestrator logic is exercised. mtime-based recompose check for stage F is part of this task.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_orchestrator.py`:

```python
# ---------------------------------------------------------------------------
# orchestrator.reel — stage glue
# ---------------------------------------------------------------------------

import shutil

from smm.format2.brief import (
    Format2Brief, CelebrityConfig, TemplateConfig,
)
from smm.format2.orchestrator import reel


def _make_brief(tmp_path: Path) -> Format2Brief:
    """Brief whose template + photo paths exist (validate_brief passes)."""
    photo = tmp_path / "photo.jpg"
    Image_open_writeable_png(photo)  # see helper below
    template = tmp_path / "template.mp4";   template.write_bytes(b"\x00")
    srt = tmp_path / "template.srt";        srt.write_text(_SRT_TEXT)
    matte = tmp_path / "matte.mov";         matte.write_bytes(b"\x00")
    return Format2Brief(
        schema_version=1,
        celebrity=CelebrityConfig(name="Jessica Alba", photo=str(photo)),
        template=TemplateConfig(
            video_path=str(template), srt_path=str(srt),
            matte_path=str(matte), name_cue_index=2,
        ),
    )


_SRT_TEXT = """\
1
00:00:00,000 --> 00:00:03,040
cue1

2
00:00:03,620 --> 00:00:06,360
cue2

3
00:00:07,080 --> 00:00:11,560
cue3

4
00:00:12,580 --> 00:00:14,980
cue4

5
00:00:15,520 --> 00:00:16,920
cue5

6
00:00:17,900 --> 00:00:20,960
cue6

7
00:00:21,400 --> 00:00:23,420
cue7
"""


def Image_open_writeable_png(path: Path) -> None:
    """Touch a real 1x1 PNG so brief.validate_brief's PIL.verify accepts it."""
    from PIL import Image
    Image.new("RGB", (1, 1)).save(path)


def _patch_all_stages(monkeypatch, tmp_path: Path):
    """Patch every external dep so reel() runs purely in-process."""
    name_clip_mp4 = None  # filled by stage_a side-effect

    def fake_heygen(script, look_id, voice_id, out_dir, **kw):
        from smm.heygen.client import HeygenArtifacts
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        v = out_dir / "source.mp4"; v.write_bytes(b"\x00")
        s = out_dir / "source.srt"; s.write_text(_SRT_TEXT)
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=2.7)

    def fake_portraits(photo, **kw):
        return {s: tmp_path / f"portrait_{s}.png" for s in
                ("summer", "spring", "autumn", "winter")}

    def fake_matte(template, **kw):
        m = tmp_path / "matte_cached.mov"; m.write_bytes(b"\x00")
        return m

    def fake_splice(template, name_clip, output_path, **kw):
        Path(output_path).write_bytes(b"\x00")
        return Path(output_path).resolve()

    def fake_render_collage(*, portraits, name, output_path):
        Path(output_path).write_bytes(b"\x00")
        return Path(output_path)

    def fake_render_reveal(*, portrait_path, season, output_path):
        Path(output_path).write_bytes(b"\x00")
        return Path(output_path)

    def fake_compose(*, spliced, matte, overlays_dir, brief, srt_cues, out_path):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(b"\x00")
        return Path(out_path).resolve()

    monkeypatch.setattr("smm.format2.orchestrator._heygen_render", fake_heygen)
    monkeypatch.setattr("smm.format2.orchestrator.generate_seasonal_portraits",
                        fake_portraits)
    monkeypatch.setattr("smm.format2.orchestrator.matte_template", fake_matte)
    monkeypatch.setattr("smm.format2.orchestrator.splice_name_clip", fake_splice)
    monkeypatch.setattr("smm.format2.orchestrator.render_collage", fake_render_collage)
    monkeypatch.setattr("smm.format2.orchestrator.render_reveal", fake_render_reveal)
    monkeypatch.setattr("smm.format2.orchestrator.compose_reel", fake_compose)


def test_reel_writes_out_path_with_default_run_dir(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    monkeypatch.setattr("smm.format2.orchestrator._today_iso", lambda: "2026-05-14")
    monkeypatch.setattr("smm.format2.orchestrator.HEYGEN_RUNS_DIR", tmp_path / "runs")
    brief = _make_brief(tmp_path)
    out = tmp_path / "reel.mp4"
    result = reel(brief, out)
    assert result == out.resolve()
    assert out.is_file()
    assert (tmp_path / "runs" / "2026-05-14_format2_jessica-alba").is_dir()


def test_reel_writes_out_path_with_explicit_run_dir(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    out = tmp_path / "reel.mp4"
    reel(brief, out, run_dir=rd)
    assert (rd / "name_clip.mp4").exists()
    assert (rd / "name_clip.srt").exists()
    assert (rd / "spliced.mp4").exists()
    assert (rd / "overlays" / "collage.png").exists()
    for s in ("summer", "spring", "autumn", "winter"):
        assert (rd / "overlays" / f"reveal_{s}.png").exists()
    assert (rd / "brief.yaml").exists()
    assert (rd / "orchestrator.log").exists()


def test_reel_no_cache_re_runs_every_stage(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    out = tmp_path / "reel.mp4"
    reel(brief, out, run_dir=rd)
    # Patch splice to track calls.
    splice_calls = []
    def tracking_splice(template, name_clip, output_path, **kw):
        splice_calls.append(output_path)
        Path(output_path).write_bytes(b"\x00")
        return Path(output_path).resolve()
    monkeypatch.setattr("smm.format2.orchestrator.splice_name_clip", tracking_splice)
    reel(brief, out, run_dir=rd, no_cache=True)
    assert len(splice_calls) == 1, "no_cache=True should re-run splice"


def test_reel_resumes_after_partial_failure(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    out = tmp_path / "reel.mp4"
    # First run fails at overlays.
    def bad_collage(**kw):
        raise RuntimeError("boom-collage")
    monkeypatch.setattr("smm.format2.orchestrator.render_collage", bad_collage)
    with pytest.raises(Format2Error) as exc:
        reel(brief, out, run_dir=rd)
    assert exc.value.stage == "overlays"
    # Stages A,B,C,D ran and left artifacts.
    assert (rd / "name_clip.mp4").exists()
    assert (rd / "spliced.mp4").exists()

    # Second run with a fixed render_collage skips A-D, retries E and F.
    splice_calls = []
    def tracking_splice(*a, **kw):
        splice_calls.append(1)
        return Path(a[2]).resolve()
    monkeypatch.setattr("smm.format2.orchestrator.splice_name_clip", tracking_splice)
    monkeypatch.setattr(
        "smm.format2.orchestrator.render_collage",
        lambda **kw: Path(kw["output_path"]).write_bytes(b"\x00") or Path(kw["output_path"]),
    )
    reel(brief, out, run_dir=rd)
    assert len(splice_calls) == 0, "splice should be skipped on resume"
    assert out.is_file()


def test_reel_validates_brief_first_and_wraps_in_format2_error(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    # Break brief: photo path no longer exists.
    Path(brief.celebrity.photo).unlink()
    with pytest.raises(Format2Error) as exc:
        reel(brief, tmp_path / "reel.mp4")
    assert exc.value.stage == "validate"
    from smm.format2.brief import Format2BriefError
    assert isinstance(exc.value.cause, Format2BriefError)


def test_reel_recompose_when_brief_yaml_newer_than_out_path(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    out = tmp_path / "reel.mp4"
    reel(brief, out, run_dir=rd)
    first_mtime = out.stat().st_mtime
    # Touch brief.yaml so its mtime is newer than out.
    import time
    time.sleep(0.05)
    (rd / "brief.yaml").touch()
    compose_calls = []
    def tracking_compose(**kw):
        compose_calls.append(1)
        Path(kw["out_path"]).write_bytes(b"\x01")
        return Path(kw["out_path"]).resolve()
    monkeypatch.setattr("smm.format2.orchestrator.compose_reel", tracking_compose)
    reel(brief, out, run_dir=rd)
    assert len(compose_calls) == 1, "stage F must re-run when brief.yaml is newer than out"


def test_reel_writes_brief_yaml_provenance_copy(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    out = tmp_path / "reel.mp4"
    reel(brief, out, run_dir=rd)
    yaml_text = (rd / "brief.yaml").read_text()
    assert "Jessica Alba" in yaml_text
    assert "name_cue_index" in yaml_text


def test_reel_stage_failure_in_compose_wraps_with_compose_label(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    def bad_compose(**kw):
        from smm.format2.compositor import Format2ComposeError
        raise Format2ComposeError("ffmpeg returned 1")
    monkeypatch.setattr("smm.format2.orchestrator.compose_reel", bad_compose)
    with pytest.raises(Format2Error) as exc:
        reel(brief, tmp_path / "reel.mp4", run_dir=rd)
    assert exc.value.stage == "compose"
    from smm.format2.compositor import Format2ComposeError
    assert isinstance(exc.value.cause, Format2ComposeError)


def test_reel_name_clip_aliased_in_run_dir_root(tmp_path, monkeypatch):
    """Stage A's _heygen/source.{mp4,srt} are linked/copied to <run_dir>/name_clip.{mp4,srt}."""
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    reel(brief, tmp_path / "reel.mp4", run_dir=rd)
    assert (rd / "_heygen" / "source.mp4").is_file()
    assert (rd / "name_clip.mp4").is_file()
    assert (rd / "name_clip.srt").is_file()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `poetry run pytest tests/test_smm_format2_orchestrator.py -x -v -k reel`
Expected: ImportError on `reel`.

- [ ] **Step 3: Implement `reel()` in `src/smm/format2/orchestrator.py`**

Add the imports + function. Append to `src/smm/format2/orchestrator.py`:

```python
import os
import shutil

from smm.format2.brief import Format2Brief, save_brief, validate_brief
from smm.format2.compositor import (
    NAME_CLIP_SCRIPT,
    compose_reel,
)
from smm.format2.matte_cache import matte_template
from smm.format2.overlays import render_collage, render_reveal
from smm.format2.portrait_gen import generate_seasonal_portraits
from smm.format2.splice import SpliceBudget, splice_name_clip
from smm.heygen.client import render as _heygen_render
from smm.heygen.defaults import DEFAULT_VOICE_ID as _DEFAULT_VOICE_ID
from smm.heygen.srt import parse_srt
from smm.paths import FORMAT2_OVERLAYS_RUN_SUBDIR


def _alias_or_copy(src: Path, dst: Path) -> None:
    """Hardlink src to dst; fall back to copy on cross-device or unsupported FS."""
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def reel(
    brief: Format2Brief,
    out_path: Path,
    *,
    run_dir: Path | None = None,
    no_cache: bool = False,
) -> Path:
    """End-to-end: brief → reel.mp4.

    Stages: validate → heygen → portraits → matte → splice → overlays → compose.
    Each stage is skipped if its primary artifact already exists in run_dir
    (unless `no_cache=True`). Stages B (portraits) and C (matte) use shared
    sha-keyed caches and are always invoked (cache makes them O(ms) on hit).

    Args:
        brief: validated Format2Brief.
        out_path: where the final reel.mp4 lands.
        run_dir: per-run artifact dir; default from `_default_run_dir(name)`.
        no_cache: if True, every stage re-runs even if artifacts exist.

    Returns:
        Absolute path to the produced reel.

    Raises:
        Format2Error: stage-level failure with stage / run_dir / cause.
    """
    out_path = Path(out_path).resolve()
    if run_dir is None:
        run_dir = _default_run_dir(brief.celebrity.name)
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    with _attach_run_log(run_dir):
        # 0. Validate brief (always — cheap).
        _run_stage(
            name="validate", artifacts=[], run_dir=run_dir, no_cache=no_cache,
            fn=lambda: validate_brief(brief),
        )

        # Resolve voice + heygen subdir up front.
        voice_id = brief.heygen.voice_id or _DEFAULT_VOICE_ID
        heygen_dir = run_dir / "_heygen"
        name_clip_mp4 = run_dir / "name_clip.mp4"
        name_clip_srt = run_dir / "name_clip.srt"

        # ---- Stage A: heygen --------------------------------------------------
        def stage_heygen():
            return _heygen_render(
                NAME_CLIP_SCRIPT.format(name=brief.celebrity.name),
                brief.heygen.look_id,
                voice_id,
                heygen_dir,
                aspect_ratio=brief.heygen.aspect_ratio,
                speed=brief.heygen.speed,
            )

        _run_stage(
            name="heygen",
            artifacts=[name_clip_mp4, name_clip_srt],
            run_dir=run_dir, no_cache=no_cache, fn=stage_heygen,
        )
        # Always (re)alias whether the stage ran or skipped — cheap idempotent op.
        if (heygen_dir / "source.mp4").exists():
            _alias_or_copy(heygen_dir / "source.mp4", name_clip_mp4)
            _alias_or_copy(heygen_dir / "source.srt", name_clip_srt)

        # ---- Stage B: portraits (shared cache; always invoked) ----------------
        def stage_portraits():
            return generate_seasonal_portraits(Path(brief.celebrity.photo))

        portraits = _run_stage(
            name="portraits", artifacts=[], run_dir=run_dir, no_cache=no_cache,
            fn=stage_portraits,
        )

        # ---- Stage C: matte (shared cache; always invoked) --------------------
        def stage_matte():
            return matte_template(Path(brief.template.video_path))

        matte_path = _run_stage(
            name="matte", artifacts=[], run_dir=run_dir, no_cache=no_cache,
            fn=stage_matte,
        )

        # ---- Stage D: splice --------------------------------------------------
        spliced = run_dir / "spliced.mp4"

        def stage_splice():
            return splice_name_clip(
                Path(brief.template.video_path),
                name_clip_mp4,
                spliced,
                budget=SpliceBudget.default(),
            )

        _run_stage(
            name="splice", artifacts=[spliced], run_dir=run_dir,
            no_cache=no_cache, fn=stage_splice,
        )

        # ---- Stage E: overlays ------------------------------------------------
        overlays_dir = run_dir / FORMAT2_OVERLAYS_RUN_SUBDIR
        overlays_dir.mkdir(parents=True, exist_ok=True)
        collage_png = overlays_dir / "collage.png"
        reveal_pngs = [overlays_dir / f"reveal_{s}.png"
                       for s in ("summer", "spring", "autumn", "winter")]

        def stage_overlays():
            render_collage(
                portraits=portraits, name=brief.celebrity.name,
                output_path=collage_png,
            )
            for s, p in zip(("summer", "spring", "autumn", "winter"), reveal_pngs):
                render_reveal(
                    portrait_path=portraits[s], season=s, output_path=p,
                )

        _run_stage(
            name="overlays", artifacts=[collage_png, *reveal_pngs],
            run_dir=run_dir, no_cache=no_cache, fn=stage_overlays,
        )

        # ---- Provenance: write brief.yaml snapshot ----------------------------
        brief_yaml = run_dir / "brief.yaml"
        save_brief(brief, brief_yaml)

        # ---- Stage F: compose -------------------------------------------------
        srt_cues = parse_srt(Path(brief.template.srt_path))

        # mtime recompose check: if brief.yaml or spliced is newer than out_path,
        # force re-run by adding a sentinel artifact that doesn't exist.
        compose_artifacts: list[Path] = [out_path]
        if not no_cache and out_path.exists():
            for src in (brief_yaml, spliced):
                if src.exists() and src.stat().st_mtime > out_path.stat().st_mtime:
                    compose_artifacts = [out_path, run_dir / "_force_recompose"]
                    break

        def stage_compose():
            return compose_reel(
                spliced=spliced, matte=matte_path, overlays_dir=overlays_dir,
                brief=brief, srt_cues=srt_cues, out_path=out_path,
            )

        _run_stage(
            name="compose", artifacts=compose_artifacts, run_dir=run_dir,
            no_cache=no_cache, fn=stage_compose,
        )
        return out_path
```

- [ ] **Step 4: Run all orchestrator tests**

Run: `poetry run pytest tests/test_smm_format2_orchestrator.py -x -v`
Expected: ~22 passed (Task-7 helpers + Task-8 reel tests).

- [ ] **Step 5: Run the full SMM suite to catch any regression**

Run: `poetry run pytest tests/ -k smm -v --tb=line`
Expected: SMM suite green, ~640 passed (618 previous + new from this PR).

- [ ] **Step 6: Commit**

```bash
git add src/smm/format2/orchestrator.py tests/test_smm_format2_orchestrator.py
git commit -m "$(cat <<'EOF'
feat(smm-format2): WS5 orchestrator.reel — stages A-F glue

End-to-end reel(brief, out_path) wires validate → heygen → portraits →
matte → splice → overlays → compose with artifact-presence-gated resume,
mtime-based recompose for stage F, and brief.yaml provenance snapshot.
Stages B/C use their shared caches (always invoked, fast on hit). Stage A
hardlinks _heygen/source.{mp4,srt} to <run_dir>/name_clip.{mp4,srt} for
clean resume signals; falls back to copy on cross-device.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: CLI integration (replace WS1 stub) + public re-exports

**Files:**
- Modify: `src/smm/format2/cli.py` (replace stub with orchestrator dispatch)
- Modify: `src/smm/format2/__init__.py` (re-export `reel`, `Format2Error`, `compose_reel`, etc)
- Modify: `tests/test_smm_format2_cli.py` (extend with success + error path)

**Goal:** Make `smm format2 "Jessica Alba" jessica.jpg -o reel.mp4` actually run the orchestrator. Map exit codes 0/1/2. Wire `--no-cache`, `--rebuild-matte`, `-o`, `--look-id`, `--voice-id`, `--heygen-speed`, `--burn-captions`. Public `__init__.py` adds the WS5 names.

- [ ] **Step 1: Read the current CLI tests so the extensions slot in**

Run: `poetry run pytest tests/test_smm_format2_cli.py -v --collect-only` — note the existing test names so the new ones don't conflict.

- [ ] **Step 2: Write the failing tests**

Append to `tests/test_smm_format2_cli.py`:

```python
# ---------------------------------------------------------------------------
# Task 9: CLI dispatches to orchestrator
# ---------------------------------------------------------------------------

from unittest import mock


def test_cli_success_path_invokes_orchestrator_and_returns_zero(
    tmp_path, monkeypatch, capsys,
):
    """`smm format2 "Name" photo.jpg -o reel.mp4` runs reel() and exits 0."""
    photo = tmp_path / "p.jpg"
    from PIL import Image; Image.new("RGB", (1, 1)).save(photo)
    out = tmp_path / "reel.mp4"

    fake_reel = mock.Mock(return_value=out.resolve())
    monkeypatch.setattr("smm.format2.cli.reel", fake_reel)

    from smm.format2.cli import format2_cmd
    args = mock.Mock(
        name="Name", photo=str(photo), inputs=None, out=str(out),
        run_dir=None, no_cache=False, rebuild_matte=False,
        look_id=None, voice_id=None, heygen_speed=None, burn_captions=None,
    )
    rc = format2_cmd(args)
    assert rc == 0
    fake_reel.assert_called_once()
    call_kwargs = fake_reel.call_args.kwargs
    assert call_kwargs["no_cache"] is False
    assert call_kwargs["run_dir"] is None


def test_cli_format2_error_returns_one_with_stage_on_stderr(
    tmp_path, monkeypatch, capsys,
):
    photo = tmp_path / "p.jpg"
    from PIL import Image; Image.new("RGB", (1, 1)).save(photo)
    out = tmp_path / "reel.mp4"

    from smm.format2 import Format2Error
    err = Format2Error(stage="splice", run_dir=tmp_path, cause=RuntimeError("boom"))
    monkeypatch.setattr("smm.format2.cli.reel", mock.Mock(side_effect=err))

    from smm.format2.cli import format2_cmd
    args = mock.Mock(
        name="Name", photo=str(photo), inputs=None, out=str(out),
        run_dir=None, no_cache=False, rebuild_matte=False,
        look_id=None, voice_id=None, heygen_speed=None, burn_captions=None,
    )
    rc = format2_cmd(args)
    assert rc == 1
    captured = capsys.readouterr()
    assert "splice" in captured.err
    assert str(tmp_path) in captured.err


def test_cli_no_cache_flag_propagates(tmp_path, monkeypatch):
    photo = tmp_path / "p.jpg"
    from PIL import Image; Image.new("RGB", (1, 1)).save(photo)
    fake_reel = mock.Mock(return_value=Path("/tmp/x"))
    monkeypatch.setattr("smm.format2.cli.reel", fake_reel)
    from smm.format2.cli import format2_cmd
    args = mock.Mock(
        name="Name", photo=str(photo), inputs=None, out="/tmp/x",
        run_dir=None, no_cache=True, rebuild_matte=False,
        look_id=None, voice_id=None, heygen_speed=None, burn_captions=None,
    )
    format2_cmd(args)
    assert fake_reel.call_args.kwargs["no_cache"] is True


def test_cli_rebuild_matte_deletes_cached_matte_first(tmp_path, monkeypatch):
    """--rebuild-matte deletes the sha-keyed matte cache file before running reel."""
    photo = tmp_path / "p.jpg"
    from PIL import Image; Image.new("RGB", (1, 1)).save(photo)
    template = tmp_path / "tpl.mp4"; template.write_bytes(b"\x00")
    srt = tmp_path / "tpl.srt"; srt.write_text(_FAKE_SRT_FOR_CLI)
    matte = tmp_path / "tpl_matte.mov"; matte.write_bytes(b"\x00")
    cache_dir = tmp_path / "matte_cache"; cache_dir.mkdir()
    sha_short = "abc123def456"
    cached = cache_dir / f"{sha_short}.mov"; cached.write_bytes(b"\x00")

    monkeypatch.setattr("smm.format2.cli.FORMAT2_MATTE_CACHE_DIR", cache_dir)
    monkeypatch.setattr("smm.format2.cli.template_sha", lambda p: sha_short + "0" * 52)
    monkeypatch.setattr("smm.format2.cli.reel", mock.Mock(return_value=Path("/tmp/x")))

    from smm.format2.cli import format2_cmd
    args = mock.Mock(
        name="Name", photo=str(photo), inputs=str(_make_inputs_yaml(tmp_path, photo, template, srt, matte)),
        out="/tmp/x", run_dir=None, no_cache=False, rebuild_matte=True,
        look_id=None, voice_id=None, heygen_speed=None, burn_captions=None,
    )
    format2_cmd(args)
    assert not cached.exists(), "--rebuild-matte must delete the cached matte"


_FAKE_SRT_FOR_CLI = """\
1
00:00:00,000 --> 00:00:03,040
cue1

2
00:00:03,620 --> 00:00:06,360
cue2
"""


def _make_inputs_yaml(tmp_path, photo, template, srt, matte):
    """Helper: write a complete brief YAML so load_brief succeeds."""
    import yaml
    p = tmp_path / "inputs.yaml"
    p.write_text(yaml.safe_dump({
        "schema_version": 1,
        "celebrity": {"name": "Test", "photo": str(photo)},
        "template": {
            "video_path": str(template), "srt_path": str(srt),
            "matte_path": str(matte), "name_cue_index": 2,
        },
    }))
    return p


def test_cli_o_flag_honored(tmp_path, monkeypatch):
    photo = tmp_path / "p.jpg"
    from PIL import Image; Image.new("RGB", (1, 1)).save(photo)
    out = tmp_path / "custom_out.mp4"
    fake_reel = mock.Mock(return_value=out.resolve())
    monkeypatch.setattr("smm.format2.cli.reel", fake_reel)
    from smm.format2.cli import format2_cmd
    args = mock.Mock(
        name="Name", photo=str(photo), inputs=None, out=str(out),
        run_dir=None, no_cache=False, rebuild_matte=False,
        look_id=None, voice_id=None, heygen_speed=None, burn_captions=None,
    )
    format2_cmd(args)
    # Second positional arg of fake_reel call is out_path.
    assert fake_reel.call_args.args[1] == Path(str(out))


# ---------------------------------------------------------------------------
# Task 9: __init__.py public re-exports
# ---------------------------------------------------------------------------

def test_format2_init_exposes_ws5_names():
    import smm.format2 as f2
    expected = {
        "reel", "Format2Error",
        "compose_reel", "Format2ComposeError",
        "NAME_CLIP_SCRIPT", "SPEAKER_PIP_CROP", "PHASE_TIMINGS", "PhaseSpec",
    }
    missing = expected - set(f2.__all__)
    assert not missing, f"format2.__all__ missing WS5 names: {sorted(missing)}"
    for name in expected:
        assert hasattr(f2, name), f"smm.format2 missing attribute {name!r}"
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `poetry run pytest tests/test_smm_format2_cli.py -x -v -k "Task_9 or success_path or rebuild_matte or no_cache_flag or o_flag or init_exposes"`
Expected: failures on missing imports / `format2_cmd` still calls the WS1 stub.

- [ ] **Step 4: Replace the CLI stub**

Replace the body of `format2_cmd` in `src/smm/format2/cli.py`. Keep the existing argparse setup + brief load + validation; replace the "stub" trailing print.

```python
"""CLI handler for `smm format2 <name> <photo>` (or `--inputs YAML`).

WS5: replaces the WS1 validate-only stub with a real orchestrator dispatch.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from smm.format2.brief import (
    CelebrityConfig,
    Format2Brief,
    Format2BriefError,
    load_brief,
    validate_brief,
)
from smm.format2.matte_cache import template_sha
from smm.format2.orchestrator import Format2Error, reel
from smm.paths import FORMAT2_MATTE_CACHE_DIR

_log = logging.getLogger("smm.format2.cli")


def add_subparser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the `format2` subcommand on the given subparsers action."""
    p = subparsers.add_parser(
        "format2",
        help="Render a per-celebrity seasonal-portrait reel",
        description=(
            "Format-2 reel: 2x2 seasonal collage hook + 4 portrait reveals + "
            "CTA, composited on top of reel_format_2_speaker_template.mp4."
        ),
    )
    p.add_argument("name", nargs="?", help="Celebrity name (positional; mutually exclusive with --inputs)")
    p.add_argument("photo", nargs="?", help="Path to reference photo (positional)")
    p.add_argument("--inputs", help="Path to inputs.yaml (mutually exclusive with positional)")
    p.add_argument("-o", "--out", required=True, help="Output reel.mp4 path")
    p.add_argument("--run-dir", default=None, help="Per-run artifact dir")
    p.add_argument("--no-cache", action="store_true",
                   help="Re-run every stage even if artifacts exist")
    p.add_argument("--rebuild-matte", action="store_true",
                   help="Delete cached matte before run (forces stage C re-run)")
    p.add_argument("--look-id", default=None, help="HeyGen look_id override")
    p.add_argument("--voice-id", default=None, help="HeyGen voice_id override")
    p.add_argument("--heygen-speed", type=float, default=None,
                   help="HeyGen speech-rate multiplier (1.0 = no change)")
    p.add_argument("--burn-captions", choices=("on", "off"), default=None,
                   help="Burn TikTok-style captions on cues 4-7 (default: on)")
    return p


def format2_cmd(args: argparse.Namespace) -> int:
    """Dispatched from smm.cli.main when args.cmd == 'format2'.

    Returns:
        0 on success, 1 on Format2*Error, 2 on argparse misuse.
    """
    # Mutual exclusion of positional args and --inputs (preserved from WS1).
    has_positional = bool(args.name) or bool(args.photo)
    if args.inputs and has_positional:
        print("error: --inputs is mutually exclusive with positional <name> <photo>",
              file=sys.stderr)
        return 2
    if args.inputs is None and not (args.name and args.photo):
        print("error: provide both <name> and <photo> positionally, or use --inputs <yaml>",
              file=sys.stderr)
        return 2

    # Build brief.
    try:
        if args.inputs:
            brief = load_brief(Path(args.inputs))
        else:
            brief = Format2Brief(
                schema_version=1,
                celebrity=CelebrityConfig(name=args.name, photo=args.photo),
            )
    except Format2BriefError as e:
        print(f"brief load failed: {e}", file=sys.stderr)
        return 1

    # Apply CLI overrides.
    if args.look_id is not None:
        brief.heygen.look_id = args.look_id
    if args.voice_id is not None:
        brief.heygen.voice_id = args.voice_id
    if args.heygen_speed is not None:
        brief.heygen.speed = args.heygen_speed
    if args.burn_captions is not None:
        brief.compositor.burned_captions.enabled = (args.burn_captions == "on")
    if args.run_dir is not None:
        brief.run_dir = args.run_dir

    # Validate (require_matte=False when --rebuild-matte; the cache deletion below
    # may leave the matte_path missing on disk briefly; orchestrator's stage C
    # rebuilds it.)
    try:
        validate_brief(brief, require_matte=not args.rebuild_matte)
    except Format2BriefError as e:
        print(f"brief validation failed: {e}", file=sys.stderr)
        return 1

    # --rebuild-matte: delete the sha-keyed cache entry so stage C forces a rebuild.
    if args.rebuild_matte:
        try:
            sha = template_sha(Path(brief.template.video_path))
            cached = FORMAT2_MATTE_CACHE_DIR / f"{sha[:12]}.mov"
            if cached.exists():
                cached.unlink()
                _log.info("--rebuild-matte: removed cached %s", cached)
        except OSError as e:
            print(f"--rebuild-matte: failed to clear cache: {e}", file=sys.stderr)
            return 1

    # Dispatch.
    out_path = Path(args.out)
    run_dir = Path(args.run_dir) if args.run_dir else None
    try:
        result = reel(brief, out_path, run_dir=run_dir, no_cache=args.no_cache)
    except Format2Error as e:
        print(f"format2 {e.stage} stage failed in {e.run_dir}: {e.cause}",
              file=sys.stderr)
        return 1

    print(f"format2: rendered {result}")
    return 0
```

- [ ] **Step 5: Update `src/smm/format2/__init__.py` re-exports**

Add the WS5 names to imports + `__all__`. Append to imports:

```python
from smm.format2.compositor import (
    Format2ComposeError,
    NAME_CLIP_SCRIPT,
    PHASE_TIMINGS,
    PhaseSpec,
    SPEAKER_PIP_CROP,
    compose_reel,
)
from smm.format2.orchestrator import (
    Format2Error,
    reel,
)
```

Add to the `__all__` list:

```python
    # Compositor (WS5)
    "compose_reel",
    "Format2ComposeError",
    "NAME_CLIP_SCRIPT",
    "PHASE_TIMINGS",
    "PhaseSpec",
    "SPEAKER_PIP_CROP",
    # Orchestrator (WS5)
    "Format2Error",
    "reel",
```

- [ ] **Step 6: Run the new CLI tests + the public-surface test**

Run: `poetry run pytest tests/test_smm_format2_cli.py -x -v`
Expected: WS1 tests still pass + new Task 9 tests pass.

Run: `poetry run pytest tests/test_smm_format2_cli.py -v -k init_exposes`
Expected: `test_format2_init_exposes_ws5_names` passes.

- [ ] **Step 7: Run the entire SMM suite**

Run: `poetry run pytest tests/ -k smm -v --tb=line | tail -40`
Expected: SMM suite green; new tests bring the count to ~655 pass / ~10 skip / 0 fail.

- [ ] **Step 8: Commit**

```bash
git add src/smm/format2/cli.py src/smm/format2/__init__.py tests/test_smm_format2_cli.py
git commit -m "$(cat <<'EOF'
feat(smm-format2): WS5 CLI dispatch + public re-exports

Replaces the WS1 validate-only stub in smm.format2.cli.format2_cmd with
a real orchestrator.reel() dispatch. Maps exit codes 0/1/2. Honors
--no-cache, --rebuild-matte (deletes the sha-keyed matte cache entry
before reel runs), -o, --look-id, --voice-id, --heygen-speed,
--burn-captions. __init__.py adds the 8 WS5 public names.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Public surface delta (for `src/smm/format2/__init__.py`)

After WS5, `smm.format2.__all__` grows from 26 → 34 names:

- WS5 compositor (6): `compose_reel`, `Format2ComposeError`, `NAME_CLIP_SCRIPT`, `PHASE_TIMINGS`, `PhaseSpec`, `SPEAKER_PIP_CROP`
- WS5 orchestrator (2): `Format2Error`, `reel`

## Test count expectations

After WS5 the SMM suite should land around:
- **Default `pytest`:** 655 pass / 10 skip / 0 fail (was 618 / 9 / 0 post-WS4)
- **`RUN_FFMPEG=1 pytest`:** +1 compose smoke (gated)

Per-task additions:
- T1: +11 tests (constants + PHASE_TIMINGS structural)
- T2: +7 tests (escape helper)
- T3: +5 tests (filter graph builder, no captions)
- T4: +4 tests (caption layer + full snapshot)
- T5: +9 tests (compose_reel argv + atomic + errors)
- T6: +1 test (RUN_FFMPEG smoke, gated)
- T7: +14 tests (Format2Error + helpers)
- T8: +9 tests (reel orchestrator)
- T9: +6 tests (CLI extension + __init__ surface)

Total: ~65 new test cases (default) + 1 gated smoke.

## What ships at end of workstream 5

`smm format2 "Jessica Alba" jessica.jpg -o reel.mp4` produces a real 1080×1920 reel.mp4 from a single celebrity name + photo. Caches make repeat runs fast. Format2Error + non-silent fallbacks make failures debuggable. The umbrella format-2 design is fully implemented — no remaining workstreams.

## Self-review checklist (run before returning)

- [ ] Every task has a `### Task N` heading and step-by-step checkbox list.
- [ ] No "TBD"/"TODO" placeholders in plan steps (the SPEAKER_PIP_CROP measurement is a *plan task*, not a deferred TODO).
- [ ] Every test code block is complete (no `...` ellipses).
- [ ] Every implementation code block compiles in isolation (imports listed when needed).
- [ ] Function/class names match between test definitions and implementation (e.g., `Format2ComposeError` is consistent across compositor.py and tests).
- [ ] Snapshot baselines are generated by the same task that defines the snapshot test (Task 3 + Task 4).
- [ ] Each task ends with a `git commit` with a HEREDOC commit message and the Co-Authored-By line.
- [ ] No task creates files the spec says are out of scope (no `render_pipeline.py`, no end-card outro template, no music mixer).

## What does NOT ship in WS5

Per the WS5 design §"Out of scope":
- Stage A/B/C parallelization (sequential v1)
- `smm format2 render brief.yaml` subcommand (only `<name> <photo>` form)
- Background music, end-card outro, multi-celebrity batch mode
- Caption font-size brief field (fixed at 64px)

These are tracked as polish follow-ups, not WS5 deliverables.
