# SMM Module Bootstrap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract the working `scripts/build_color_combos_ffmpeg.py` POC into a clean `src/smm/` package whose render path is driven by a `Brief` YAML instead of hardcoded `SEGMENTS`. End state: `python -m smm render <brief.yaml> -o reel.mp4` produces video equivalent to today's POC output.

**Architecture:** Mirror the module layout in `src/smm/specs/00-architecture.md`. Move state-machine + overlay rendering + ffmpeg graph generation into pure modules. Introduce a `Brief` dataclass + YAML loader and a small SMM palette (carried over byte-equivalent from the POC's `HEX` dict). HeyGen, LLM extraction, recolor, silence-trim, orchestrator are stubbed at package level (subdirectories present but no implementation) — they land in their own sub-spec plans.

**Tech Stack:** Python 3.11, Poetry, PyTorch (RVM via `torch.hub`), ffmpeg subprocess, Pillow, PyYAML (new dep), pytest, dataclasses. Project conventions: host venv pytest (no docker compose), one `filter_complex` pass for compositing.

**Out of scope (covered by later sub-spec plans):**
- LLM extraction (sub-spec 01)
- HeyGen API client (sub-spec 02)
- Silence trim (sub-spec 03)
- Gemini recolor + cache (sub-spec 05)
- Orchestrator + `smm reel` / `smm render-source` / `smm extract` / `smm prebake` CLI subcommands (sub-spec 07)

---

## File structure produced by this plan

```
assets/smm/
  palette.json                           # NEW — seed from POC's HEX dict

src/smm/
  __init__.py                            # NEW — empty
  __main__.py                            # NEW — calls cli.main()
  cli.py                                 # NEW — `render` subcommand only
  brief.py                               # NEW — Brief dataclasses + load/save/validate
  pantone.py                             # NEW — Palette + UnknownColorError
  heygen/
    __init__.py                          # NEW — empty
    srt.py                               # NEW — SrtCue + parse_srt + cue_range_to_seconds
  source_prep/
    __init__.py                          # NEW — empty
    matte.py                             # NEW — RVM speaker matter (port from POC)
  overlays/
    __init__.py                          # NEW — empty
    pantone_card.py                      # NEW — port from scripts/generate_pantone_card.py
    compose_state.py                     # NEW — port back/front state PNG generators
  compositor/
    __init__.py                          # NEW — empty
    ffmpeg_graph.py                      # NEW — port from scripts/build_color_combos_ffmpeg.py

tests/
  test_smm_palette.py                    # NEW
  test_smm_srt.py                        # NEW
  test_smm_brief.py                      # NEW
  test_smm_pantone_card.py               # NEW
  test_smm_compose_state.py              # NEW
  test_smm_compositor_graph.py           # NEW (snapshot test)
  test_smm_cli.py                        # NEW
  fixtures/smm/
    sample_brief.yaml                    # NEW — minimal brief for tests
    full_sample.srt                      # NEW — copy of assets/full_sample_text.srt for tests
    expected_filter_complex.txt          # NEW — golden filter_complex string
  integration/
    test_smm_render_smoke.py             # NEW — end-to-end render against full_sample.mp4
```

`scripts/build_color_combos_ffmpeg.py`, `scripts/build_color_combos.py`, and `scripts/generate_pantone_card.py` stay where they are; they may continue to work standalone but are NOT rewritten as thin wrappers in this plan (keeping rewrites focused on the new package; thin-wrapper conversion can be a follow-up).

---

## Task 1: Package skeleton + dependency

**Files:**
- Create: `src/smm/__init__.py`
- Create: `src/smm/__main__.py`
- Create: `src/smm/cli.py`
- Create: `src/smm/brief.py` (placeholder — full impl in Task 4)
- Create: `src/smm/pantone.py` (placeholder — full impl in Task 2)
- Create: `src/smm/heygen/__init__.py`
- Create: `src/smm/source_prep/__init__.py`
- Create: `src/smm/overlays/__init__.py`
- Create: `src/smm/compositor/__init__.py`
- Modify: `pyproject.toml` (add `pyyaml` dependency)

- [ ] **Step 1: Add PyYAML to pyproject.toml**

Open `pyproject.toml` and add under `[tool.poetry.dependencies]` (alphabetical order, place after `psycopg2-binary` or wherever fits):

```toml
pyyaml = ">=6.0"
```

- [ ] **Step 2: Install the dep**

Run: `poetry lock --no-update && poetry install`
Expected: lock file updates, `pyyaml` installs. No version conflicts.

- [ ] **Step 3: Create empty `__init__.py` files**

Create these files, each containing a single comment line:

`src/smm/__init__.py`:
```python
"""SMM color-combos pipeline. See src/smm/specs/00-architecture.md."""
```

`src/smm/heygen/__init__.py`, `src/smm/source_prep/__init__.py`, `src/smm/overlays/__init__.py`, `src/smm/compositor/__init__.py`: all contain just `""""""` (empty module docstring) — placeholder files so subpackages import.

- [ ] **Step 4: Create `__main__.py`**

`src/smm/__main__.py`:
```python
"""Entry point: `python -m smm <command>`."""
from smm.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Create stub `cli.py` (just enough to run `--help`)**

`src/smm/cli.py`:
```python
"""SMM CLI. Currently exposes only the `render` subcommand;
others land with their respective sub-spec implementations."""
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

    args = parser.parse_args(argv)

    if args.cmd == "render":
        from smm.cli_render import render_cmd
        return render_cmd(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
```

(The `cli_render` module is created in Task 9. Until then, this import will fail at runtime; that's expected — `--help` works regardless.)

- [ ] **Step 6: Create placeholder `brief.py` and `pantone.py`**

These exist so imports in later tasks resolve before their full implementations land. Each file contains a one-line docstring; full content arrives in Tasks 2 and 4.

`src/smm/brief.py`:
```python
"""Brief dataclasses + YAML load/save/validate. See Task 4."""
```

`src/smm/pantone.py`:
```python
"""SMM color palette. See Task 2."""
```

- [ ] **Step 7: Verify CLI `--help` works**

Run: `python -m smm --help`
Expected: argparse usage line including the `render` subcommand. No errors.

Run: `python -m smm render --help`
Expected: usage for `render` showing `brief`, `-o/--out`, `--rebuild-matte`, `--rebuild-overlays`.

- [ ] **Step 8: Commit**

```bash
git add src/smm/__init__.py src/smm/__main__.py src/smm/cli.py \
        src/smm/brief.py src/smm/pantone.py \
        src/smm/heygen/__init__.py src/smm/source_prep/__init__.py \
        src/smm/overlays/__init__.py src/smm/compositor/__init__.py \
        pyproject.toml poetry.lock
git commit -m "feat(smm): package skeleton + pyyaml dep"
```

---

## Task 2: Palette + `pantone.py`

**Files:**
- Create: `assets/smm/palette.json`
- Modify: `src/smm/pantone.py`
- Test: `tests/test_smm_palette.py`

**Background:** The POC's `scripts/build_color_combos_ffmpeg.py` defines a 12-color `HEX` dict in code. This task externalizes that into `assets/smm/palette.json` and exposes a `Palette` class. The broader `assets/smm/pantone_colors.json` (200+ colors) is unchanged — used only by the standalone `scripts/generate_pantone_card.py`. The SMM Brief validates against `palette.json`, not `pantone_colors.json`.

- [ ] **Step 1: Write the failing palette tests**

`tests/test_smm_palette.py`:
```python
import pytest
from smm.pantone import Palette, UnknownColorError, load_palette


def test_load_palette_from_disk():
    p = load_palette()
    # 12 colors carried over from the POC
    assert "red" in p
    assert "burgundy" in p
    assert len(p) == 12


def test_palette_get_returns_hex():
    p = load_palette()
    assert p["red"] == "#d01c1f"
    assert p["black"] == "#2d2c2f"


def test_palette_get_unknown_raises():
    p = load_palette()
    with pytest.raises(UnknownColorError) as exc:
        p["chartreuse"]
    assert "chartreuse" in str(exc.value)
    assert "red" in str(exc.value)  # error lists known colors


def test_palette_contains():
    p = load_palette()
    assert "red" in p
    assert "chartreuse" not in p


def test_palette_iter():
    p = load_palette()
    assert sorted(p) == sorted([
        "red", "pink", "blue", "yellow", "gray", "purple",
        "black", "white", "cream", "navy", "brown", "burgundy",
    ])


def test_palette_explicit_path(tmp_path):
    f = tmp_path / "custom.json"
    f.write_text('{"foo": "#ff0000", "bar": "#00ff00"}')
    p = load_palette(f)
    assert p["foo"] == "#ff0000"
    assert "bar" in p
```

- [ ] **Step 2: Run tests to confirm failure**

Run: `pytest tests/test_smm_palette.py -v`
Expected: FAIL — `Palette`, `UnknownColorError`, `load_palette` not importable from `smm.pantone`.

- [ ] **Step 3: Create `assets/smm/palette.json`**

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
  "burgundy": "#582b36"
}
```

These hex values match the POC's `HEX` dict exactly — visual byte-equivalence with current renders.

- [ ] **Step 4: Implement `pantone.py`**

`src/smm/pantone.py`:
```python
"""SMM color palette: name → hex lookup with strict validation."""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_PALETTE_PATH = Path("assets/smm/palette.json")


class UnknownColorError(KeyError):
    """Raised when a color name is not in the palette."""


class Palette:
    """Immutable name → hex mapping. Use `load_palette()` to construct."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self._m = dict(mapping)

    def __getitem__(self, name: str) -> str:
        if name not in self._m:
            known = ", ".join(sorted(self._m))
            raise UnknownColorError(
                f"unknown color {name!r}; known colors: {known}"
            )
        return self._m[name]

    def __contains__(self, name: object) -> bool:
        return name in self._m

    def __iter__(self):
        return iter(self._m)

    def __len__(self) -> int:
        return len(self._m)


def load_palette(path: Path | None = None) -> Palette:
    """Load the SMM palette from JSON. Defaults to assets/smm/palette.json."""
    p = Path(path) if path else DEFAULT_PALETTE_PATH
    with p.open() as f:
        return Palette(json.load(f))
```

- [ ] **Step 5: Run tests to confirm pass**

Run: `pytest tests/test_smm_palette.py -v`
Expected: 6 passed.

- [ ] **Step 6: Update `00-architecture.md` to reference `palette.json`**

Edit `src/smm/specs/00-architecture.md`. Replace each occurrence of `pantone_colors.json` (3 places: brief schema description, "Three load-bearing decisions" item 3, sub-spec list) with `palette.json`, and add a one-line note at the top of "Brief schema" section:

> Color validation uses `assets/smm/palette.json` (the curated SMM palette, ~12 colors). The broader `assets/smm/pantone_colors.json` is the gallery used only by the standalone card generator.

Likewise update `src/smm/specs/01-script-to-brief.md` to refer to `palette.json` for the canonical color list, and `src/smm/specs/04-pantone-cards.md` similarly.

- [ ] **Step 7: Commit**

```bash
git add assets/smm/palette.json src/smm/pantone.py tests/test_smm_palette.py \
        src/smm/specs/00-architecture.md src/smm/specs/01-script-to-brief.md \
        src/smm/specs/04-pantone-cards.md
git commit -m "feat(smm): palette.json + Palette/UnknownColorError"
```

---

## Task 3: SRT parsing (`heygen/srt.py`)

**Files:**
- Create: `src/smm/heygen/srt.py`
- Test: `tests/test_smm_srt.py`
- Test fixture: `tests/fixtures/smm/full_sample.srt`

The compositor needs SRT cues to resolve `cue_range` → seconds. The HeyGen client (sub-spec 02) will produce SRT files later; the parser is a pure utility usable now.

- [ ] **Step 1: Copy fixture SRT**

Copy `assets/full_sample_text.srt` to `tests/fixtures/smm/full_sample.srt` so tests are hermetic.

```bash
mkdir -p tests/fixtures/smm
cp assets/full_sample_text.srt tests/fixtures/smm/full_sample.srt
```

- [ ] **Step 2: Write the failing tests**

`tests/test_smm_srt.py`:
```python
from pathlib import Path

import pytest

from smm.heygen.srt import (
    SrtCue, parse_srt, cue_range_to_seconds, parse_timestamp,
    SrtParseError,
)

FIXTURE = Path(__file__).parent / "fixtures" / "smm" / "full_sample.srt"


def test_parse_timestamp():
    assert parse_timestamp("00:00:00,000") == 0.0
    assert parse_timestamp("00:00:04,356") == 4.356
    assert parse_timestamp("00:01:30,500") == 90.5


def test_parse_srt_returns_list_of_cues():
    cues = parse_srt(FIXTURE)
    assert len(cues) >= 6
    assert all(isinstance(c, SrtCue) for c in cues)


def test_parse_srt_first_cue_fields():
    cues = parse_srt(FIXTURE)
    c = cues[0]
    assert c.index == 1
    assert c.start_s == 0.0
    assert c.end_s == 4.356
    assert "Red" in c.text
    assert "black" in c.text


def test_parse_srt_indices_are_sequential():
    cues = parse_srt(FIXTURE)
    for i, c in enumerate(cues, start=1):
        assert c.index == i


def test_cue_range_to_seconds_single_cue():
    cues = parse_srt(FIXTURE)
    s, e = cue_range_to_seconds([1, 1], cues)
    assert s == 0.0
    assert e == 4.356


def test_cue_range_to_seconds_span():
    cues = parse_srt(FIXTURE)
    s, e = cue_range_to_seconds([1, 3], cues)
    assert s == 0.0
    assert e == cues[2].end_s


def test_cue_range_invalid_index_raises():
    cues = parse_srt(FIXTURE)
    with pytest.raises(IndexError):
        cue_range_to_seconds([0, 1], cues)
    with pytest.raises(IndexError):
        cue_range_to_seconds([1, 999], cues)


def test_cue_range_inverted_raises():
    cues = parse_srt(FIXTURE)
    with pytest.raises(ValueError):
        cue_range_to_seconds([3, 1], cues)


def test_parse_srt_malformed_raises(tmp_path):
    bad = tmp_path / "bad.srt"
    bad.write_text("not an srt file")
    with pytest.raises(SrtParseError):
        parse_srt(bad)
```

- [ ] **Step 3: Run tests to confirm failure**

Run: `pytest tests/test_smm_srt.py -v`
Expected: FAIL with import errors.

- [ ] **Step 4: Implement `srt.py`**

`src/smm/heygen/srt.py`:
```python
"""SRT subtitle parser used by the compositor and HeyGen client.

Cue indices are 1-based to match SRT convention. `cue_range` in the Brief
is `[start_idx, end_idx]` inclusive.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SrtCue:
    index: int
    start_s: float
    end_s: float
    text: str


class SrtParseError(ValueError):
    """Raised when an SRT file cannot be parsed."""


_TS_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3})$")
_RANGE_RE = re.compile(
    r"^(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})\s*$"
)


def parse_timestamp(s: str) -> float:
    """`HH:MM:SS,mmm` → seconds."""
    m = _TS_RE.match(s.strip())
    if not m:
        raise SrtParseError(f"bad timestamp: {s!r}")
    h, mm, ss, ms = (int(x) for x in m.groups())
    return h * 3600 + mm * 60 + ss + ms / 1000.0


def parse_srt(path: Path) -> list[SrtCue]:
    """Parse a UTF-8 SRT file into a list of SrtCue, in source order."""
    text = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    if not blocks:
        raise SrtParseError(f"empty SRT: {path}")
    cues: list[SrtCue] = []
    for b in blocks:
        lines = b.split("\n")
        if len(lines) < 3:
            raise SrtParseError(f"malformed SRT block: {b!r}")
        try:
            idx = int(lines[0].strip())
        except ValueError as e:
            raise SrtParseError(f"bad cue index in {b!r}: {e}") from e
        rng = _RANGE_RE.match(lines[1])
        if not rng:
            raise SrtParseError(f"bad time range in cue {idx}: {lines[1]!r}")
        s = parse_timestamp(rng.group(1))
        e = parse_timestamp(rng.group(2))
        body = "\n".join(lines[2:]).strip()
        cues.append(SrtCue(index=idx, start_s=s, end_s=e, text=body))
    return cues


def cue_range_to_seconds(
    cue_range: list[int] | tuple[int, int],
    cues: list[SrtCue],
) -> tuple[float, float]:
    """`[start_idx, end_idx]` (1-based, inclusive) → (t0, t1) seconds."""
    if len(cue_range) != 2:
        raise ValueError(f"cue_range must be [start, end]; got {cue_range!r}")
    a, b = cue_range
    if a > b:
        raise ValueError(f"cue_range start ({a}) > end ({b})")
    if a < 1 or b > len(cues):
        raise IndexError(
            f"cue_range {cue_range} outside [1, {len(cues)}]"
        )
    return cues[a - 1].start_s, cues[b - 1].end_s
```

- [ ] **Step 5: Run tests to confirm pass**

Run: `pytest tests/test_smm_srt.py -v`
Expected: 9 passed.

- [ ] **Step 6: Commit**

```bash
git add src/smm/heygen/srt.py tests/test_smm_srt.py tests/fixtures/smm/full_sample.srt
git commit -m "feat(smm): SRT parser + cue_range_to_seconds"
```

---

## Task 4: Brief schema (`brief.py`)

**Files:**
- Modify: `src/smm/brief.py` (replace placeholder)
- Test: `tests/test_smm_brief.py`
- Test fixture: `tests/fixtures/smm/sample_brief.yaml`

- [ ] **Step 1: Write the fixture brief**

`tests/fixtures/smm/sample_brief.yaml`:
```yaml
schema_version: 1

source:
  script: |
    Red with black feels bold, but with cream, it feels elegant.
    Pink with white feels soft, but with navy, it feels refined.
  heygen:
    avatar_id: "stub-avatar"
    voice_id: "stub-voice"
    aspect_ratio: "9:16"
  artifacts:
    video_path: "assets/full_sample.mp4"
    srt_path: "assets/full_sample_text.srt"
    duration_s: 33.802

segments:
  - cue_range: [1, 1]
    base: red
    halves:
      - { contrast: black, adj: bold }
      - { contrast: cream, adj: elegant }
  - cue_range: [2, 2]
    base: pink
    halves:
      - { contrast: white, adj: soft }
      - { contrast: navy, adj: refined }

compositor:
  model_row: { slot_w: 360, slot_h: 540, overlap: 0.28, y_offset: 20 }
  transitions: { default: alpha_fade, segment_boundary: alpha_fade }
  sfx: { enabled: false, volume_db: -10 }
```

(Two segments, model row sized to match POC defaults so the smoke render is byte-equivalent. Bigger model row + fancier transitions are tunables, not bootstrap features.)

- [ ] **Step 2: Write the failing brief tests**

`tests/test_smm_brief.py`:
```python
from pathlib import Path

import pytest

from smm.brief import (
    Brief, Segment, Half, Source, HeygenConfig, SourceArtifacts,
    CompositorConfig, ModelRowConfig, TransitionsConfig, SfxConfig,
    Outro, BriefValidationError, load_brief, save_brief, validate_brief,
)
from smm.pantone import load_palette
from smm.heygen.srt import parse_srt

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm"


def test_load_brief_returns_brief():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    assert isinstance(b, Brief)
    assert b.schema_version == 1
    assert len(b.segments) == 2
    assert b.segments[0].base == "red"
    assert b.segments[0].halves[0].contrast == "black"
    assert b.segments[0].halves[0].adj == "bold"


def test_brief_dataclasses_strict():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    assert isinstance(b.source, Source)
    assert isinstance(b.source.heygen, HeygenConfig)
    assert isinstance(b.source.artifacts, SourceArtifacts)
    assert isinstance(b.segments[0], Segment)
    assert isinstance(b.segments[0].halves[0], Half)
    assert isinstance(b.compositor, CompositorConfig)


def test_save_and_reload_roundtrip(tmp_path):
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    out = tmp_path / "round.yaml"
    save_brief(b, out)
    b2 = load_brief(out)
    assert b == b2


def test_validate_brief_happy_path():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    validate_brief(b, palette=palette, srt_cues=cues)  # no raise


def test_validate_brief_unknown_base_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].base = "chartreuse"
    with pytest.raises(BriefValidationError) as exc:
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
    assert "chartreuse" in str(exc.value)


def test_validate_brief_unknown_contrast_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].halves[0].contrast = "chartreuse"
    with pytest.raises(BriefValidationError):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_cue_range_out_of_bounds_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].cue_range = [1, 999]
    with pytest.raises(BriefValidationError) as exc:
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
    assert "999" in str(exc.value) or "out" in str(exc.value).lower()


def test_validate_brief_overlapping_segments_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[1].cue_range = [1, 2]   # overlaps segment 0
    with pytest.raises(BriefValidationError) as exc:
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
    assert "overlap" in str(exc.value).lower()


def test_validate_brief_halves_length_must_be_two_in_v1():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].halves = [b.segments[0].halves[0]]  # only one half
    with pytest.raises(BriefValidationError) as exc:
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
    assert "halves" in str(exc.value).lower()


def test_brief_with_outro_loads():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    # default fixture has no outro
    assert b.outro is None
```

- [ ] **Step 3: Run tests to confirm failure**

Run: `pytest tests/test_smm_brief.py -v`
Expected: FAIL — none of the names exist yet.

- [ ] **Step 4: Implement `brief.py`**

`src/smm/brief.py`:
```python
"""Brief schema: dataclasses + YAML load/save + strict validation.

The Brief is the contract between the LLM/extraction half of the pipeline
and the deterministic rendering half. See src/smm/specs/00-architecture.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Optional

import yaml

from smm.heygen.srt import SrtCue
from smm.pantone import Palette


@dataclass
class HeygenConfig:
    avatar_id: str
    voice_id: str
    aspect_ratio: str = "9:16"


@dataclass
class SourceArtifacts:
    video_path: str
    srt_path: str
    duration_s: float


@dataclass
class Source:
    script: str
    heygen: HeygenConfig
    artifacts: SourceArtifacts


@dataclass
class TrimConfig:
    applied: bool = False
    silence_threshold_db: float = -30.0
    silence_min_s: float = 0.4
    removed_total_s: float = 0.0
    trimmed_video_path: Optional[str] = None
    retimed_srt_path: Optional[str] = None


@dataclass
class Half:
    contrast: str
    adj: str


@dataclass
class Segment:
    cue_range: list[int]      # [start_idx, end_idx], 1-based, inclusive
    base: str
    halves: list[Half]


@dataclass
class Outro:
    cue_range: list[int]
    text: str


@dataclass
class ModelRowConfig:
    slot_w: int = 360
    slot_h: int = 540
    overlap: float = 0.28
    y_offset: int = 20


@dataclass
class TransitionsConfig:
    default: str = "alpha_fade"
    segment_boundary: str = "alpha_fade"


@dataclass
class SfxConfig:
    enabled: bool = False
    volume_db: float = -10.0


@dataclass
class CompositorConfig:
    model_row: ModelRowConfig = field(default_factory=ModelRowConfig)
    transitions: TransitionsConfig = field(default_factory=TransitionsConfig)
    sfx: SfxConfig = field(default_factory=SfxConfig)


@dataclass
class Brief:
    schema_version: int
    source: Source
    segments: list[Segment]
    compositor: CompositorConfig = field(default_factory=CompositorConfig)
    trim: Optional[TrimConfig] = None
    outro: Optional[Outro] = None


class BriefValidationError(ValueError):
    """Raised when a Brief fails validation against palette/cues/schema."""


def _half_from_dict(d: dict) -> Half:
    return Half(contrast=d["contrast"], adj=d["adj"])


def _segment_from_dict(d: dict) -> Segment:
    return Segment(
        cue_range=list(d["cue_range"]),
        base=d["base"],
        halves=[_half_from_dict(h) for h in d.get("halves", [])],
    )


def _brief_from_dict(d: dict) -> Brief:
    src_d = d["source"]
    source = Source(
        script=src_d["script"],
        heygen=HeygenConfig(**src_d["heygen"]),
        artifacts=SourceArtifacts(**src_d["artifacts"]),
    )
    comp_d = d.get("compositor", {})
    compositor = CompositorConfig(
        model_row=ModelRowConfig(**comp_d.get("model_row", {})),
        transitions=TransitionsConfig(**comp_d.get("transitions", {})),
        sfx=SfxConfig(**comp_d.get("sfx", {})),
    )
    trim = TrimConfig(**d["trim"]) if d.get("trim") else None
    outro_d = d.get("outro")
    outro = Outro(cue_range=list(outro_d["cue_range"]), text=outro_d["text"]) \
        if outro_d else None
    return Brief(
        schema_version=int(d["schema_version"]),
        source=source,
        segments=[_segment_from_dict(s) for s in d["segments"]],
        compositor=compositor,
        trim=trim,
        outro=outro,
    )


def load_brief(path: Path | str) -> Brief:
    with Path(path).open() as f:
        return _brief_from_dict(yaml.safe_load(f))


def save_brief(brief: Brief, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        yaml.safe_dump(asdict(brief), f, sort_keys=False)
    return p


def validate_brief(
    brief: Brief,
    *,
    palette: Palette,
    srt_cues: list[SrtCue],
) -> None:
    """Strict validation. Raises BriefValidationError on any issue."""
    if brief.schema_version != 1:
        raise BriefValidationError(
            f"unsupported schema_version: {brief.schema_version}"
        )

    if not brief.segments:
        raise BriefValidationError("brief has no segments")

    n_cues = len(srt_cues)

    # Per-segment validation
    for i, seg in enumerate(brief.segments):
        if seg.base not in palette:
            raise BriefValidationError(
                f"segment {i}: base color {seg.base!r} not in palette"
            )
        if len(seg.halves) != 2:
            raise BriefValidationError(
                f"segment {i}: halves must be length 2 in v1; got {len(seg.halves)}"
            )
        for j, h in enumerate(seg.halves):
            if h.contrast not in palette:
                raise BriefValidationError(
                    f"segment {i} half {j}: contrast {h.contrast!r} not in palette"
                )
        if len(seg.cue_range) != 2:
            raise BriefValidationError(
                f"segment {i}: cue_range must be [start, end]; got {seg.cue_range!r}"
            )
        a, b = seg.cue_range
        if a < 1 or b > n_cues or a > b:
            raise BriefValidationError(
                f"segment {i}: cue_range {seg.cue_range} out of bounds "
                f"or inverted (n_cues={n_cues})"
            )

    # Cross-segment: no overlap, ordering monotonic
    prev_end = 0
    for i, seg in enumerate(brief.segments):
        a, b = seg.cue_range
        if a <= prev_end:
            raise BriefValidationError(
                f"segment {i}: cue_range {seg.cue_range} overlaps previous "
                f"(previous ended at {prev_end})"
            )
        prev_end = b

    # Outro (if present)
    if brief.outro is not None:
        if len(brief.outro.cue_range) != 2:
            raise BriefValidationError(
                f"outro: cue_range must be [start, end]; got {brief.outro.cue_range!r}"
            )
        a, b = brief.outro.cue_range
        if a < 1 or b > n_cues or a > b or a <= prev_end:
            raise BriefValidationError(
                f"outro: cue_range {brief.outro.cue_range} out of bounds, "
                f"inverted, or overlaps last segment (ends at {prev_end})"
            )
```

- [ ] **Step 5: Run tests to confirm pass**

Run: `pytest tests/test_smm_brief.py -v`
Expected: 9 passed.

- [ ] **Step 6: Commit**

```bash
git add src/smm/brief.py tests/test_smm_brief.py tests/fixtures/smm/sample_brief.yaml
git commit -m "feat(smm): Brief schema + load/save/validate"
```

---

## Task 5: Pantone card port (`overlays/pantone_card.py`)

**Files:**
- Create: `src/smm/overlays/pantone_card.py`
- Test: `tests/test_smm_pantone_card.py`

**Background:** This task ports the standalone `scripts/generate_pantone_card.py`'s `render_card()` into the package, plus adds `render_segment_back_overlay()` (the two-card-on-canvas helper that the POC's `card_overlay()` does today). It does NOT re-render the existing `assets/smm/combo_cards/card_*.png` files — those are pre-rendered from the standalone script and the bootstrap reuses them as-is for the smoke render in Task 10.

`render_segment_back_overlay()` exists for forward compat (the orchestrator may want to render cards on demand later); it's tested but not yet wired into the compositor.

- [ ] **Step 1: Write failing tests**

`tests/test_smm_pantone_card.py`:
```python
from pathlib import Path

import pytest
from PIL import Image

from smm.overlays.pantone_card import render_card, render_segment_back_overlay
from smm.pantone import load_palette, UnknownColorError


def test_render_card_returns_rgb_image():
    img = render_card("#d01c1f", "Red", size=(540, 675))
    assert img.size == (540, 675)
    assert img.mode == "RGB"


def test_render_card_with_code():
    img = render_card("#d01c1f", "Red", code="18-1664 TPX", size=(540, 675))
    assert img.size == (540, 675)


def test_render_card_invalid_hex_raises():
    with pytest.raises(ValueError):
        render_card("#xyz", "Bad", size=(540, 675))
    with pytest.raises(ValueError):
        render_card("#fff", "ShortHex", size=(540, 675))  # 3-char hex not supported


def test_render_segment_back_overlay_canvas_and_alpha(tmp_path):
    palette = load_palette()
    img = render_segment_back_overlay(
        base="red", contrast="black", palette=palette,
        canvas_size=(1080, 1920),
    )
    assert img.size == (1080, 1920)
    assert img.mode == "RGBA"
    # Has at least some non-transparent pixels (the cards are on the canvas)
    alpha = img.split()[-1]
    assert alpha.getextrema()[1] > 0


def test_render_segment_back_overlay_unknown_color_raises():
    palette = load_palette()
    with pytest.raises(UnknownColorError):
        render_segment_back_overlay(
            base="chartreuse", contrast="black", palette=palette,
            canvas_size=(1080, 1920),
        )


def test_render_segment_back_overlay_writes_png(tmp_path):
    palette = load_palette()
    img = render_segment_back_overlay(
        base="red", contrast="black", palette=palette,
        canvas_size=(1080, 1920),
    )
    out = tmp_path / "back.png"
    img.save(out)
    assert out.exists()
    reloaded = Image.open(out)
    assert reloaded.size == (1080, 1920)
    assert reloaded.mode == "RGBA"
```

- [ ] **Step 2: Run tests to confirm failure**

Run: `pytest tests/test_smm_pantone_card.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `pantone_card.py`**

`src/smm/overlays/pantone_card.py`:
```python
"""Pantone-style color card renderer + segment back overlay.

`render_card` is ported from scripts/generate_pantone_card.py (visual design
preserved). `render_segment_back_overlay` produces the two-card-on-canvas
back layer used by the compositor.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from smm.pantone import Palette

FONT_BOLD_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/SFNS.ttf",
]
FONT_REGULAR_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/SFNS.ttf",
]

CARDS_DIR = Path("assets/smm/combo_cards")


def _parse_hex(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"hex must be 6 chars, got: {s!r}")
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError as e:
        raise ValueError(f"hex contains non-hex chars: {s!r}") from e


def _pick_font(candidates: list[str], size: int, bold_idx: int = 0):
    for path in candidates:
        try:
            if path.endswith(".ttc"):
                return ImageFont.truetype(path, size, index=bold_idx)
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def render_card(
    hex_color: str,
    label: str,
    code: str | None = None,
    size: tuple[int, int] = (1080, 1350),
) -> Image.Image:
    """Render a single Pantone-style card. Visual design matches the POC."""
    W, H = size
    rgb = _parse_hex(hex_color)

    canvas = Image.new("RGB", (W, H), (245, 245, 244))
    margin = int(min(W, H) * 0.04)
    card_w = W - margin * 2
    card_h = H - margin * 2
    color_h = int(card_h * 0.78)
    footer_h = card_h - color_h

    shadow = Image.new("RGBA", (card_w + 24, card_h + 24), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rectangle([(12, 12), (card_w + 12, card_h + 12)], fill=(0, 0, 0, 38))
    shadow = shadow.filter(ImageFilter.GaussianBlur(8))
    canvas.paste(shadow, (margin - 12, margin - 12), shadow)

    canvas.paste(Image.new("RGB", (card_w, color_h), rgb), (margin, margin))
    canvas.paste(Image.new("RGB", (card_w, footer_h), (255, 255, 255)),
                 (margin, margin + color_h))

    draw = ImageDraw.Draw(canvas)
    sz_brand = max(int(footer_h * 0.13), 24)
    sz_label = max(int(footer_h * 0.30), 36)
    sz_meta = max(int(footer_h * 0.13), 22)

    f_brand = _pick_font(FONT_BOLD_CANDIDATES, sz_brand, bold_idx=1)
    f_label = _pick_font(FONT_BOLD_CANDIDATES, sz_label, bold_idx=1)
    f_meta = _pick_font(FONT_REGULAR_CANDIDATES, sz_meta, bold_idx=0)

    pad_x = int(card_w * 0.06)
    pad_y_top = int(footer_h * 0.18)
    fy = margin + color_h + pad_y_top
    draw.text((margin + pad_x, fy), "PANTONE®", fill=(0, 0, 0), font=f_brand)
    fy_label = fy + sz_brand + int(footer_h * 0.10)
    draw.text((margin + pad_x, fy_label), label, fill=(0, 0, 0), font=f_label)
    fy_meta = fy_label + sz_label + int(footer_h * 0.06)
    meta_text = f"{code} · {hex_color.upper()}" if code else hex_color.upper()
    draw.text((margin + pad_x, fy_meta), meta_text, fill=(70, 70, 70), font=f_meta)
    return canvas


def _alpha_paste(base: Image.Image, top: Image.Image, xy: tuple[int, int]) -> None:
    base.paste(top, xy, top if top.mode == "RGBA" else None)


def render_segment_back_overlay(
    *,
    base: str,
    contrast: str,
    palette: Palette,
    canvas_size: tuple[int, int] = (1080, 1920),
    cards_dir: Path = CARDS_DIR,
    card_size: tuple[int, int] = (380, 530),
) -> Image.Image:
    """Two cards (base left + slight CCW rotation, contrast right + slight CW)
    on a transparent canvas. Validates colors against the palette.

    Reads pre-rendered `card_<name>.png` from cards_dir; if missing, falls
    back to render_card() inline (slower but always works).
    """
    # Validate against palette (raises UnknownColorError on miss)
    base_hex = palette[base]
    contrast_hex = palette[contrast]

    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    card_w, card_h = card_size
    pad_top = 80

    def _load_or_render(name: str, hex_color: str) -> Image.Image:
        p = cards_dir / f"card_{name}.png"
        if p.exists():
            return Image.open(p).convert("RGBA").resize((card_w, card_h), Image.LANCZOS)
        # fallback: render inline
        rendered = render_card(hex_color, name.title(), size=(card_w, card_h))
        return rendered.convert("RGBA")

    base_img = _load_or_render(base, base_hex)
    base_rot = base_img.rotate(-3, resample=Image.BICUBIC, expand=True)
    _alpha_paste(canvas, base_rot,
                 ((W // 2) - card_w - 60 - (base_rot.size[0] - card_w) // 2,
                  pad_top - (base_rot.size[1] - card_h) // 2))

    c_img = _load_or_render(contrast, contrast_hex)
    c_rot = c_img.rotate(4, resample=Image.BICUBIC, expand=True)
    _alpha_paste(canvas, c_rot,
                 ((W // 2) + 60 - (c_rot.size[0] - card_w) // 2,
                  pad_top - (c_rot.size[1] - card_h) // 2))
    return canvas
```

- [ ] **Step 4: Run tests to confirm pass**

Run: `pytest tests/test_smm_pantone_card.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/overlays/pantone_card.py tests/test_smm_pantone_card.py
git commit -m "feat(smm): port Pantone card renderer + segment back overlay"
```

---

## Task 6: State PNG generators (`overlays/compose_state.py`)

**Files:**
- Create: `src/smm/overlays/compose_state.py`
- Test: `tests/test_smm_compose_state.py`

This task ports `render_caption`, `render_cta`, `models_row_overlap`, and the per-state `render_overlays` logic from the POC into a pure-function module. State specs come from a `Brief` (Task 8 wires them in); this module just renders one state's back/front PNG given a `StateSpec` dict.

- [ ] **Step 1: Write failing tests**

`tests/test_smm_compose_state.py`:
```python
from pathlib import Path

import pytest
from PIL import Image

from smm.overlays.compose_state import (
    StateSpec, render_caption, render_cta, render_models_row,
    render_back_state, render_front_state, compute_model_row_step,
)
from smm.pantone import load_palette


def test_render_caption_alpha_image():
    img = render_caption(base="red", contrast="black", adj="bold",
                         canvas_w=1080, palette=load_palette())
    assert img.mode == "RGBA"
    assert img.size[0] == 1080


def test_render_cta_alpha_image():
    img = render_cta(canvas_w=1080)
    assert img.mode == "RGBA"
    assert img.size[0] == 1080


def test_compute_model_row_step():
    # 4 cutouts of 360 wide with 28% overlap → step=259, total_w=1137
    step, total_w = compute_model_row_step(slot_w=360, n=4, overlap=0.28)
    assert step == 259
    assert total_w == 259 * 3 + 360


def test_render_models_row_zero_models():
    img = render_models_row([], canvas_size=(1080, 1920),
                            slot_w=360, slot_h=540, overlap=0.28, y_offset=20)
    assert img.size == (1080, 1920)
    assert img.mode == "RGBA"


def test_render_models_row_with_cutouts(tmp_path):
    # Create two dummy RGBA cutout PNGs
    cuts = []
    for i in range(2):
        p = tmp_path / f"c{i}.png"
        Image.new("RGBA", (200, 400), (i * 100, 0, 0, 255)).save(p)
        cuts.append(p)
    img = render_models_row(cuts, canvas_size=(1080, 1920),
                            slot_w=360, slot_h=540, overlap=0.28, y_offset=20)
    assert img.size == (1080, 1920)
    # Has visible content
    assert img.split()[-1].getextrema()[1] > 0


def test_render_back_state_segment(tmp_path):
    spec = StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                     base="red", contrast="black", adj="bold")
    img = render_back_state(spec, palette=load_palette(),
                            canvas_size=(1080, 1920))
    assert img.mode == "RGBA"
    assert img.size == (1080, 1920)


def test_render_back_state_outro_is_transparent():
    spec = StateSpec(kind="outro", start_s=27.0, end_s=33.0,
                     base=None, contrast=None, adj=None)
    img = render_back_state(spec, palette=load_palette(),
                            canvas_size=(1080, 1920))
    # All transparent
    assert img.split()[-1].getextrema() == (0, 0)


def test_render_front_state_outro_has_cta():
    spec = StateSpec(kind="outro", start_s=27.0, end_s=33.0,
                     base=None, contrast=None, adj=None)
    img = render_front_state(spec, cutouts=[], palette=load_palette(),
                             canvas_size=(1080, 1920),
                             slot_w=360, slot_h=540, overlap=0.28, y_offset=20)
    # CTA exists → non-transparent pixels exist
    assert img.split()[-1].getextrema()[1] > 0
```

- [ ] **Step 2: Run tests to confirm failure**

Run: `pytest tests/test_smm_compose_state.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `compose_state.py`**

`src/smm/overlays/compose_state.py`:
```python
"""Per-state back/front overlay PNG generators.

A `StateSpec` describes one timeline slot (a half of a segment, or the
outro). `render_back_state` and `render_front_state` produce the two RGBA
overlays the compositor needs for that slot.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from smm.overlays.pantone_card import (
    FONT_BOLD_CANDIDATES, _pick_font, _parse_hex, _alpha_paste,
    render_segment_back_overlay,
)
from smm.pantone import Palette


@dataclass
class StateSpec:
    kind: str                    # "halfA" | "halfB" | "outro"
    start_s: float
    end_s: float
    base: Optional[str]
    contrast: Optional[str]
    adj: Optional[str]


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    return _pick_font(FONT_BOLD_CANDIDATES, size, bold_idx=1 if bold else 0)


def render_caption(
    *, base: str, contrast: str, adj: str,
    canvas_w: int, palette: Palette,
) -> Image.Image:
    """Pill `{BASE} + {CONTRAST}` over `feels {adj}` on a transparent strip."""
    canvas = Image.new("RGBA", (canvas_w, 280), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    pill_text = f"{base.upper()} + {contrast.upper()}"
    fpill = _font(64)
    bbox = draw.textbbox((0, 0), pill_text, font=fpill)
    pad_x, pad_y = 32, 14
    pw = bbox[2] - bbox[0] + pad_x * 2
    ph = bbox[3] - bbox[1] + pad_y * 2
    px = (canvas_w - pw) // 2
    py = 0
    pill_rgb = _parse_hex(palette[base])
    text_color = (255, 255, 255) if sum(pill_rgb) / 3 < 128 else (15, 15, 15)
    draw.rounded_rectangle((px, py, px + pw, py + ph), radius=18, fill=pill_rgb)
    draw.text((px + pad_x, py + pad_y - bbox[1]), pill_text, font=fpill, fill=text_color)
    feel_text = f"feels {adj}"
    ffeel = _font(80)
    bbox2 = draw.textbbox((0, 0), feel_text, font=ffeel)
    fw = bbox2[2] - bbox2[0]
    fx = (canvas_w - fw) // 2
    fy = py + ph + 20
    draw.text((fx + 3, fy + 3 - bbox2[1]), feel_text, font=ffeel, fill=(0, 0, 0, 180))
    draw.text((fx, fy - bbox2[1]), feel_text, font=ffeel, fill=(255, 255, 255))
    return canvas


def render_cta(*, canvas_w: int) -> Image.Image:
    """Outro CTA: 'FIND YOUR STYLE' + 'COMMENT QUIZ → BIO' pill."""
    canvas = Image.new("RGBA", (canvas_w, 380), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    title = "FIND YOUR STYLE"
    f1 = _font(94)
    bb1 = draw.textbbox((0, 0), title, font=f1)
    tx = (canvas_w - (bb1[2] - bb1[0])) // 2
    draw.text((tx + 3, 5 - bb1[1]), title, font=f1, fill=(0, 0, 0, 200))
    draw.text((tx, 0 - bb1[1]), title, font=f1, fill=(255, 255, 255))
    sub = 'COMMENT  "QUIZ"  →  BIO'
    f2 = _font(72)
    bb2 = draw.textbbox((0, 0), sub, font=f2)
    sw, sh = bb2[2] - bb2[0], bb2[3] - bb2[1]
    sx = (canvas_w - sw) // 2
    sy = 130
    pad = 28
    draw.rounded_rectangle((sx - pad, sy - 10, sx + sw + pad, sy + sh + 24),
                           radius=24, fill=(15, 15, 15, 235))
    draw.text((sx, sy - bb2[1]), sub, font=f2, fill=(255, 255, 255))
    return canvas


def compute_model_row_step(*, slot_w: int, n: int, overlap: float) -> tuple[int, int]:
    """Step (px between adjacent slot left edges) and total row width."""
    step = int(slot_w * (1 - overlap))
    total_w = step * (n - 1) + slot_w if n > 0 else 0
    return step, total_w


def render_models_row(
    cutouts: list[Path],
    *,
    canvas_size: tuple[int, int],
    slot_w: int, slot_h: int, overlap: float, y_offset: int,
) -> Image.Image:
    """Bottom-anchored row of model cutouts with horizontal overlap."""
    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    n = len(cutouts)
    if n == 0:
        return canvas
    step, total_w = compute_model_row_step(slot_w=slot_w, n=n, overlap=overlap)
    x0 = (W - total_w) // 2
    y_top = H - slot_h - y_offset
    for i, p in enumerate(cutouts):
        m = Image.open(p).convert("RGBA")
        m.thumbnail((slot_w, slot_h), Image.LANCZOS)
        x = x0 + i * step + (slot_w - m.size[0]) // 2
        y = y_top + (slot_h - m.size[1])
        _alpha_paste(canvas, m, (x, y))
    return canvas


def render_back_state(
    spec: StateSpec, *,
    palette: Palette,
    canvas_size: tuple[int, int],
    cards_dir: Path | None = None,
) -> Image.Image:
    """Back-layer overlay (Pantone cards) for one state. Outro → fully transparent."""
    if spec.kind == "outro":
        return Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    assert spec.base is not None and spec.contrast is not None
    kwargs: dict = dict(
        base=spec.base, contrast=spec.contrast,
        palette=palette, canvas_size=canvas_size,
    )
    if cards_dir is not None:
        kwargs["cards_dir"] = cards_dir
    return render_segment_back_overlay(**kwargs)


def render_front_state(
    spec: StateSpec, *,
    cutouts: list[Path],
    palette: Palette,
    canvas_size: tuple[int, int],
    slot_w: int, slot_h: int, overlap: float, y_offset: int,
    caption_y: int = 920,
    cta_y: int = 1380,
) -> Image.Image:
    """Front-layer overlay (caption + model row OR CTA for outro)."""
    W, H = canvas_size
    front = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if spec.kind == "outro":
        cta = render_cta(canvas_w=W)
        _alpha_paste(front, cta, ((W - cta.size[0]) // 2, cta_y))
    else:
        assert spec.base and spec.contrast and spec.adj
        cap = render_caption(base=spec.base, contrast=spec.contrast, adj=spec.adj,
                             canvas_w=W, palette=palette)
        _alpha_paste(front, cap, ((W - cap.size[0]) // 2, caption_y))
        mrow = render_models_row(
            cutouts, canvas_size=(W, H),
            slot_w=slot_w, slot_h=slot_h, overlap=overlap, y_offset=y_offset,
        )
        _alpha_paste(front, mrow, (0, 0))
    return front
```

- [ ] **Step 4: Run tests to confirm pass**

Run: `pytest tests/test_smm_compose_state.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/overlays/compose_state.py tests/test_smm_compose_state.py
git commit -m "feat(smm): port state-PNG generators (caption/CTA/models row)"
```

---

## Task 7: RVM speaker matter port (`source_prep/matte.py`)

**Files:**
- Create: `src/smm/source_prep/matte.py`
- Test: `tests/test_smm_matte.py` (smoke test, gated)

**Background:** Port `ensure_matted_mov` from the POC. This is the only stage that uses PyTorch + RVM via `torch.hub`. Extract the pure logic into a function with explicit input/output paths, then add a thin smoke test gated by an environment variable so CI doesn't hit `torch.hub.load` on every run.

- [ ] **Step 1: Write the smoke test**

`tests/test_smm_matte.py`:
```python
import os
from pathlib import Path

import pytest

from smm.source_prep.matte import matte_speaker, MatteError


@pytest.mark.skipif(
    os.environ.get("RUN_RVM") != "1",
    reason="set RUN_RVM=1 to run RVM smoke test (downloads torch.hub model)",
)
def test_matte_speaker_smoke(tmp_path):
    src = Path("assets/full_sample.mp4")
    if not src.exists():
        pytest.skip(f"{src} missing — cannot smoke test matter")
    out = tmp_path / "matted.mov"
    matte_speaker(src=src, out=out, force=True)
    assert out.exists()
    assert out.stat().st_size > 1_000_000   # non-trivial output


def test_matte_speaker_skips_when_cached(tmp_path):
    """If out exists and force=False, returns immediately without touching torch."""
    out = tmp_path / "fake_matted.mov"
    out.write_bytes(b"x" * 100)
    # Should not raise even though no source / no torch — cache hit short-circuits.
    matte_speaker(src=Path("/nonexistent.mp4"), out=out, force=False)
    assert out.read_bytes() == b"x" * 100


def test_matte_speaker_missing_source_raises(tmp_path):
    out = tmp_path / "missing.mov"
    with pytest.raises(MatteError):
        matte_speaker(src=Path("/nonexistent.mp4"), out=out, force=True)
```

- [ ] **Step 2: Run tests to confirm failure**

Run: `pytest tests/test_smm_matte.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `matte.py`**

`src/smm/source_prep/matte.py`:
```python
"""RVM-based speaker matter. Produces a ProRes 4444 MOV with alpha.

Lifts the matte logic from scripts/build_color_combos_ffmpeg.py
(`ensure_matted_mov`). Pure function: takes input + output paths, runs RVM
on the GPU/MPS/CPU available, encodes via ffmpeg subprocess.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np


class MatteError(RuntimeError):
    """Raised on RVM/ffmpeg failures during matting."""


def _pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def matte_speaker(
    *,
    src: Path,
    out: Path,
    force: bool = False,
    fps: int = 25,
    width: int = 1080,
    height: int = 1920,
    downsample: float = 0.25,
) -> Path:
    """Generate a matted MOV with alpha. Cached at `out`; pass force=True to rebuild."""
    out = Path(out)
    if out.exists() and not force:
        return out

    src = Path(src)
    if not src.exists():
        raise MatteError(f"source video missing: {src}")

    import torch  # imported here so cache-hit path doesn't require torch

    device = _pick_device()
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        model = (
            torch.hub.load("PeterL1n/RobustVideoMatting", "mobilenetv3", trust_repo=True)
            .to(device)
            .eval()
        )
    except Exception as e:
        raise MatteError(f"failed to load RVM model: {e}") from e

    src_proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", str(src),
         "-r", str(fps), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=10**8,
    )
    enc_proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}", "-r", str(fps),
         "-i", "-",
         "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le",
         "-vendor", "ap10", str(out)],
        stdin=subprocess.PIPE,
    )

    fbytes = width * height * 3
    rec = [None] * 4
    t0 = time.time()
    i = 0
    try:
        with torch.no_grad():
            while True:
                sb = src_proc.stdout.read(fbytes)
                if len(sb) < fbytes:
                    break
                arr = np.frombuffer(sb, dtype=np.uint8).reshape(height, width, 3).copy()
                src_t = (
                    torch.from_numpy(arr).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255
                )
                fgr, pha, *rec = model(src_t, *rec, downsample)
                fgr_np = (fgr.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
                pha_np = (pha.squeeze().clamp(0, 1) * 255).byte().cpu().numpy()
                rgba = np.dstack([fgr_np, pha_np])
                enc_proc.stdin.write(rgba.tobytes())
                i += 1
        enc_proc.stdin.close()
        enc_proc.wait()
        src_proc.wait()
    except Exception as e:
        enc_proc.kill()
        src_proc.kill()
        raise MatteError(f"matting failed at frame {i}: {e}") from e

    if not out.exists() or out.stat().st_size == 0:
        raise MatteError(f"matter produced empty output: {out}")

    return out
```

- [ ] **Step 4: Run tests to confirm pass**

Run: `pytest tests/test_smm_matte.py -v`
Expected: 2 passed (cache + missing-source); RVM smoke skipped unless `RUN_RVM=1`.

- [ ] **Step 5: Commit**

```bash
git add src/smm/source_prep/matte.py tests/test_smm_matte.py
git commit -m "feat(smm): port RVM speaker matter"
```

---

## Task 8: Compositor port (Brief-driven)

**Files:**
- Create: `src/smm/compositor/ffmpeg_graph.py`
- Test: `tests/test_smm_compositor_graph.py`
- Test fixture: `tests/fixtures/smm/expected_filter_complex.txt`

**Background:** The biggest task. Replaces `build_and_run_compositor` from the POC, with state specs derived from the Brief instead of hardcoded `SEGMENTS`. Splits into:
- `brief_to_state_specs(brief, srt_cues)` — pure: Brief → list of `StateSpec`s.
- `build_filter_complex(state_specs, transition_s)` — pure: list of states → ffmpeg filter_complex string. Snapshot-tested.
- `compose(brief, ...)` — runs ffmpeg with overlay PNG inputs.

- [ ] **Step 1: Write failing tests**

`tests/test_smm_compositor_graph.py`:
```python
from pathlib import Path

import pytest

from smm.brief import load_brief
from smm.compositor.ffmpeg_graph import (
    build_filter_complex, brief_to_state_specs,
)
from smm.heygen.srt import parse_srt
from smm.overlays.compose_state import StateSpec

FIX = Path(__file__).parent / "fixtures" / "smm"


def test_brief_to_state_specs_two_segments():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    # 2 segments × 2 halves each = 4 states (no outro in fixture)
    assert len(specs) == 4
    assert specs[0].kind == "halfA"
    assert specs[1].kind == "halfB"
    assert specs[0].base == "red"
    assert specs[0].contrast == "black"
    assert specs[1].contrast == "cream"
    # half boundaries at midpoint of cue range
    s0 = specs[0]
    s1 = specs[1]
    assert s0.start_s == cues[0].start_s
    assert s0.end_s == (cues[0].start_s + cues[0].end_s) / 2
    assert s1.start_s == s0.end_s
    assert s1.end_s == cues[0].end_s


def test_brief_to_state_specs_with_outro_appends_outro_state(tmp_path):
    src = (FIX / "sample_brief.yaml").read_text()
    src += "\noutro:\n  cue_range: [3, 3]\n  text: hi\n"
    p = tmp_path / "with_outro.yaml"
    p.write_text(src)
    brief = load_brief(p)
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    assert specs[-1].kind == "outro"
    assert specs[-1].base is None


def test_build_filter_complex_snapshot():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(specs, transition_s=0.4, blur_sigma=24, fps=25)
    expected = (FIX / "expected_filter_complex.txt").read_text().strip()
    assert out.strip() == expected, (
        "filter_complex changed. If intentional, regenerate "
        "tests/fixtures/smm/expected_filter_complex.txt with the new value."
    )


def test_build_filter_complex_includes_bg_and_speaker():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(specs, transition_s=0.4, blur_sigma=24, fps=25)
    assert "[0:v]gblur=sigma=24" in out
    assert "[1:v]overlay=format=auto[withSpk]" in out


def test_build_filter_complex_state_count_matches():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(specs, transition_s=0.4, blur_sigma=24, fps=25)
    n = len(specs)
    # one back-overlay setpts node per state, one front-overlay setpts node per state
    assert out.count(",setpts=PTS+") == 2 * n
```

- [ ] **Step 2: Run tests to confirm failure**

Run: `pytest tests/test_smm_compositor_graph.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `ffmpeg_graph.py`**

`src/smm/compositor/ffmpeg_graph.py`:
```python
"""Compositor: Brief + matted speaker + overlay PNGs → final reel.

The filter graph is a single ffmpeg `filter_complex` pass. Brief-driven —
state specs come from the Brief's segments + SRT cues, replacing the
hardcoded SEGMENTS in scripts/build_color_combos_ffmpeg.py.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

from smm.brief import Brief
from smm.heygen.srt import SrtCue, cue_range_to_seconds
from smm.overlays.compose_state import StateSpec


def brief_to_state_specs(brief: Brief, srt_cues: list[SrtCue]) -> list[StateSpec]:
    """Brief.segments + SRT cues → flat list of StateSpec (halfA, halfB, ..., outro)."""
    specs: list[StateSpec] = []
    for seg in brief.segments:
        s, e = cue_range_to_seconds(seg.cue_range, srt_cues)
        mid = (s + e) / 2
        specs.append(StateSpec(
            kind="halfA", start_s=s, end_s=mid,
            base=seg.base, contrast=seg.halves[0].contrast,
            adj=seg.halves[0].adj,
        ))
        specs.append(StateSpec(
            kind="halfB", start_s=mid, end_s=e,
            base=seg.base, contrast=seg.halves[1].contrast,
            adj=seg.halves[1].adj,
        ))
    if brief.outro is not None:
        s, e = cue_range_to_seconds(brief.outro.cue_range, srt_cues)
        specs.append(StateSpec(
            kind="outro", start_s=s, end_s=e,
            base=None, contrast=None, adj=None,
        ))
    return specs


def build_filter_complex(
    state_specs: list[StateSpec],
    *,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
) -> str:
    """Pure: state specs → filter_complex string. Snapshot-tested."""
    half = transition_s / 2
    n = len(state_specs)
    filters: list[str] = [
        f"[0:v]gblur=sigma={blur_sigma},fps={fps},format=yuva420p[bg]"
    ]

    def _slot(st: StateSpec) -> tuple[float, float, float]:
        start_vis = max(0.0, st.start_s - half)
        end_vis = st.end_s + half
        return start_vis, end_vis, end_vis - start_vis

    # Back-overlay PNGs: inputs 2..2+N-1
    for i, st in enumerate(state_specs):
        in_idx = 2 + i
        start_vis, _, dur = _slot(st)
        fade_in = "" if st.start_s <= 0.001 else \
            f"fade=t=in:st=0:d={transition_s}:alpha=1,"
        fade_out = f"fade=t=out:st={dur - transition_s:.3f}:d={transition_s}:alpha=1"
        filters.append(
            f"[{in_idx}:v]format=rgba,{fade_in}{fade_out},"
            f"setpts=PTS+{start_vis:.3f}/TB[b{i}]"
        )

    # Front-overlay PNGs: inputs 2+N..2+2N-1
    for i, st in enumerate(state_specs):
        in_idx = 2 + n + i
        start_vis, _, dur = _slot(st)
        fade_in = "" if st.start_s <= 0.001 else \
            f"fade=t=in:st=0:d={transition_s}:alpha=1,"
        fade_out = f"fade=t=out:st={dur - transition_s:.3f}:d={transition_s}:alpha=1"
        filters.append(
            f"[{in_idx}:v]format=rgba,{fade_in}{fade_out},"
            f"setpts=PTS+{start_vis:.3f}/TB[f{i}]"
        )

    # Chain back overlays onto bg
    cur = "bg"
    for i, st in enumerate(state_specs):
        nxt = f"vb{i}"
        en_start, en_end, _ = _slot(st)
        filters.append(
            f"[{cur}][b{i}]overlay="
            f"enable='between(t,{en_start:.3f},{en_end:.3f})':format=auto[{nxt}]"
        )
        cur = nxt

    # Speaker on top of cards
    filters.append(f"[{cur}][1:v]overlay=format=auto[withSpk]")
    cur = "withSpk"

    # Front overlays on top of speaker
    for i, st in enumerate(state_specs):
        nxt = f"vf{i}" if i < n - 1 else "vout"
        en_start, en_end, _ = _slot(st)
        filters.append(
            f"[{cur}][f{i}]overlay="
            f"enable='between(t,{en_start:.3f},{en_end:.3f})':format=auto[{nxt}]"
        )
        cur = nxt

    return ";".join(filters)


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

    `back_overlays[i]` and `front_overlays[i]` correspond to state i in
    `brief_to_state_specs(brief, srt_cues)`.
    """
    state_specs = brief_to_state_specs(brief, srt_cues)
    if len(back_overlays) != len(state_specs) or len(front_overlays) != len(state_specs):
        raise ValueError(
            f"overlay count mismatch: {len(state_specs)} states vs "
            f"{len(back_overlays)} back / {len(front_overlays)} front"
        )

    inputs: list[str] = ["-i", brief.source.artifacts.video_path,
                         "-i", str(matted_speaker)]
    half = transition_s / 2
    for st, p in zip(state_specs, back_overlays):
        dur = (st.end_s + half) - max(0.0, st.start_s - half)
        inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(p)]
    for st, p in zip(state_specs, front_overlays):
        dur = (st.end_s + half) - max(0.0, st.start_s - half)
        inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(p)]

    fc = build_filter_complex(state_specs, transition_s=transition_s,
                              blur_sigma=blur_sigma, fps=fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-stats",
        *inputs,
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "0:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out
```

- [ ] **Step 4: Generate the snapshot fixture**

Use a one-off Python snippet to compute the expected filter_complex string for the fixture brief and write it to `tests/fixtures/smm/expected_filter_complex.txt`:

```bash
python -c "
from pathlib import Path
from smm.brief import load_brief
from smm.heygen.srt import parse_srt
from smm.compositor.ffmpeg_graph import build_filter_complex, brief_to_state_specs

fix = Path('tests/fixtures/smm')
b = load_brief(fix / 'sample_brief.yaml')
cues = parse_srt(fix / 'full_sample.srt')
specs = brief_to_state_specs(b, cues)
fc = build_filter_complex(specs, transition_s=0.4, blur_sigma=24, fps=25)
(fix / 'expected_filter_complex.txt').write_text(fc + '\n')
print(fc)
"
```

Manually inspect the printed string. For the fixture brief (4 states: 2 segments × 2 halves), input numbering is:
- input 0 = `full_sample.mp4`, input 1 = matted MOV
- inputs 2..5 = back overlays b0..b3
- inputs 6..9 = front overlays f0..f3

It should:
- Start with `[0:v]gblur=sigma=24,fps=25,format=yuva420p[bg]`.
- Contain `[2:v]format=rgba,...setpts=PTS+0.000/TB[b0]` (first back overlay, no fade-in since `start_s=0`).
- Contain `[6:v]format=rgba,fade=t=in:...,setpts=PTS+...[f0]` (first front overlay).
- End with `[withSpk][f0]overlay=...[vf0];...;[vf2][f3]overlay=...[vout]`.

If the inspection looks right, the file is the source of truth for the snapshot test.

- [ ] **Step 5: Run tests to confirm pass**

Run: `pytest tests/test_smm_compositor_graph.py -v`
Expected: 5 passed.

- [ ] **Step 6: Commit**

```bash
git add src/smm/compositor/ffmpeg_graph.py tests/test_smm_compositor_graph.py \
        tests/fixtures/smm/expected_filter_complex.txt
git commit -m "feat(smm): port compositor with Brief-driven state specs"
```

---

## Task 9: CLI render command (`cli_render.py`)

**Files:**
- Create: `src/smm/cli_render.py`
- Test: `tests/test_smm_cli.py`

**Background:** The `render` subcommand glues everything together: load brief, validate, ensure speaker matte, render overlay PNGs, run compositor. Stage-resume (skip if artifact exists) is built in.

- [ ] **Step 1: Write failing CLI tests**

`tests/test_smm_cli.py`:
```python
import subprocess
import sys
from pathlib import Path

import pytest


def test_smm_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0
    assert "render" in r.stdout


def test_smm_render_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "render", "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0
    assert "brief" in r.stdout
    assert "--out" in r.stdout or "-o" in r.stdout


def test_smm_render_missing_brief_fails(tmp_path):
    out = tmp_path / "out.mp4"
    r = subprocess.run(
        [sys.executable, "-m", "smm", "render", "/nonexistent.yaml",
         "-o", str(out)],
        capture_output=True, text=True,
    )
    assert r.returncode != 0


def test_render_cmd_validates_brief(monkeypatch, tmp_path):
    """The CLI should call validate_brief; injecting a bad brief fails fast."""
    from smm.cli_render import render_cmd
    from argparse import Namespace

    # Use a brief with an invalid color
    fix = Path("tests/fixtures/smm/sample_brief.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text(fix.read_text().replace("base: red", "base: chartreuse"))

    args = Namespace(
        brief=str(bad), out=str(tmp_path / "out.mp4"),
        rebuild_matte=False, rebuild_overlays=False,
    )
    rc = render_cmd(args)
    assert rc != 0
```

- [ ] **Step 2: Run tests to confirm failure**

Run: `pytest tests/test_smm_cli.py -v`
Expected: FAIL — `cli_render` module does not exist.

- [ ] **Step 3: Implement `cli_render.py`**

`src/smm/cli_render.py`:
```python
"""Implementation of the `smm render` subcommand."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from smm.brief import BriefValidationError, load_brief, validate_brief
from smm.compositor.ffmpeg_graph import compose, brief_to_state_specs
from smm.heygen.srt import parse_srt
from smm.overlays.compose_state import render_back_state, render_front_state
from smm.pantone import load_palette
from smm.source_prep.matte import MatteError, matte_speaker

# Constants matching the POC layout
MATTED_MOV = Path("assets/full_sample_matted.mov")
OVERLAYS_DIR = Path("assets/smm/combo_overlays")
CUTOUTS_DIR = Path("assets/smm/models/cutouts")
CANVAS_W, CANVAS_H = 1080, 1920
FPS = 25


def render_cmd(args: argparse.Namespace) -> int:
    """Entry point invoked from cli.py for the `render` subcommand."""
    try:
        brief = load_brief(args.brief)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    palette = load_palette()
    cues = parse_srt(brief.source.artifacts.srt_path)

    try:
        validate_brief(brief, palette=palette, srt_cues=cues)
    except BriefValidationError as e:
        print(f"ERROR: brief invalid: {e}", file=sys.stderr)
        return 2

    src_video = Path(brief.source.artifacts.video_path)

    # 1. Ensure speaker matte
    try:
        matte_speaker(src=src_video, out=MATTED_MOV, force=args.rebuild_matte)
    except MatteError as e:
        print(f"ERROR: matter failed: {e}", file=sys.stderr)
        return 3

    # 2. Render back/front overlay PNGs per state
    OVERLAYS_DIR.mkdir(parents=True, exist_ok=True)
    state_specs = brief_to_state_specs(brief, cues)

    # Cutouts: deterministic pick (sorted, one per state, repeating if fewer than n*4)
    cutouts = sorted(p for p in CUTOUTS_DIR.glob("*.png") if not p.stem.startswith("_"))
    if len(cutouts) < 4:
        print(f"ERROR: need at least 4 cutouts in {CUTOUTS_DIR}; got {len(cutouts)}",
              file=sys.stderr)
        return 4

    import random
    rng = random.Random(42)   # deterministic seed for visual byte-equivalence with POC

    back_paths: list[Path] = []
    front_paths: list[Path] = []
    for i, spec in enumerate(state_specs):
        back_p = OVERLAYS_DIR / f"state_{i:02d}_back.png"
        front_p = OVERLAYS_DIR / f"state_{i:02d}_front.png"
        if args.rebuild_overlays or not back_p.exists():
            render_back_state(spec, palette=palette,
                              canvas_size=(CANVAS_W, CANVAS_H)).save(back_p)
        if args.rebuild_overlays or not front_p.exists():
            seg_models = rng.sample(cutouts, k=4) if spec.kind != "outro" else []
            render_front_state(
                spec, cutouts=seg_models, palette=palette,
                canvas_size=(CANVAS_W, CANVAS_H),
                slot_w=brief.compositor.model_row.slot_w,
                slot_h=brief.compositor.model_row.slot_h,
                overlap=brief.compositor.model_row.overlap,
                y_offset=brief.compositor.model_row.y_offset,
            ).save(front_p)
        back_paths.append(back_p)
        front_paths.append(front_p)

    # 3. Compose
    out = Path(args.out)
    compose(
        brief=brief, srt_cues=cues,
        matted_speaker=MATTED_MOV,
        back_overlays=back_paths, front_overlays=front_paths,
        out=out, fps=FPS,
    )
    print(f"DONE: {out}")
    return 0
```

- [ ] **Step 4: Run tests to confirm pass**

Run: `pytest tests/test_smm_cli.py -v`
Expected: 4 passed. (`test_render_cmd_validates_brief` exits with rc != 0 due to BriefValidationError.)

- [ ] **Step 5: Commit**

```bash
git add src/smm/cli_render.py tests/test_smm_cli.py
git commit -m "feat(smm): smm render CLI subcommand"
```

---

## Task 10: End-to-end smoke render

**Files:**
- Create: `tests/integration/__init__.py` (if missing)
- Create: `tests/integration/test_smm_render_smoke.py`

- [ ] **Step 1: Confirm integration dir exists**

```bash
mkdir -p tests/integration
[ -f tests/integration/__init__.py ] || touch tests/integration/__init__.py
```

- [ ] **Step 2: Write the smoke test**

`tests/integration/test_smm_render_smoke.py`:
```python
"""End-to-end smoke test: render the fixture brief and check the output mp4
has the expected duration + dimensions.

Slow: triggers RVM matter unless the cached MOV exists. Gated by RUN_SMOKE=1.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

requires_smoke = pytest.mark.skipif(
    os.environ.get("RUN_SMOKE") != "1",
    reason="set RUN_SMOKE=1 to run end-to-end render smoke test",
)
requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


@requires_smoke
@requires_ffmpeg
def test_render_smoke(tmp_path):
    src = Path("assets/full_sample.mp4")
    if not src.exists():
        pytest.skip(f"{src} missing")

    # Use the fixture brief but override out path
    brief = Path("tests/fixtures/smm/sample_brief.yaml")
    out = tmp_path / "smoke.mp4"

    r = subprocess.run(
        ["python", "-m", "smm", "render", str(brief), "-o", str(out)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"render failed: {r.stderr}"
    assert out.exists()

    # ffprobe sanity: 1080x1920, ~5+ seconds (fixture brief covers cues 1-2 of full_sample.srt)
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(out),
    ]))
    video_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert video_stream["width"] == 1080
    assert video_stream["height"] == 1920
    duration = float(info["format"]["duration"])
    assert duration > 4.0   # at least the first two cues
```

- [ ] **Step 3: Run the test**

Run (locally, opt-in): `RUN_SMOKE=1 RUN_RVM=1 pytest tests/integration/test_smm_render_smoke.py -v`
Expected: pass within ~80s on a fresh run, ~30s with cached matte.

Run (default): `pytest tests/integration/test_smm_render_smoke.py -v`
Expected: skipped (RUN_SMOKE not set).

- [ ] **Step 4: Run the full bootstrap test suite**

Run: `pytest tests/test_smm_*.py -v`
Expected: all unit tests pass, smoke skipped.

- [ ] **Step 5: Commit**

```bash
git add tests/integration/__init__.py tests/integration/test_smm_render_smoke.py
git commit -m "test(smm): end-to-end render smoke test (gated)"
```

---

## Verification before completion

- [ ] **All bootstrap tests pass:** `pytest tests/test_smm_*.py -v` — green.
- [ ] **CLI works:** `python -m smm render tests/fixtures/smm/sample_brief.yaml -o /tmp/smoke.mp4` produces a valid mp4 (run with RVM available, or with `MATTED_MOV` pre-warmed).
- [ ] **Smoke render comparison:** visually compare the new render against the legacy `scripts/build_color_combos_ffmpeg.py` output. Visual diffs are expected only where intentional (the bootstrap fixture covers fewer segments than the legacy SEGMENTS table). Within the covered span, output should be byte-equivalent or visually indistinguishable.
- [ ] **No regressions in existing tests:** `pytest -x` — green (the bootstrap touches only new files).
- [ ] **Specs reflect implementation:** `00-architecture.md`, `01-script-to-brief.md`, `04-pantone-cards.md` all reference `palette.json` (Task 2 step 6).

---

## Out of scope — captured for follow-up plans

These are deliberately deferred to later sub-spec implementation plans, not this one:

- **HeyGen API client** — sub-spec 02. Bootstrap uses existing `assets/full_sample.mp4` as the source.
- **LLM extraction** — sub-spec 01. Bootstrap consumes hand-authored `brief.yaml`.
- **Silence trim** — sub-spec 03. Bootstrap uses HeyGen output (or in this case, the manual `full_sample.mp4`) as-is.
- **Gemini recolor + cache** — sub-spec 05. Bootstrap uses random cutouts from `assets/smm/models/cutouts/` (RNG seeded for determinism).
- **Orchestrator + `smm reel` / `smm extract` / `smm render-source` / `smm prebake`** — sub-spec 07.
- **R3 bigger model row default** — sub-spec 06 (compositor extension). Bootstrap defaults match POC for byte-equivalence; bigger row is opt-in via brief.
- **R5 transitions + SFX** — sub-spec 06. Bootstrap implements `alpha_fade` only; named transition factory + SFX mix come with the compositor extension plan.
- **Thin-wrapper conversion of `scripts/build_color_combos*.py`** — once the package is solid and proven equivalent, the standalone scripts can be reduced to 5-line wrappers calling `smm` modules. Out of bootstrap scope.
