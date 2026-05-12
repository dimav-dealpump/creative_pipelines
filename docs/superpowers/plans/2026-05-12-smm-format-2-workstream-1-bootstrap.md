# SMM format-2 — workstream 1 (bootstrap) — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up the `src/smm/format2/` subpackage skeleton: path constants, the season palette asset and loader, the speaker-template SRT, the `Format2Brief` schema, and a `smm format2` CLI subcommand that validates a brief and reports "render pipeline not yet implemented." No external API calls. No rendering. End state: the CLI works, the brief round-trips, and downstream workstreams (portrait gen, splice, overlays, compositor) have a stable contract to build against.

**Architecture:** Parallel subpackage under `src/smm/format2/` next to the existing format-1 SMM modules. Shares `smm.heygen.srt.parse_srt`, `smm.paths`, and the existing test fixture conventions. Five new files plus three new committed assets (`assets/smm/seasons.json`, `assets/smm/reel_format_2_speaker_template.srt`, plan/spec docs). No changes to format-1 code paths.

**Tech Stack:** Python 3.11, dataclasses, PyYAML, Pillow (for the photo-validity check), pytest, argparse. No new third-party dependencies.

**Spec:** `docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md` (committed in `e84d28d`).

---

## File structure

**Created**
- `src/smm/format2/__init__.py` — re-exports `Format2Brief`, `Format2BriefError`, `load_brief`, `save_brief`, `validate_brief`.
- `src/smm/format2/seasons.py` — loader for `assets/smm/seasons.json`, `SEASON_ORDER`, `Season` dataclass, `prompt_version()`.
- `src/smm/format2/brief.py` — `Format2Brief` + nested dataclasses, load/save/validate.
- `src/smm/format2/cli.py` — argparse handler `format2_cmd(args)` + `add_subparser(subparsers)`.
- `assets/smm/seasons.json` — committed asset, 4 starter prompts.
- `assets/smm/reel_format_2_speaker_template.srt` — committed asset (whisper-built, hand-verified).
- `tests/test_smm_format2_paths.py` — verifies the new path constants resolve correctly.
- `tests/test_smm_format2_seasons.py` — verifies `seasons.json` shape + loader behavior.
- `tests/test_smm_format2_template_srt.py` — verifies the committed SRT contract.
- `tests/test_smm_format2_brief.py` — brief load/save/validate.
- `tests/test_smm_format2_cli.py` — CLI argparse + stub behavior.
- `tests/fixtures/smm/format2/sample_inputs.yaml` — minimal valid YAML for CLI tests.
- `tests/fixtures/smm/format2/sample_photo.jpg` — 1×1 valid JPG used by validation tests.

**Modified**
- `src/smm/paths.py` — append 4 new constants.
- `src/smm/cli.py` — add `format2` subparser + dispatch.

**Out of scope (handled by workstreams 2–5)**
- `portrait_gen.py`, `splice.py`, `overlays.py`, `compositor.py`, `orchestrator.py`.
- `assets/smm/reel_format_2_speaker_template_matte.mov` (RVM matte). Stage 6 of the spec.
- Real `smm format2 <name> <photo>` rendering. The CLI returns rc=0 with a stub message after validation.

---

## Task 1: Add format-2 path constants

**Files:**
- Modify: `src/smm/paths.py` (append 4 constants after line 28)
- Create: `tests/test_smm_format2_paths.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_smm_format2_paths.py`:

```python
"""Verify that smm.paths exposes the 4 format-2 constants and they
resolve to absolute paths under assets/smm/."""
from smm.paths import (
    REEL2_TEMPLATE,
    REEL2_TEMPLATE_SRT,
    REEL2_TEMPLATE_MATTE,
    SEASON_PROMPTS_PATH,
    PROJECT_ROOT,
)


def test_reel2_template_path_under_assets_smm():
    assert REEL2_TEMPLATE.is_absolute()
    assert REEL2_TEMPLATE.name == "reel_format_2_speaker_template.mp4"
    assert REEL2_TEMPLATE.parent.name == "smm"
    assert PROJECT_ROOT in REEL2_TEMPLATE.parents


def test_reel2_template_srt_path_under_assets_smm():
    assert REEL2_TEMPLATE_SRT.name == "reel_format_2_speaker_template.srt"
    assert REEL2_TEMPLATE_SRT.parent == REEL2_TEMPLATE.parent


def test_reel2_template_matte_path_under_assets_smm():
    assert REEL2_TEMPLATE_MATTE.name == "reel_format_2_speaker_template_matte.mov"
    assert REEL2_TEMPLATE_MATTE.parent == REEL2_TEMPLATE.parent


def test_seasons_json_path_under_assets_smm():
    assert SEASON_PROMPTS_PATH.name == "seasons.json"
    assert SEASON_PROMPTS_PATH.parent == REEL2_TEMPLATE.parent


def test_existing_template_video_present_on_disk():
    """The .mp4 was committed previously; this guards against accidental deletion."""
    assert REEL2_TEMPLATE.is_file(), f"missing committed asset: {REEL2_TEMPLATE}"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `poetry run pytest tests/test_smm_format2_paths.py -v`
Expected: FAIL with `ImportError: cannot import name 'REEL2_TEMPLATE' from 'smm.paths'`.

- [ ] **Step 3: Add the constants**

Append to `src/smm/paths.py` (after line 28, after `ENDCARD_QUIZ_CLIP`):

```python

# Format-2 (seasonal-portrait reel) — committed assets.
# See docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md.
REEL2_TEMPLATE = ASSETS / "smm" / "reel_format_2_speaker_template.mp4"
REEL2_TEMPLATE_SRT = ASSETS / "smm" / "reel_format_2_speaker_template.srt"
REEL2_TEMPLATE_MATTE = ASSETS / "smm" / "reel_format_2_speaker_template_matte.mov"
SEASON_PROMPTS_PATH = ASSETS / "smm" / "seasons.json"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `poetry run pytest tests/test_smm_format2_paths.py -v`
Expected: 5 passed (the matte / SRT / json files don't yet exist on disk, but `test_existing_template_video_present_on_disk` only checks the .mp4 which is already committed; other tests only verify path *shape*).

- [ ] **Step 5: Commit**

```bash
git add src/smm/paths.py tests/test_smm_format2_paths.py
git commit -m "feat(smm-format2): add 4 path constants for reel-format-2 assets"
```

---

## Task 2: Commit the speaker-template SRT (whisper-built, hand-verified)

**Files:**
- Create: `assets/smm/reel_format_2_speaker_template.srt`
- Create: `tests/test_smm_format2_template_srt.py`

The whisper transcript already exists at `tmp/format2_probe/reel_format_2_speaker_template.srt` from the brainstorming session. It was hand-verified against the seven-cue table in the spec. This task copies it into `assets/` and asserts its contract.

- [ ] **Step 1: Write the failing test**

Create `tests/test_smm_format2_template_srt.py`:

```python
"""The committed reel_format_2_speaker_template.srt is a load-bearing
contract: the format-2 timeline is keyed off these exact cue boundaries.
Whisper-built (small.en model), hand-verified."""
from smm.heygen.srt import parse_srt
from smm.paths import REEL2_TEMPLATE_SRT


def test_template_srt_exists_on_disk():
    assert REEL2_TEMPLATE_SRT.is_file()


def test_template_srt_has_exactly_seven_cues():
    cues = parse_srt(REEL2_TEMPLATE_SRT)
    assert len(cues) == 7
    assert [c.index for c in cues] == [1, 2, 3, 4, 5, 6, 7]


def test_cue_2_contains_celebrity_name_and_matches_spec_window():
    cues = parse_srt(REEL2_TEMPLATE_SRT)
    cue2 = next(c for c in cues if c.index == 2)
    assert "Eva Longoria" in cue2.text
    # Spec window: 3.62 – 6.36. Tolerance 50ms (whisper boundaries are not exact).
    assert abs(cue2.start_s - 3.62) < 0.05, f"cue2.start={cue2.start_s}"
    assert abs(cue2.end_s - 6.36) < 0.05, f"cue2.end={cue2.end_s}"


def test_cues_other_than_2_are_celebrity_agnostic():
    """Cues 1, 3-7 must not contain any name string we would need to update
    per celebrity. Guards against accidental name leakage in a re-record."""
    cues = parse_srt(REEL2_TEMPLATE_SRT)
    for c in cues:
        if c.index == 2:
            continue
        assert "Eva Longoria" not in c.text, (
            f"cue {c.index} contains the celebrity name: {c.text!r}"
        )


def test_cue_3_starts_after_cue_2_with_pause():
    """The splice budget [3.62, 7.08) depends on the 0.72s pause between
    cue 2's end and cue 3's start. Guard the budget."""
    cues = parse_srt(REEL2_TEMPLATE_SRT)
    cue2 = next(c for c in cues if c.index == 2)
    cue3 = next(c for c in cues if c.index == 3)
    pause = cue3.start_s - cue2.end_s
    assert pause >= 0.7, f"cue 2→3 pause too small for splice budget: {pause}s"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `poetry run pytest tests/test_smm_format2_template_srt.py -v`
Expected: FAIL — `assert REEL2_TEMPLATE_SRT.is_file()` raises AssertionError because the SRT isn't in `assets/` yet.

- [ ] **Step 3: Copy the whisper-built SRT into assets/**

The whisper output already exists from the brainstorming session. Read it back and verify it matches the seven-cue spec table before committing.

```bash
# Sanity-check the source file exists and looks right:
head -20 tmp/format2_probe/reel_format_2_speaker_template.srt
# Expected: cue 1 = "Do you know what your color season actually is?",
#           cue 2 = "Here's what Eva Longoria looks like as a summer.",
#           cue 3 = "Here's spring, here's autumn, and here's winter.",
#           ... down to cue 7.

cp tmp/format2_probe/reel_format_2_speaker_template.srt \
   assets/smm/reel_format_2_speaker_template.srt
```

If `tmp/format2_probe/reel_format_2_speaker_template.srt` was cleaned up, regenerate it (note: first run downloads the ~480MB whisper "small" model):

```bash
poetry run whisper assets/smm/reel_format_2_speaker_template.mp4 \
  --model small --language en --word_timestamps True \
  --output_format srt --output_dir assets/smm/
# whisper writes <stem>.srt into --output_dir, which is exactly the target path.
```

Then **hand-verify** the file's content against the seven-cue table in the spec (`docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md` → §Timeline). Fix any whisper transcription errors manually if found — common ones to check: "Eva Longoria" (proper noun), season names (summer / spring / autumn / winter), the CTA phrase "take the quick quiz in my bio". Cue boundaries should be within 50ms of: cue 1 (0.00–3.04), cue 2 (3.62–6.36), cue 3 (7.08–11.56), cue 4 (12.58–14.98), cue 5 (15.52–16.92), cue 6 (17.90–20.96), cue 7 (21.40–23.42).

- [ ] **Step 4: Run test to verify it passes**

Run: `poetry run pytest tests/test_smm_format2_template_srt.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add assets/smm/reel_format_2_speaker_template.srt tests/test_smm_format2_template_srt.py
git commit -m "feat(smm-format2): commit whisper-built speaker template SRT + contract tests"
```

---

## Task 3: Commit `seasons.json` and write the `seasons.py` loader

**Files:**
- Create: `assets/smm/seasons.json`
- Create: `src/smm/format2/__init__.py` (empty placeholder; populated more in later tasks)
- Create: `src/smm/format2/seasons.py`
- Create: `tests/test_smm_format2_seasons.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_smm_format2_seasons.py`:

```python
"""seasons.json + smm.format2.seasons loader contract.

The JSON file is the source of truth for the four season prompts; bumping
its `version` field invalidates the portrait recolor cache.
"""
import json
import pytest

from smm.format2.seasons import (
    SEASON_ORDER,
    Season,
    SeasonsConfigError,
    get_seasons,
    load_seasons,
    prompt_version,
)
from smm.paths import SEASON_PROMPTS_PATH


def test_season_order_is_summer_spring_autumn_winter():
    """Order matches the template script: 'Here's what X looks like as a summer.
    Here's spring, here's autumn, and here's winter.'"""
    assert SEASON_ORDER == ("summer", "spring", "autumn", "winter")


def test_seasons_json_loads_from_canonical_path():
    version, seasons = load_seasons()
    assert isinstance(version, int)
    assert version >= 1
    assert set(seasons.keys()) == set(SEASON_ORDER)


def test_each_season_has_a_label_and_a_nonempty_prompt():
    _, seasons = load_seasons()
    for name in SEASON_ORDER:
        s = seasons[name]
        assert isinstance(s, Season)
        assert s.name == name
        assert isinstance(s.label, str) and s.label
        assert isinstance(s.prompt, str) and len(s.prompt) > 20  # prompts are sentences


def test_prompt_version_returns_an_int():
    v = prompt_version()
    assert isinstance(v, int) and v >= 1


def test_get_seasons_is_memoized(monkeypatch):
    """Second call must not hit disk a second time."""
    first = get_seasons()
    # Sabotage the loader; if get_seasons re-loads, this would raise.
    monkeypatch.setattr(
        "smm.format2.seasons.load_seasons",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not be called")),
    )
    second = get_seasons()
    assert second is first


def test_load_seasons_rejects_wrong_order(tmp_path):
    bad = tmp_path / "seasons.json"
    bad.write_text(json.dumps({
        "version": 1,
        "order": ["winter", "summer", "spring", "autumn"],
        "seasons": {k: {"label": k, "prompt": "x" * 40} for k in SEASON_ORDER},
    }), encoding="utf-8")
    with pytest.raises(SeasonsConfigError, match="order"):
        load_seasons(bad)


def test_load_seasons_rejects_missing_season(tmp_path):
    bad = tmp_path / "seasons.json"
    bad.write_text(json.dumps({
        "version": 1,
        "order": list(SEASON_ORDER),
        "seasons": {k: {"label": k, "prompt": "x" * 40} for k in SEASON_ORDER if k != "winter"},
    }), encoding="utf-8")
    with pytest.raises(SeasonsConfigError, match="winter"):
        load_seasons(bad)


def test_load_seasons_rejects_malformed_json(tmp_path):
    bad = tmp_path / "seasons.json"
    bad.write_text("not json at all", encoding="utf-8")
    with pytest.raises(SeasonsConfigError):
        load_seasons(bad)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `poetry run pytest tests/test_smm_format2_seasons.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'smm.format2'`.

- [ ] **Step 3: Create the seasons.json asset**

Write `assets/smm/seasons.json`:

```json
{
  "version": 1,
  "order": ["summer", "spring", "autumn", "winter"],
  "seasons": {
    "summer": {
      "label": "summer",
      "prompt": "Restyle as Color-Analysis Summer archetype: cool, light, muted palette. Soft ashy-blonde or light-brown hair, soft rose lipstick, blue-grey blazer or top. Preserve face geometry, pose, gaze. Photorealistic, fashion editorial."
    },
    "spring": {
      "label": "spring",
      "prompt": "Restyle as Color-Analysis Spring archetype: warm, light, bright palette. Golden-blonde or warm honey hair, peachy-coral lipstick, peach or warm pink top. Preserve face geometry, pose, gaze. Photorealistic, fashion editorial."
    },
    "autumn": {
      "label": "autumn",
      "prompt": "Restyle as Color-Analysis Autumn archetype: warm, deep, muted palette. Rich auburn or copper-red hair, terracotta or warm brick lipstick, olive or rust blazer/top. Preserve face geometry, pose, gaze. Photorealistic, fashion editorial."
    },
    "winter": {
      "label": "winter",
      "prompt": "Restyle as Color-Analysis Winter archetype: cool, deep, bright palette. Jet-black or very dark cool-brown hair, deep berry or cool red lipstick, navy or black jewel-tone top. Preserve face geometry, pose, gaze. Photorealistic, fashion editorial."
    }
  }
}
```

- [ ] **Step 4: Create the `smm.format2` package init**

Write `src/smm/format2/__init__.py`:

```python
"""Format-2 (seasonal-portrait reel) pipeline.

Workstream 1 (bootstrap): brief schema, seasons loader, CLI stub.
Subsequent workstreams add portrait_gen, splice, overlays, compositor,
orchestrator. See:
  docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md
"""
from __future__ import annotations
```

- [ ] **Step 5: Implement `seasons.py`**

Write `src/smm/format2/seasons.py`:

```python
"""Season palette definitions for format-2 reels.

The four-season archetype prompts live in `assets/smm/seasons.json` so they
can be tuned without code edits. Bump the JSON's `version` field to
invalidate the portrait recolor cache (used as `prompt_version` in the
cache key — see workstream 2 / portrait_gen.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from smm.paths import SEASON_PROMPTS_PATH

SEASON_ORDER: tuple[str, ...] = ("summer", "spring", "autumn", "winter")
"""Canonical reveal order. Matches the template script line in cue 3:
   'Here's spring, here's autumn, and here's winter.' (cue 2 introduces summer)."""


@dataclass(frozen=True)
class Season:
    name: str
    label: str
    prompt: str


class SeasonsConfigError(RuntimeError):
    """Raised when seasons.json is missing, malformed, or out of contract."""


def load_seasons(path: Path = SEASON_PROMPTS_PATH) -> tuple[int, Mapping[str, Season]]:
    """Parse `path` and return `(version, {name: Season, ...})`.

    Validates that `order` equals `SEASON_ORDER` and that every entry in
    `seasons` has a non-empty `label` and `prompt`. Raises SeasonsConfigError
    on any failure.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SeasonsConfigError(f"cannot read {path}: {e}") from e
    try:
        version = int(data["version"])
        order = tuple(data["order"])
        raw_seasons = data["seasons"]
    except (KeyError, TypeError) as e:
        raise SeasonsConfigError(f"{path}: missing required field: {e}") from e
    if order != SEASON_ORDER:
        raise SeasonsConfigError(
            f"{path}: 'order' must equal {SEASON_ORDER!r}; got {order!r}"
        )
    seasons: dict[str, Season] = {}
    for name in SEASON_ORDER:
        try:
            row = raw_seasons[name]
            seasons[name] = Season(
                name=name,
                label=str(row["label"]),
                prompt=str(row["prompt"]),
            )
        except (KeyError, TypeError) as e:
            raise SeasonsConfigError(
                f"{path}: malformed entry for season {name!r}: {e}"
            ) from e
    return version, seasons


# Module-level cache so callers don't re-parse the file repeatedly.
_CACHE: tuple[int, Mapping[str, Season]] | None = None


def get_seasons() -> tuple[int, Mapping[str, Season]]:
    """Memoized loader. Hits disk on first call only."""
    global _CACHE
    if _CACHE is None:
        _CACHE = load_seasons()
    return _CACHE


def prompt_version() -> int:
    """Just the version int. Used as part of the portrait recolor cache key."""
    return get_seasons()[0]
```

- [ ] **Step 6: Run test to verify it passes**

Run: `poetry run pytest tests/test_smm_format2_seasons.py -v`
Expected: 8 passed.

Run the full SMM test suite to verify no regressions:

```bash
poetry run pytest tests/ -k smm -v --tb=short
```
Expected: existing SMM tests still pass; new ones added (+8).

- [ ] **Step 7: Commit**

```bash
git add assets/smm/seasons.json \
        src/smm/format2/__init__.py \
        src/smm/format2/seasons.py \
        tests/test_smm_format2_seasons.py
git commit -m "feat(smm-format2): seasons.json asset + Season loader with version-keyed cache"
```

---

## Task 4: `Format2Brief` schema (dataclasses + load/save/validate)

**Files:**
- Create: `src/smm/format2/brief.py`
- Modify: `src/smm/format2/__init__.py` (re-exports)
- Create: `tests/test_smm_format2_brief.py`
- Create: `tests/fixtures/smm/format2/sample_inputs.yaml`
- Create: `tests/fixtures/smm/format2/sample_photo.jpg`

- [ ] **Step 1: Write the failing tests**

First, create the test fixtures.

Create `tests/fixtures/smm/format2/sample_inputs.yaml`:

```yaml
schema_version: 1
celebrity:
  name: "Jessica Alba"
  photo: "tests/fixtures/smm/format2/sample_photo.jpg"
```

Create `tests/fixtures/smm/format2/sample_photo.jpg` — a tiny valid JPG. From a shell:

```bash
poetry run python - <<'PY'
from PIL import Image
from pathlib import Path
p = Path("tests/fixtures/smm/format2")
p.mkdir(parents=True, exist_ok=True)
Image.new("RGB", (8, 8), color="white").save(p / "sample_photo.jpg", "JPEG")
PY
```

Then write `tests/test_smm_format2_brief.py`:

```python
"""Format2Brief: dataclass parsing, YAML round-trip, validation rules.

The brief is the per-celebrity entry contract for the format-2 pipeline.
Validation must catch every load-bearing failure at brief-time, not at
the call site of Gemini / HeyGen / ffmpeg.
"""
from pathlib import Path

import pytest
import yaml

from smm.format2 import (
    Format2Brief,
    Format2BriefError,
    load_brief,
    save_brief,
    validate_brief,
)
from smm.format2.brief import (
    CelebrityConfig,
    HeygenLookConfig,
    TemplateConfig,
    MAX_NAME_LEN,
)
from smm.paths import REEL2_TEMPLATE, REEL2_TEMPLATE_SRT

FIXTURE_DIR = Path("tests/fixtures/smm/format2")
SAMPLE_YAML = FIXTURE_DIR / "sample_inputs.yaml"
SAMPLE_PHOTO = FIXTURE_DIR / "sample_photo.jpg"


def _make_minimal_brief() -> Format2Brief:
    """Brief that passes validation with require_matte=False."""
    return Format2Brief(
        schema_version=1,
        celebrity=CelebrityConfig(
            name="Jessica Alba",
            photo=str(SAMPLE_PHOTO),
        ),
    )


# ---------------------------------------------------------------------------
# load_brief / save_brief
# ---------------------------------------------------------------------------

def test_load_brief_returns_format2_brief():
    b = load_brief(SAMPLE_YAML)
    assert isinstance(b, Format2Brief)
    assert b.celebrity.name == "Jessica Alba"
    assert b.celebrity.photo.endswith("sample_photo.jpg")


def test_load_brief_fills_default_template_paths():
    b = load_brief(SAMPLE_YAML)
    assert b.template.video_path == str(REEL2_TEMPLATE)
    assert b.template.srt_path == str(REEL2_TEMPLATE_SRT)
    assert b.template.name_cue_index == 2


def test_load_brief_fills_default_look_id():
    b = load_brief(SAMPLE_YAML)
    assert b.heygen.look_id == "85f45a9e538d4d5a8af8b33825030367"
    assert b.heygen.voice_id is None
    assert b.heygen.speed == 1.0


def test_save_and_load_round_trip(tmp_path):
    b = _make_minimal_brief()
    out = tmp_path / "brief.yaml"
    save_brief(b, out)
    re = load_brief(out)
    assert re.celebrity.name == b.celebrity.name
    assert re.celebrity.photo == b.celebrity.photo
    assert re.template.name_cue_index == b.template.name_cue_index


def test_load_brief_raises_on_missing_celebrity_block(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("schema_version: 1\n", encoding="utf-8")
    with pytest.raises(Format2BriefError, match="celebrity"):
        load_brief(bad)


# ---------------------------------------------------------------------------
# validate_brief — name rules
# ---------------------------------------------------------------------------

def test_validate_brief_accepts_minimal_valid_brief():
    b = _make_minimal_brief()
    # require_matte=False because the .mov is generated by a later workstream.
    validate_brief(b, require_matte=False)


def test_validate_brief_rejects_empty_name():
    b = _make_minimal_brief()
    b.celebrity.name = ""
    with pytest.raises(Format2BriefError, match="non-empty"):
        validate_brief(b, require_matte=False)


def test_validate_brief_rejects_whitespace_only_name():
    b = _make_minimal_brief()
    b.celebrity.name = "   "
    with pytest.raises(Format2BriefError, match="non-empty"):
        validate_brief(b, require_matte=False)


def test_validate_brief_rejects_overlong_name():
    b = _make_minimal_brief()
    b.celebrity.name = "x" * (MAX_NAME_LEN + 1)
    with pytest.raises(Format2BriefError, match=str(MAX_NAME_LEN)):
        validate_brief(b, require_matte=False)


# ---------------------------------------------------------------------------
# validate_brief — photo rules
# ---------------------------------------------------------------------------

def test_validate_brief_rejects_missing_photo(tmp_path):
    b = _make_minimal_brief()
    b.celebrity.photo = str(tmp_path / "nope.jpg")
    with pytest.raises(Format2BriefError, match="does not exist"):
        validate_brief(b, require_matte=False)


def test_validate_brief_rejects_non_image_photo(tmp_path):
    fake = tmp_path / "fake.jpg"
    fake.write_bytes(b"this is not a JPEG")
    b = _make_minimal_brief()
    b.celebrity.photo = str(fake)
    with pytest.raises(Format2BriefError, match="not a valid image"):
        validate_brief(b, require_matte=False)


# ---------------------------------------------------------------------------
# validate_brief — template rules
# ---------------------------------------------------------------------------

def test_validate_brief_rejects_missing_template_video(tmp_path):
    b = _make_minimal_brief()
    b.template.video_path = str(tmp_path / "missing.mp4")
    with pytest.raises(Format2BriefError, match="video_path"):
        validate_brief(b, require_matte=False)


def test_validate_brief_rejects_missing_template_srt(tmp_path):
    b = _make_minimal_brief()
    b.template.srt_path = str(tmp_path / "missing.srt")
    with pytest.raises(Format2BriefError, match="srt_path"):
        validate_brief(b, require_matte=False)


def test_validate_brief_rejects_bad_name_cue_index():
    b = _make_minimal_brief()
    b.template.name_cue_index = 99
    with pytest.raises(Format2BriefError, match="name_cue_index"):
        validate_brief(b, require_matte=False)


def test_validate_brief_rejects_missing_matte_when_required():
    b = _make_minimal_brief()
    # Default matte path; in workstream 1 the .mov is not yet generated.
    with pytest.raises(Format2BriefError, match="matte_path"):
        validate_brief(b, require_matte=True)


def test_validate_brief_passes_when_matte_required_and_present(tmp_path, monkeypatch):
    """Simulate a generated matte by pointing the brief at a real file."""
    fake_matte = tmp_path / "matte.mov"
    fake_matte.write_bytes(b"")  # zero-byte placeholder; validate only checks existence
    b = _make_minimal_brief()
    b.template.matte_path = str(fake_matte)
    validate_brief(b, require_matte=True)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_smm_format2_brief.py -v`
Expected: FAIL with `ImportError` on the `smm.format2` re-exports.

- [ ] **Step 3: Implement `brief.py`**

Write `src/smm/format2/brief.py`:

```python
"""Format-2 brief schema. Per-celebrity entry contract for the seasonal-portrait
reel pipeline. See docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import yaml
from PIL import Image, UnidentifiedImageError

from smm.heygen.srt import parse_srt
from smm.paths import (
    REEL2_TEMPLATE,
    REEL2_TEMPLATE_MATTE,
    REEL2_TEMPLATE_SRT,
)


class Format2BriefError(ValueError):
    """Raised by load_brief / validate_brief on schema or content failures."""


MAX_NAME_LEN = 40


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CelebrityConfig:
    name: str
    photo: str  # CWD-relative path; resolved by validate_brief


@dataclass
class TemplateConfig:
    video_path: str = str(REEL2_TEMPLATE)
    srt_path: str = str(REEL2_TEMPLATE_SRT)
    matte_path: str = str(REEL2_TEMPLATE_MATTE)
    name_cue_index: int = 2


@dataclass
class HeygenLookConfig:
    look_id: str = "85f45a9e538d4d5a8af8b33825030367"
    voice_id: Optional[str] = None
    speed: float = 1.0
    aspect_ratio: str = "9:16"


@dataclass
class CollageStyle:
    grid_gap_px: int = 8
    banner_color: str = "#E10600"
    banner_text_color: str = "#FFFFFF"
    banner_font_size: int = 92


@dataclass
class RevealStyle:
    label_font_size: int = 64
    label_corner: str = "bottom_left"  # "bottom_left" | "bottom_right"


@dataclass
class PipPlacement:
    width_pct: float
    anchor: str  # "center" | "bottom_right"


@dataclass
class SpeakerPipPlacements:
    collage: PipPlacement = field(
        default_factory=lambda: PipPlacement(width_pct=0.30, anchor="center")
    )
    reveal: PipPlacement = field(
        default_factory=lambda: PipPlacement(width_pct=0.25, anchor="bottom_right")
    )


@dataclass
class BurnedCaptionStyle:
    enabled: bool = True
    font: str = "Inter-Bold"
    color: str = "#FFFFFF"
    stroke_color: str = "#000000"


@dataclass
class Format2CompositorConfig:
    collage: CollageStyle = field(default_factory=CollageStyle)
    reveal: RevealStyle = field(default_factory=RevealStyle)
    speaker_pip: SpeakerPipPlacements = field(default_factory=SpeakerPipPlacements)
    burned_captions: BurnedCaptionStyle = field(default_factory=BurnedCaptionStyle)


@dataclass
class Format2Brief:
    schema_version: int
    celebrity: CelebrityConfig
    template: TemplateConfig = field(default_factory=TemplateConfig)
    heygen: HeygenLookConfig = field(default_factory=HeygenLookConfig)
    compositor: Format2CompositorConfig = field(default_factory=Format2CompositorConfig)
    run_dir: Optional[str] = None


# ---------------------------------------------------------------------------
# YAML I/O
# ---------------------------------------------------------------------------

def load_brief(path: Path) -> Format2Brief:
    """Read YAML at `path` and return a Format2Brief. Defaults fill in missing keys.

    Pure parsing — does NOT call validate_brief. Callers should validate explicitly.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise Format2BriefError(f"{path}: YAML root must be a mapping; got {type(data).__name__}")
    return _from_dict(data, source=path)


def save_brief(brief: Format2Brief, path: Path) -> None:
    """Serialize via dataclasses.asdict + yaml.safe_dump. Atomic via .tmp+replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        yaml.safe_dump(asdict(brief), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    tmp.replace(path)


def _from_dict(data: dict, *, source: Path) -> Format2Brief:
    cel_raw = data.get("celebrity")
    if not isinstance(cel_raw, dict):
        raise Format2BriefError(f"{source}: missing required `celebrity:` block")
    try:
        cel = CelebrityConfig(name=str(cel_raw["name"]), photo=str(cel_raw["photo"]))
    except KeyError as e:
        raise Format2BriefError(f"{source}: celebrity is missing required field {e}") from e

    tmpl_raw = data.get("template") or {}
    tmpl = TemplateConfig(**tmpl_raw)

    heygen_raw = data.get("heygen") or {}
    heygen = HeygenLookConfig(**heygen_raw)

    comp_raw = data.get("compositor", {}) or {}
    collage = CollageStyle(**(comp_raw.get("collage") or {}))
    reveal = RevealStyle(**(comp_raw.get("reveal") or {}))
    pip_raw = comp_raw.get("speaker_pip", {}) or {}
    sp = SpeakerPipPlacements(
        collage=PipPlacement(**pip_raw.get("collage", {"width_pct": 0.30, "anchor": "center"})),
        reveal=PipPlacement(**pip_raw.get("reveal", {"width_pct": 0.25, "anchor": "bottom_right"})),
    )
    caps = BurnedCaptionStyle(**(comp_raw.get("burned_captions") or {}))
    compositor = Format2CompositorConfig(
        collage=collage, reveal=reveal, speaker_pip=sp, burned_captions=caps,
    )

    return Format2Brief(
        schema_version=int(data.get("schema_version", 1)),
        celebrity=cel,
        template=tmpl,
        heygen=heygen,
        compositor=compositor,
        run_dir=data.get("run_dir"),
    )


# ---------------------------------------------------------------------------
# validate_brief
# ---------------------------------------------------------------------------

def validate_brief(brief: Format2Brief, *, require_matte: bool = True) -> None:
    """Enforce the spec's validation rules. Raises Format2BriefError on failure.

    Args:
        brief: the brief to validate.
        require_matte: if True (default), the template matte file must exist.
            CLI passes False when --rebuild-matte is set.
    """
    # 1. Name
    name = (brief.celebrity.name or "").strip()
    if not name:
        raise Format2BriefError("celebrity.name must be non-empty (got blank/whitespace)")
    if len(name) > MAX_NAME_LEN:
        raise Format2BriefError(
            f"celebrity.name length {len(name)} exceeds {MAX_NAME_LEN}: {name!r}"
        )

    # 2. Photo exists and is a real image
    photo = Path(brief.celebrity.photo)
    if not photo.is_file():
        raise Format2BriefError(f"celebrity.photo does not exist: {photo}")
    try:
        with Image.open(photo) as im:
            im.verify()
    except (OSError, UnidentifiedImageError) as e:
        raise Format2BriefError(
            f"celebrity.photo is not a valid image: {photo}: {e}"
        ) from e

    # 3. Template
    tv = Path(brief.template.video_path)
    if not tv.is_file():
        raise Format2BriefError(f"template.video_path does not exist: {tv}")
    ts = Path(brief.template.srt_path)
    if not ts.is_file():
        raise Format2BriefError(f"template.srt_path does not exist: {ts}")
    try:
        cues = parse_srt(ts)
    except Exception as e:
        raise Format2BriefError(f"template.srt_path failed to parse: {ts}: {e}") from e
    idx = brief.template.name_cue_index
    if not any(c.index == idx for c in cues):
        raise Format2BriefError(
            f"template.name_cue_index={idx} not present in {ts} "
            f"(have indices {sorted({c.index for c in cues})})"
        )

    # 4. Matte (optional via require_matte)
    if require_matte:
        tm = Path(brief.template.matte_path)
        if not tm.is_file():
            raise Format2BriefError(
                f"template.matte_path does not exist: {tm} — "
                f"pass --rebuild-matte to generate"
            )
```

- [ ] **Step 4: Update `__init__.py` to re-export the public surface**

Overwrite `src/smm/format2/__init__.py`:

```python
"""Format-2 (seasonal-portrait reel) pipeline.

Workstream 1 (bootstrap): brief schema, seasons loader, CLI stub.
Subsequent workstreams add portrait_gen, splice, overlays, compositor,
orchestrator. See:
  docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md
"""
from __future__ import annotations

from smm.format2.brief import (
    Format2Brief,
    Format2BriefError,
    load_brief,
    save_brief,
    validate_brief,
)

__all__ = [
    "Format2Brief",
    "Format2BriefError",
    "load_brief",
    "save_brief",
    "validate_brief",
]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `poetry run pytest tests/test_smm_format2_brief.py -v`
Expected: 18 passed.

Run full SMM suite: `poetry run pytest tests/ -k smm -v --tb=short`
Expected: no regressions; new tests added (+18).

- [ ] **Step 6: Commit**

```bash
git add src/smm/format2/__init__.py \
        src/smm/format2/brief.py \
        tests/test_smm_format2_brief.py \
        tests/fixtures/smm/format2/sample_inputs.yaml \
        tests/fixtures/smm/format2/sample_photo.jpg
git commit -m "feat(smm-format2): Format2Brief schema with load/save/validate"
```

---

## Task 5: `smm format2` CLI subcommand (validate-only stub)

**Files:**
- Create: `src/smm/format2/cli.py`
- Modify: `src/smm/cli.py` (add subparser + dispatch)
- Create: `tests/test_smm_format2_cli.py`

The CLI parses args, builds a `Format2Brief`, runs `validate_brief`, and prints "render pipeline not yet implemented." This unblocks downstream workstreams: they extend `format2_cmd` instead of starting from a bare argparse.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_smm_format2_cli.py`:

```python
"""smm format2 CLI: argparse contract + validate-only stub.

The end-to-end render pipeline lives in workstreams 2-5; this task only
verifies that arg parsing is wired correctly and the validate-only stub
exits with the right return code for each failure mode.
"""
import sys
from pathlib import Path

import pytest

from smm.cli import main as smm_main

FIXTURE_DIR = Path("tests/fixtures/smm/format2")
SAMPLE_YAML = FIXTURE_DIR / "sample_inputs.yaml"
SAMPLE_PHOTO = FIXTURE_DIR / "sample_photo.jpg"


def test_smm_format2_help_does_not_crash(capsys):
    with pytest.raises(SystemExit) as exc:
        smm_main(["format2", "--help"])
    # argparse exits 0 on --help
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "format2" in out
    assert "<name>" in out or "name" in out


def test_smm_format2_rejects_inputs_and_positional_combo(capsys, tmp_path):
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "Jessica Alba", str(SAMPLE_PHOTO),
        "--inputs", str(SAMPLE_YAML),
        "-o", str(out),
    ])
    assert rc == 2
    err = capsys.readouterr().err
    assert "mutually exclusive" in err


def test_smm_format2_rejects_no_inputs_at_all(capsys, tmp_path):
    out = tmp_path / "reel.mp4"
    rc = smm_main(["format2", "-o", str(out)])
    assert rc == 2


def test_smm_format2_validate_only_stub_returns_zero(capsys, tmp_path):
    """Valid positional inputs + --rebuild-matte → validation passes,
    stub prints 'not implemented' and returns 0."""
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "Jessica Alba", str(SAMPLE_PHOTO),
        "-o", str(out),
        "--rebuild-matte",  # tell validate_brief to skip the matte check
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "not yet implemented" in stdout
    assert "Jessica Alba" in stdout


def test_smm_format2_validate_only_stub_rejects_missing_photo(capsys, tmp_path):
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "Jessica Alba", str(tmp_path / "nope.jpg"),
        "-o", str(out),
        "--rebuild-matte",
    ])
    assert rc == 1
    err = capsys.readouterr().err
    assert "does not exist" in err


def test_smm_format2_validate_only_stub_rejects_overlong_name(capsys, tmp_path):
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "x" * 100, str(SAMPLE_PHOTO),
        "-o", str(out),
        "--rebuild-matte",
    ])
    assert rc == 1
    err = capsys.readouterr().err
    assert "40" in err or "exceeds" in err


def test_smm_format2_yaml_inputs_path(capsys, tmp_path):
    """--inputs <yaml> loads the brief from disk and validates."""
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "--inputs", str(SAMPLE_YAML),
        "-o", str(out),
        "--rebuild-matte",
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Jessica Alba" in stdout


def test_smm_format2_cli_overrides_apply_to_brief(capsys, tmp_path, monkeypatch):
    """--look-id, --voice-id, --heygen-speed, --burn-captions reach the brief."""
    captured = {}

    # Monkey-patch validate_brief so we can inspect the assembled brief.
    import smm.format2.cli as cli_mod

    def fake_validate(brief, *, require_matte):
        captured["look_id"] = brief.heygen.look_id
        captured["voice_id"] = brief.heygen.voice_id
        captured["speed"] = brief.heygen.speed
        captured["burned_enabled"] = brief.compositor.burned_captions.enabled

    monkeypatch.setattr(cli_mod, "validate_brief", fake_validate)

    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "Jessica Alba", str(SAMPLE_PHOTO),
        "-o", str(out),
        "--look-id", "OVR_LOOK",
        "--voice-id", "OVR_VOICE",
        "--heygen-speed", "1.15",
        "--burn-captions", "off",
        "--rebuild-matte",
    ])
    assert rc == 0
    assert captured == {
        "look_id": "OVR_LOOK",
        "voice_id": "OVR_VOICE",
        "speed": 1.15,
        "burned_enabled": False,
    }
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_smm_format2_cli.py -v`
Expected: FAIL — `smm format2` is not a recognized subcommand (argparse error).

- [ ] **Step 3: Implement `cli.py`**

Write `src/smm/format2/cli.py`:

```python
"""CLI handler for `smm format2 <name> <photo>` (or `--inputs YAML`).

Workstream 1 (bootstrap): validates the brief and prints a "not yet
implemented" stub. Workstreams 2-5 replace the stub with the actual
orchestrator dispatch.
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
    p.add_argument("--no-cache", action="store_true", help="Re-run every stage even if artifacts exist")
    p.add_argument(
        "--rebuild-matte", action="store_true",
        help="Force template-matte rebuild (skips matte-existence check at validate-time)",
    )
    p.add_argument("--look-id", default=None, help="HeyGen look_id override")
    p.add_argument("--voice-id", default=None, help="HeyGen voice_id override")
    p.add_argument(
        "--heygen-speed", type=float, default=None,
        help="HeyGen speech-rate multiplier (1.0 = no change)",
    )
    p.add_argument(
        "--burn-captions", choices=("on", "off"), default=None,
        help="Burn TikTok-style captions on cues 4-7 (default: on)",
    )
    return p


def format2_cmd(args: argparse.Namespace) -> int:
    """Entry point dispatched from smm.cli.main when args.cmd == 'format2'.

    Workstream 1 contract: build a Format2Brief, validate it, print a
    'not yet implemented' message, return 0 on success / 1 on
    validation failure / 2 on argparse misuse.
    """
    # Mutual exclusion of positional args and --inputs
    has_positional = bool(args.name) or bool(args.photo)
    if args.inputs and has_positional:
        print(
            "error: --inputs is mutually exclusive with positional <name> <photo>",
            file=sys.stderr,
        )
        return 2
    if args.inputs is None and not (args.name and args.photo):
        print(
            "error: provide both <name> and <photo> positionally, or use --inputs <yaml>",
            file=sys.stderr,
        )
        return 2

    # Build brief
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

    # Apply CLI overrides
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

    # Validate
    try:
        validate_brief(brief, require_matte=not args.rebuild_matte)
    except Format2BriefError as e:
        print(f"brief validation failed: {e}", file=sys.stderr)
        return 1

    # Stub — workstreams 2-5 will replace this with orchestrator.reel(brief, args.out)
    print(
        f"format2: brief validated for {brief.celebrity.name!r}; "
        f"render pipeline not yet implemented (workstream 1 of 5)."
    )
    return 0
```

- [ ] **Step 4: Wire into `smm.cli`**

Modify `src/smm/cli.py`. Inside `main()`, after the existing subparser registrations (after `p_prebake`, before `args = parser.parse_args(argv)`):

```python
    # Format-2 (seasonal-portrait reel) — workstream 1 onwards.
    from smm.format2.cli import add_subparser as _format2_add_subparser
    _format2_add_subparser(sub)
```

And in the dispatch chain, after the `prebake` branch and before the trailing `return 1`:

```python
    if args.cmd == "format2":
        from smm.format2.cli import format2_cmd
        return format2_cmd(args)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `poetry run pytest tests/test_smm_format2_cli.py -v`
Expected: 8 passed.

Run full SMM suite: `poetry run pytest tests/ -k smm -v --tb=short`
Expected: no regressions; all new format2 tests pass.

Manual smoke:
```bash
poetry run python -m smm format2 --help
poetry run python -m smm format2 "Jessica Alba" tests/fixtures/smm/format2/sample_photo.jpg \
    -o /tmp/reel.mp4 --rebuild-matte
# Expected: stdout contains "format2: brief validated for 'Jessica Alba'; render pipeline not yet implemented"
```

- [ ] **Step 6: Commit**

```bash
git add src/smm/cli.py \
        src/smm/format2/cli.py \
        tests/test_smm_format2_cli.py
git commit -m "feat(smm-format2): smm format2 CLI subcommand (validate-only stub)"
```

---

## Final verification

After all 5 tasks land, run the full SMM test suite plus a smoke at the CLI level:

```bash
poetry run pytest tests/ -k smm -v --tb=short
# Expected: ~39 new tests (paths 5 + srt 5 + seasons 8 + brief 18 + cli 8) added,
#           all green; no regressions in pre-existing SMM tests (~447).

poetry run python -m smm --help                # format2 listed
poetry run python -m smm format2 --help        # full flag listing
poetry run python -m smm format2 "Test Person" tests/fixtures/smm/format2/sample_photo.jpg \
    -o /tmp/reel.mp4 --rebuild-matte
# Expected stdout: "format2: brief validated for 'Test Person'; render pipeline not yet implemented (workstream 1 of 5)."
```

---

## What ships at end of workstream 1

- `smm format2` CLI subcommand exists, parses flags, loads/validates a brief, and prints a stub.
- `Format2Brief` schema is stable for downstream workstreams to consume.
- `seasons.json` + `Season` loader is in place; `prompt_version()` is callable.
- `reel_format_2_speaker_template.srt` is committed and contract-tested.
- All path constants resolve correctly.

## What does NOT ship (deferred to later plans)

- Workstream 2: `portrait_gen.py` (Gemini stylize with cache).
- Workstream 3: `splice.py` (ffmpeg-driven splice of HeyGen clip into template) + `matte` stage for the template `.mov`.
- Workstream 4: `overlays.py` (PIL collage + reveal PNG renderers).
- Workstream 5: `compositor.py` (single `filter_complex` pass) + `orchestrator.py` (stage A-F glue).

Each gets its own writing-plans pass.
