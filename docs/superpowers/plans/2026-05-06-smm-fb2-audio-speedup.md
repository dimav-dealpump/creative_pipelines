# SMM FB2 — Audio Speedup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Two stackable, independent knobs to make demo reels feel less sluggish — `HeygenConfig.speed` injects a `speed` field into the HeyGen v3 payload (preserves prosody when honored), and `TrimConfig.audio_speedup` adds an `atempo` post-process inside `silence_trim` (deterministic fallback when HeyGen ignores `speed`, e.g. on avatar_iv engines).

**Architecture:** Each knob defaults to `1.0` (no change) and lives on the brief stage that owns it (HeyGen field on `Source.heygen`; atempo field on `TrimConfig`). No schema-version bump — both new fields are optional with backwards-compatible defaults. The orchestrator threads both through. SRT timing compresses by `1/audio_speedup` whenever atempo is active so the post-trim cue ranges still align with the trimmed audio.

**Tech Stack:** Python 3.13, pytest, ffmpeg (atempo filter), httpx (HeyGen v3), pydantic-yaml (Brief schema).

**Branch:** `smm-fb2-speedup` off `main` (current HEAD `67ec287` after Stream 1 merge).

**Locked decisions (any can be redirected before dispatch):**

- **Two-knob design.** Both fields are user-controlled in brief.yaml. We do NOT auto-detect "did HeyGen honor speed?" and fall back transparently — too brittle, hides intent. User runs once, inspects, switches the knob if needed.
- **Default value: `1.0`** for both — current behavior preserved.
- **`atempo` range:** ffmpeg's `atempo` accepts 0.5–2.0 per pass. For v1 we only support `1.0 ≤ audio_speedup ≤ 2.0`; values outside raise `TrimError`. Chained-atempo for >2× speedup deferred — no demo reel needs it.
- **SRT retiming under atempo:** every cue's `start_s` and `end_s` divides by `audio_speedup` *after* the existing silence-trim shift. The two transforms compose (silence cut first, then audio compressed) so order matters; tests pin both in sequence.
- **HeyGen field:** `Source.heygen.speed: float = 1.0`. Injected into `_build_create_payload` as a top-level `speed` field only when `!= 1.0` (so older HeyGen versions that don't recognize it never see it).
- **Verification:** `RUN_EXTERNAL=1` smoke for HeyGen-side speed (assert `speed=1.15` produces a video ≥ 10% shorter than `speed=1.0` for the same script). `RUN_FFMPEG=1` smoke for atempo-side (assert post-trim mp4 is ~1/audio_speedup of the un-sped duration; SRT first cue's end_s also compressed).

---

## File Structure

**Modified:**
- `src/smm/brief.py` — add `speed: float = 1.0` to `HeygenConfig`; add `audio_speedup: float = 1.0` to `TrimConfig`; parse both in `_brief_from_dict`.
- `src/smm/heygen/client.py` — `_build_create_payload(speed: float = 1.0)` injects `speed` into payload only when `speed != 1.0`; `render(..., speed: float = 1.0)` threads the kwarg through.
- `src/smm/source_prep/silence_trim.py` — `trim_silence(..., audio_speedup: float = 1.0)`; `_build_filter_complex(speech_regions, audio_speedup=1.0)` appends `atempo` to the audio chain when speedup > 1.0; the SRT-retime helper compresses `new_start`/`new_end` by `1/audio_speedup` when speedup > 1.0; raise `TrimError` if outside `[1.0, 2.0]`.
- `src/smm/orchestrator.py` — pass `brief.source.heygen.speed` to `heygen.render(speed=...)`; pass `brief.trim.audio_speedup` (when set) to `trim_silence(audio_speedup=...)`.
- `tests/test_smm_brief.py` — round-trip test for both new fields.
- `tests/test_smm_heygen_client.py` — payload-injection test for `speed` param.
- `tests/test_smm_silence_trim.py` — atempo filter assembly test + SRT-retime-with-speedup test + range-validation test.
- `tests/integration/test_smm_silence_trim_real.py` — `RUN_FFMPEG=1` audio-speedup smoke.
- `tests/integration/test_smm_heygen_render_real.py` — `RUN_EXTERNAL=1` HeyGen-side speed smoke.
- `src/smm/specs/00-architecture.md` — Brief schema reference.
- `src/smm/specs/02-heygen-source.md` — `speed` parameter.
- `src/smm/specs/03-silence-trim.md` — `audio_speedup` parameter.

**No new files.** Tests append to existing fixtures.

---

## Task Breakdown

Order: **T1 (schema) → T2 (HeyGen) → T3 (atempo) → T4 (orchestrator) → T5 (spec docs)**.

T1 must land first because T2/T3/T4 all read the new fields. T2 and T3 are independent (different stages); T2 first because HeyGen testing needs no ffmpeg fixtures (just real API). T4 wires the orchestrator after both fields exist. T5 is doc-only.

---

### Task 1: Brief schema — `HeygenConfig.speed` + `TrimConfig.audio_speedup`

**Files:**
- Modify: `src/smm/brief.py` (lines 19-23 `HeygenConfig`, lines 41-47 `TrimConfig`, `_brief_from_dict` parsing)
- Modify: `tests/test_smm_brief.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_smm_brief.py`:

```python
def test_brief_parses_heygen_speed_with_default():
    """FB2: Source.heygen.speed defaults to 1.0; explicit value round-trips."""
    from smm.brief import HeygenConfig, _brief_from_dict
    cfg = HeygenConfig(avatar_id="a", voice_id="v")
    assert cfg.speed == 1.0

    import yaml
    minimal = """
schema_version: 1
source:
  script: hi
  heygen: {avatar_id: a, voice_id: v, speed: 1.15}
  artifacts: {video_path: x.mp4, srt_path: x.srt, duration_s: 10.0}
segments:
  - cue_range: [1, 1]
    base: red
    halves:
      - {contrast: black, adj: bold}
      - {contrast: cream, adj: elegant}
"""
    brief = _brief_from_dict(yaml.safe_load(minimal))
    assert brief.source.heygen.speed == 1.15


def test_brief_parses_trim_audio_speedup_with_default():
    """FB2: TrimConfig.audio_speedup defaults to 1.0; explicit value round-trips."""
    from smm.brief import TrimConfig, _brief_from_dict
    cfg = TrimConfig()
    assert cfg.audio_speedup == 1.0

    import yaml
    minimal = """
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
trim:
  applied: true
  silence_threshold_db: -30.0
  silence_min_s: 0.4
  removed_total_s: 1.5
  audio_speedup: 1.15
"""
    brief = _brief_from_dict(yaml.safe_load(minimal))
    assert brief.trim is not None and brief.trim.audio_speedup == 1.15
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_brief.py::test_brief_parses_heygen_speed_with_default tests/test_smm_brief.py::test_brief_parses_trim_audio_speedup_with_default -v`
Expected: FAIL — fields don't exist.

- [ ] **Step 3: Add `speed` to `HeygenConfig`**

In `src/smm/brief.py`, around line 19-23:

```python
@dataclass
class HeygenConfig:
    avatar_id: str
    voice_id: str
    aspect_ratio: str = "9:16"
    speed: float = 1.0  # FB2: HeyGen-side speech-rate multiplier; 1.0 = no change.
```

- [ ] **Step 4: Add `audio_speedup` to `TrimConfig`**

In `src/smm/brief.py`, around line 41-47:

```python
@dataclass
class TrimConfig:
    applied: bool = False
    silence_threshold_db: float = -30.0
    silence_min_s: float = 0.4
    removed_total_s: float = 0.0
    trimmed_video_path: Optional[str] = None
    retimed_srt_path: Optional[str] = None
    audio_speedup: float = 1.0  # FB2: post-trim atempo filter; 1.0 = no change.
```

- [ ] **Step 5: Confirm `_brief_from_dict` parses both**

`HeygenConfig` and `TrimConfig` already use `**dict` unpacking in `_brief_from_dict`, so the new fields parse automatically as long as the YAML dict has them. No code change needed — the test in step 1 already round-trips through the parser.

- [ ] **Step 6: Run tests to verify pass**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_brief.py -q`
Expected: green. (Also run full SMM suite to catch any cascade: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_*.py -q`. Should be 379 passed + 4 skipped — 377 from Stream 1 + 2 new.)

- [ ] **Step 7: Commit**

```bash
git add src/smm/brief.py tests/test_smm_brief.py
git commit -m "feat(smm): HeygenConfig.speed + TrimConfig.audio_speedup schema fields (FB2 T1)"
```

---

### Task 2: HeyGen `speed` parameter wiring

**Files:**
- Modify: `src/smm/heygen/client.py` (`_build_create_payload` signature, `render` signature)
- Modify: `tests/test_smm_heygen_client.py`
- Create: `tests/integration/test_smm_heygen_speed_real.py` (RUN_EXTERNAL=1 gated)

- [ ] **Step 1: Write the failing payload test**

Append to `tests/test_smm_heygen_client.py`:

```python
def test_build_create_payload_omits_speed_when_default():
    """FB2: speed=1.0 means no change; payload must NOT include `speed`
    so older HeyGen API versions don't see an unknown field."""
    from smm.heygen.client import _build_create_payload
    p = _build_create_payload(
        script="hello", avatar_id="a", voice_id="v",
        aspect_ratio="9:16", resolution="1080p",
    )
    assert "speed" not in p


def test_build_create_payload_includes_speed_when_non_default():
    """FB2: speed != 1.0 injects a top-level `speed` field as float."""
    from smm.heygen.client import _build_create_payload
    p = _build_create_payload(
        script="hello", avatar_id="a", voice_id="v",
        aspect_ratio="9:16", resolution="1080p",
        speed=1.15,
    )
    assert p["speed"] == 1.15
```

- [ ] **Step 2: Run to verify failure**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_heygen_client.py::test_build_create_payload_omits_speed_when_default tests/test_smm_heygen_client.py::test_build_create_payload_includes_speed_when_non_default -v`
Expected: FAIL — `_build_create_payload` doesn't accept `speed` kwarg.

- [ ] **Step 3: Update `_build_create_payload`**

In `src/smm/heygen/client.py`, lines 39-62:

```python
def _build_create_payload(
    *,
    script: str,
    avatar_id: str,
    voice_id: str,
    aspect_ratio: str,
    resolution: str,
    speed: float = 1.0,
) -> dict:
    if not script.strip():
        raise ValueError("script must be a non-empty string")
    if not avatar_id.strip():
        raise ValueError("avatar_id must be a non-empty string")
    if not voice_id.strip():
        raise ValueError("voice_id must be a non-empty string")
    payload = {
        "type": "avatar",
        "avatar_id": avatar_id,
        "voice_id": voice_id,
        "script": script,
        "output_format": "mp4",
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "caption": {"file_format": "srt"},
    }
    # Only inject `speed` when non-default — preserves backward compat with
    # any HeyGen API tier that doesn't recognize the field.
    if speed != 1.0:
        payload["speed"] = float(speed)
    return payload
```

- [ ] **Step 4: Update `render` signature to accept + thread `speed`**

In `src/smm/heygen/client.py`, lines 210-242:

```python
def render(
    script: str,
    avatar_id: str,
    voice_id: str,
    out_dir: Path,
    *,
    aspect_ratio: str = "9:16",
    resolution: str = "1080p",
    speed: float = 1.0,
) -> HeygenArtifacts:
    """Render a HeyGen avatar speaking the script.

    speed: speech-rate multiplier (1.0 = default). Passed to HeyGen's v3
    payload as a top-level field; honored on TTS-driven avatars, may be
    ignored on avatar_iv engines (which play a pre-recorded loop).

    [... existing docstring continues ...]
    """
    # ... unchanged code through `payload =` ...
    payload = _build_create_payload(
        script=script, avatar_id=avatar_id, voice_id=voice_id,
        aspect_ratio=aspect_ratio, resolution=resolution,
        speed=speed,
    )
    # ... rest unchanged ...
```

- [ ] **Step 5: Run unit tests**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_heygen_client.py -q`
Expected: green.

- [ ] **Step 6: Add the gated real-API smoke**

Create `tests/integration/test_smm_heygen_speed_real.py`:

```python
"""FB2: real-API smoke that HeyGen's `speed` field actually shortens output.

Gated by RUN_EXTERNAL=1 + HEYGEN_API_KEY env var. Skipped by default.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

requires_external = pytest.mark.skipif(
    os.environ.get("RUN_EXTERNAL") != "1" or not os.environ.get("HEYGEN_API_KEY"),
    reason="RUN_EXTERNAL=1 + HEYGEN_API_KEY required",
)


@requires_external
def test_heygen_speed_actually_speeds_audio(tmp_path):
    """speed=1.15 should produce a video ~13% shorter than speed=1.0 for the same script.

    Uses a short script (~5s baseline) so the test runs in ~3 minutes total
    (2 HeyGen renders × ~90s each). Tolerance ±5% to absorb HeyGen's
    natural output-length jitter.
    """
    from smm.heygen.client import render
    from smm.heygen.defaults import DEFAULT_AVATAR_ID, DEFAULT_VOICE_ID

    if not (DEFAULT_AVATAR_ID and DEFAULT_VOICE_ID):
        pytest.skip("DEFAULT_AVATAR_ID / DEFAULT_VOICE_ID not configured")

    script = "Red and black look bold and elegant together."

    base = render(script, DEFAULT_AVATAR_ID, DEFAULT_VOICE_ID, tmp_path / "base")
    fast = render(script, DEFAULT_AVATAR_ID, DEFAULT_VOICE_ID, tmp_path / "fast",
                  speed=1.15)

    ratio = fast.duration_s / base.duration_s
    # Expected ~0.87 (1/1.15). Allow ±5% = [0.83, 0.91].
    assert 0.83 <= ratio <= 0.91, (
        f"speed=1.15 produced fast/base ratio={ratio:.3f}, expected ~0.87. "
        f"If avatar_iv engine: HeyGen likely ignored speed; switch to "
        f"TrimConfig.audio_speedup as the fallback."
    )
```

- [ ] **Step 7: Commit**

```bash
git add src/smm/heygen/client.py tests/test_smm_heygen_client.py \
  tests/integration/test_smm_heygen_speed_real.py
git commit -m "feat(smm-heygen): inject speed param into v3 create-payload (FB2 T2)"
```

---

### Task 3: silence_trim `atempo` post-process

**Files:**
- Modify: `src/smm/source_prep/silence_trim.py` (`_build_filter_complex`, `_run_trim_concat`, the SRT-retime helper around line 175-220, `trim_silence`)
- Modify: `tests/test_smm_silence_trim.py`
- Modify: `tests/integration/test_smm_silence_trim_real.py`

- [ ] **Step 1: Write failing unit tests for filter assembly + SRT compression**

Append to `tests/test_smm_silence_trim.py`:

```python
def test_build_filter_complex_with_audio_speedup_appends_atempo():
    """FB2: audio_speedup > 1.0 appends `atempo=X` to the audio filter chain."""
    from smm.source_prep.silence_trim import _build_filter_complex
    fc = _build_filter_complex([(0.0, 1.0), (2.0, 3.0)], audio_speedup=1.15)
    # Audio chain should end with `atempo=1.15[a]`
    assert ",atempo=1.15[a]" in fc
    # Video chain unchanged (atempo is audio-only)
    assert "[0:v]select=" in fc
    assert "atempo" not in fc.split("[0:v]")[1].split("[0:a]")[0]


def test_build_filter_complex_speedup_default_omits_atempo():
    """FB2: audio_speedup=1.0 → no atempo (pass-through)."""
    from smm.source_prep.silence_trim import _build_filter_complex
    fc = _build_filter_complex([(0.0, 1.0)], audio_speedup=1.0)
    assert "atempo" not in fc


def test_trim_silence_rejects_audio_speedup_outside_range(tmp_path):
    """FB2: 0.5x is below 1.0 (slowdown unsupported); 2.5x exceeds atempo's 0.5-2.0."""
    from smm.source_prep.silence_trim import TrimError, trim_silence
    # Use any path; argument validation happens before file checks.
    with pytest.raises(TrimError, match="audio_speedup"):
        trim_silence(
            tmp_path / "in.mp4", tmp_path / "in.srt",
            tmp_path / "out.mp4", tmp_path / "out.srt",
            audio_speedup=0.5,
        )
    with pytest.raises(TrimError, match="audio_speedup"):
        trim_silence(
            tmp_path / "in.mp4", tmp_path / "in.srt",
            tmp_path / "out.mp4", tmp_path / "out.srt",
            audio_speedup=2.5,
        )


def test_retime_srt_with_audio_speedup_compresses_timestamps():
    """FB2: with audio_speedup > 1.0, every cue's start/end divides by speedup."""
    from smm.heygen.srt import SrtCue
    from smm.source_prep.silence_trim import _retime_cues

    # 3-cue SRT, no silence (speech regions span entire timeline).
    cues = [
        SrtCue(index=1, start_s=0.0, end_s=2.0, text="A"),
        SrtCue(index=2, start_s=2.0, end_s=4.0, text="B"),
        SrtCue(index=3, start_s=4.0, end_s=6.0, text="C"),
    ]
    speech_regions = [(0.0, 6.0)]
    retimed, dropped = _retime_cues(cues, speech_regions, audio_speedup=1.15)
    assert dropped == []
    # Original (0.0, 2.0, 4.0, 6.0) → divided by 1.15 → (0.0, 1.739, 3.478, 5.217)
    assert retimed[0].start_s == pytest.approx(0.0, abs=0.001)
    assert retimed[0].end_s == pytest.approx(2.0 / 1.15, abs=0.001)
    assert retimed[1].start_s == pytest.approx(2.0 / 1.15, abs=0.001)
    assert retimed[2].end_s == pytest.approx(6.0 / 1.15, abs=0.001)
```

(Note: `_retime_cues` is the function around line 145-220 of `silence_trim.py` that takes `cues` + `speech_regions` and returns `(retimed, dropped)`. Inspect the actual function name in the file before referencing it in the test — the plan assumes `_retime_cues` but you may find a slightly different name.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_silence_trim.py -k "audio_speedup or atempo or compress" -v`
Expected: 4 FAILs.

- [ ] **Step 3: Update `_build_filter_complex` signature + body**

In `src/smm/source_prep/silence_trim.py`:

```python
def _build_filter_complex(
    speech_regions: list[tuple[float, float]],
    *,
    audio_speedup: float = 1.0,
) -> str:
    """Build the select+aselect+concat filter_complex string.

    audio_speedup > 1.0 appends `atempo={speedup}` to the audio chain so
    the trimmed audio runs faster; the video chain is unaffected.
    """
    expr = "+".join(f"between(t,{s},{e})" for s, e in speech_regions)
    audio_chain = f"[0:a]aselect='{expr}',asetpts=N/SR/TB"
    if audio_speedup != 1.0:
        audio_chain += f",atempo={audio_speedup}"
    return (
        f"[0:v]select='{expr}',setpts=N/FRAME_RATE/TB[v];"
        f"{audio_chain}[a]"
    )
```

- [ ] **Step 4: Update SRT retime helper**

Find the function in `silence_trim.py` (around line 145-220) that retimes cues. Add an `audio_speedup` kwarg and divide each surviving cue's `new_start` and `new_end` by `audio_speedup` just before constructing the new `SrtCue`:

```python
def _retime_cues(
    cues: list[SrtCue],
    speech_regions: list[tuple[float, float]],
    *,
    audio_speedup: float = 1.0,
) -> tuple[list[SrtCue], list[int]]:
    # ... existing body unchanged through the `if new_end <= new_start: ... continue` ...

    # FB2: compress to atempo'd timeline before constructing the new cue.
    if audio_speedup != 1.0:
        new_start = new_start / audio_speedup
        new_end = new_end / audio_speedup

    retimed.append(SrtCue(index=c.index, start_s=new_start, end_s=new_end, text=c.text))
    # ... rest unchanged ...
```

(Substitute the actual function name found in the file. If the function is named differently, follow that name throughout the test + implementation.)

- [ ] **Step 5: Update `trim_silence` to accept + thread `audio_speedup`**

```python
def trim_silence(
    src_video: Path,
    src_srt: Path,
    out_video: Path,
    out_srt: Path,
    *,
    threshold_db: float = -30.0,
    min_silence_s: float = 0.4,
    max_remove_ratio: float = 0.5,
    audio_speedup: float = 1.0,
) -> TrimResult:
    """[... existing docstring ...]

    audio_speedup: post-trim atempo multiplier; must be in [1.0, 2.0]. 1.0 =
    no change. ffmpeg's atempo accepts 0.5-2.0 per pass; we restrict to
    [1.0, 2.0] because FB2 only needs speedups (slowdown is out of scope)
    and we don't chain atempo for >2x.
    """
    if not (1.0 <= audio_speedup <= 2.0):
        raise TrimError(
            f"audio_speedup must be in [1.0, 2.0]; got {audio_speedup}. "
            f"Slowdown (<1.0) is out of FB2 scope; >2.0 needs atempo chaining."
        )
    # ... existing path validation + ffmpeg-trim ...
    # When calling _build_filter_complex and _retime_cues, pass audio_speedup=audio_speedup.
```

- [ ] **Step 6: Update `_run_trim_concat` to thread the speedup down to `_build_filter_complex`**

If `_run_trim_concat` constructs the filter_complex internally, add an `audio_speedup` kwarg and forward it. Otherwise the call site in `trim_silence` already builds the filter_complex string and passes to ffmpeg — wire there.

- [ ] **Step 7: Run unit tests**

Run: `PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_silence_trim.py -q`
Expected: green (all 4 new tests pass + existing tests unaffected).

- [ ] **Step 8: Add the gated `RUN_FFMPEG=1` smoke**

Append to `tests/integration/test_smm_silence_trim_real.py` (or create if it doesn't exist):

```python
@requires_ffmpeg  # whatever skip-marker the file uses for RUN_FFMPEG=1
def test_trim_silence_audio_speedup_shortens_output(tmp_path):
    """FB2: audio_speedup=1.5 produces a trimmed mp4 ~67% the duration of the
    audio_speedup=1.0 trimmed mp4 for the same input."""
    from smm.source_prep.silence_trim import trim_silence
    # ... use the existing fixture brief / sample mp4+srt to feed trim_silence ...
    # Run twice: once with default audio_speedup=1.0, once with audio_speedup=1.5.
    # Assert: ffprobe duration of the 1.5x mp4 is ~ (1.0x duration) / 1.5 ± 5%.
    # Assert: the 1.5x SRT's last cue end_s is ~ (1.0x last cue end_s) / 1.5 ± 5%.
```

(Use the existing fixture brief in `tests/fixtures/smm/`. The test must run only when `RUN_FFMPEG=1` is set — match the existing skip-marker pattern in the file.)

- [ ] **Step 9: Commit**

```bash
git add src/smm/source_prep/silence_trim.py \
  tests/test_smm_silence_trim.py tests/integration/test_smm_silence_trim_real.py
git commit -m "feat(smm-source-prep): atempo audio_speedup in silence_trim (FB2 T3)"
```

---

### Task 4: Orchestrator wiring

**Files:**
- Modify: `src/smm/orchestrator.py`
- Modify: `tests/test_smm_orchestrator.py`

- [ ] **Step 1: Find the HeyGen-render and silence-trim call sites in orchestrator**

Run: `grep -n "heygen.render\|trim_silence\(" src/smm/orchestrator.py | head`

Confirm the exact call signatures. Both should be currently kwarg-style.

- [ ] **Step 2: Write failing test**

Append to `tests/test_smm_orchestrator.py`:

```python
def test_orchestrator_passes_heygen_speed_to_render(monkeypatch, tmp_path):
    """FB2: brief.source.heygen.speed is forwarded to heygen.render(speed=...)."""
    # ... use the orchestrator's existing test pattern (stub heygen.render to
    # capture kwargs; assert the captured `speed` kwarg matches the brief value).


def test_orchestrator_passes_audio_speedup_to_trim_silence(monkeypatch, tmp_path):
    """FB2: brief.trim.audio_speedup is forwarded to trim_silence(audio_speedup=...)."""
    # ... similar pattern.
```

(Inspect existing orchestrator tests for the right monkeypatch + brief-fixture pattern. Follow whatever convention the file uses; do not invent a new test style.)

- [ ] **Step 3: Run tests to verify failure**

`PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_orchestrator.py -k "speed or audio_speedup" -v`
Expected: FAIL.

- [ ] **Step 4: Wire the orchestrator**

In `src/smm/orchestrator.py`, locate the HeyGen-render call and add `speed=brief.source.heygen.speed`. Locate the trim-silence call and add `audio_speedup=brief.trim.audio_speedup if brief.trim else 1.0` (defensive — `brief.trim` can be None for un-trimmed sources).

- [ ] **Step 5: Run tests + cascade**

`PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_orchestrator.py -q`
Expected: green.

- [ ] **Step 6: Commit**

```bash
git add src/smm/orchestrator.py tests/test_smm_orchestrator.py
git commit -m "feat(smm-orchestrator): thread heygen.speed + trim.audio_speedup (FB2 T4)"
```

---

### Task 5: Spec doc updates

**Files:**
- Modify: `src/smm/specs/00-architecture.md`
- Modify: `src/smm/specs/02-heygen-source.md`
- Modify: `src/smm/specs/03-silence-trim.md`

- [ ] **Step 1: Update `00-architecture.md`**

Find the Brief schema reference (`HeygenConfig` and `TrimConfig` definitions in YAML/Python form) and add the two new fields with their defaults + one-line descriptions.

- [ ] **Step 2: Update `02-heygen-source.md`**

In the section describing the HeyGen render API contract, add a paragraph:

> **Speed parameter (FB2, 2026-05-06).** `Source.heygen.speed: float = 1.0` injects a top-level `speed` field into the v3 create-payload when non-default. HeyGen v3 honors this on TTS-driven avatars; avatar_iv engines (pre-recorded playback) ignore it. If your avatar is avatar_iv, use `TrimConfig.audio_speedup` instead.

- [ ] **Step 3: Update `03-silence-trim.md`**

In the section describing `trim_silence` behavior, add:

> **Post-trim atempo (FB2, 2026-05-06).** `TrimConfig.audio_speedup: float = 1.0` (range `[1.0, 2.0]`) appends an `atempo={speedup}` filter to the audio chain after the silence cut. SRT timestamps compress by `1/audio_speedup` so cue ranges still align with the trimmed audio. Use this when HeyGen's `speed` field is ignored (e.g. avatar_iv engines).

- [ ] **Step 4: Commit**

```bash
git add src/smm/specs/00-architecture.md src/smm/specs/02-heygen-source.md \
  src/smm/specs/03-silence-trim.md
git commit -m "docs(smm): FB2 audio-speedup contract in specs (FB2 T5)"
```

---

## Cross-cutting verification (after T5 commit)

- [ ] **Run the full smm test suite:**

```bash
PYTHONPATH=.:src .venv/bin/pytest tests/test_smm_*.py tests/integration/test_smm_*.py -q
```

Expected: 377 + N new tests passed, 4 + 1 (HeyGen smoke) + 1 (atempo smoke) skipped without `RUN_FFMPEG=1`/`RUN_EXTERNAL=1`.

- [ ] **Branch shape sanity check:**

```bash
git status                         # clean
git log --oneline main..HEAD       # 5 commits (T1-T5)
git diff main..HEAD --stat         # files match the file structure section
```

- [ ] **Hand off to superpowers:code-reviewer for cross-cutting review.**

---

## Self-review checks (run before dispatching the implementer)

**Spec coverage:**
- HeyGen-side speed → T1 schema + T2 implementation. ✓
- atempo-side audio_speedup → T1 schema + T3 implementation. ✓
- Orchestrator wiring → T4. ✓
- Spec doc updates → T5. ✓
- RUN_EXTERNAL=1 + RUN_FFMPEG=1 smokes for both knobs. ✓

**Placeholder scan:** `_retime_cues` function name in T3 step 1 + step 4 is *assumed* — implementer must verify against the actual function name in `silence_trim.py:145-220`. Same for T4 — exact orchestrator call sites must be confirmed before editing. These are pre-implementation checks, not placeholders in the produced code.

**Type / signature consistency:**
- `HeygenConfig.speed: float = 1.0` (T1) → `_build_create_payload(..., speed: float = 1.0)` (T2) → `render(..., speed: float = 1.0)` (T2) → orchestrator passes `brief.source.heygen.speed` (T4). Chain is consistent. ✓
- `TrimConfig.audio_speedup: float = 1.0` (T1) → `trim_silence(..., audio_speedup: float = 1.0)` (T3) → orchestrator passes `brief.trim.audio_speedup` (T4). ✓
- `_build_filter_complex` adds keyword-only `audio_speedup` to keep signature backward-compatible. ✓

**Open questions / risks:**
- HeyGen v3's `speed` field exists per common-knowledge convention but is not documented in the repo. The unit test exercises payload assembly only; the RUN_EXTERNAL smoke will tell us if HeyGen actually honors it. If the smoke fails on avatar_iv (likely), the field is ignored silently — exactly what the two-knob design accommodates.
- `atempo=1.15` shifts the audio pitch slightly upward (atempo preserves pitch only when bypassed by chunked resampling internally; the result is acceptable for speech but a careful listener will hear it). This is documented behavior of ffmpeg's atempo — no fix needed.
- The SRT retime test uses an exact-match-with-tolerance assertion. If `_retime_cues`'s function name differs from this plan, the test will need to be re-pointed — flagged as a pre-implementation check.

---

## Execution

After this plan is reviewed:
- **Branch:** `git checkout -b smm-fb2-speedup main`.
- **Sub-skill:** superpowers:subagent-driven-development with sonnet for the implementer.
- **Quota fallback:** if subagent quota hits, fall back to direct execution + spec-compliance subagent only.
- **Final review:** superpowers:code-reviewer cross-cutting pass before merge.
- **Memory updates:** `project_color_combos_smm.md` (note FB2 landing) + new session handoff.
