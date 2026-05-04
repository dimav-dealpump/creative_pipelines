# SMM sub-spec 03 — Silence trim + SRT re-time

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut silent gaps from the HeyGen-rendered `source.mp4` and re-time the sidecar SRT in lockstep, so downstream extractor + compositor see a tighter timeline that still satisfies the 1-based cue contract.

**Architecture:** Pre-cut + re-time pipeline (option (a) from spec). One ffmpeg pass detects silence (`silencedetect` filter, stderr-parsed), one ffmpeg pass concatenates speech regions (`select` + `aselect` filter_complex), one Python pass re-times surviving SRT cues by subtracting cumulative removed silence. Cues entirely inside silence are dropped (rare for HeyGen); cues partially overlapping silence are clipped to the speech region (preserves cue count and the 1-based index contract used by the extractor).

**Tech Stack:** Python 3.11, ffmpeg/ffprobe (subprocess), pytest with monkeypatch for subprocess mocking, gated `RUN_FFMPEG=1` for real-binary integration smoke.

---

## File Structure

**Create:**
- `src/smm/source_prep/silence_trim.py` — public `trim_silence()` + `TrimResult` + `TrimError` + 4 private helpers
- `tests/test_smm_silence_trim.py` — unit tests (mocked subprocess)
- `tests/integration/test_smm_silence_trim_real.py` — gated `RUN_FFMPEG=1` integration test
- `tests/fixtures/smm/silence_trim/silencedetect_two_regions.txt` — canned ffmpeg stderr fixture
- `tests/fixtures/smm/silence_trim/silencedetect_no_silence.txt` — canned stderr fixture (no silence)
- `tests/fixtures/smm/silence_trim/silencedetect_trailing_open.txt` — canned stderr (silence at end of file, no matching silence_end)

**Modify:**
- `src/smm/heygen/srt.py` — add `write_srt(cues, path)` helper used both by `silence_trim` and by future modules. Keep next to `parse_srt` for symmetry.
- `src/smm/specs/03-silence-trim.md` — append `**Status:** implemented YYYY-MM-DD`; refresh API to match `TrimResult` carrying paths.

**Decisions locked in (from Q&A on 2026-05-04):**
1. `TrimResult` carries the output paths as well as the metrics (self-describing, parallel to `HeygenArtifacts`).
2. Test file naming follows `test_smm_*` convention.
3. Cues partially overlapping silence are **clipped** to the speech region; cues entirely inside silence are **dropped**. Cue count may shrink, but surviving cues keep their original 1-based indices intact (renumbering would break downstream `cue_range` references).
4. Integration fixture is generated at test-collect time via `ffmpeg -lavfi`; gated behind `RUN_FFMPEG=1`.
5. Codec: `-c:v libx264 -c:a aac` per spec, no extra flags.
6. Trust spec defaults (`threshold_db=-30`, `min_silence_s=0.4`); tune later if smoke fails.
7. `>50%` of input removed → hard fail with `TrimError`. Override via `max_remove_ratio` kwarg.
8. No audio stream → raise `TrimError` early (probed up-front via ffprobe).

**Conventions inherited from sub-spec 02 (HeyGen client):**
- `subprocess.run(check=True, timeout=30)` for short ffmpeg/ffprobe one-shots; wrap exceptions as the module's custom error.
- Atomic writes via `.tmp` + `os.replace`.
- Frozen dataclasses for value objects.
- No bare `assert` — raise `ValueError` or `TrimError`.
- Lazy-bind any `sleep_fn=None` defaults inside the function body (sub-spec 02 caught a bug where `sleep_fn=time.sleep` bound at import made `monkeypatch.setattr("time.sleep", ...)` a no-op).
- Tests run via `PYTHONPATH=src python -m pytest`; no docker compose.

---

## Task 1: Skeleton — errors, TrimResult, write_srt, silencedetect parser

**Files:**
- Create: `src/smm/source_prep/silence_trim.py`
- Modify: `src/smm/heygen/srt.py` (append `write_srt`)
- Create: `tests/test_smm_silence_trim.py`
- Create: `tests/fixtures/smm/silence_trim/silencedetect_two_regions.txt`
- Create: `tests/fixtures/smm/silence_trim/silencedetect_no_silence.txt`
- Create: `tests/fixtures/smm/silence_trim/silencedetect_trailing_open.txt`

- [ ] **Step 1: Create the canned ffmpeg stderr fixtures**

`tests/fixtures/smm/silence_trim/silencedetect_two_regions.txt`:
```
ffmpeg version 6.0 Copyright (c) 2000-2023 the FFmpeg developers
  Stream #0:0: Audio: aac, 44100 Hz, mono, fltp, 128 kb/s
[silencedetect @ 0x7f8a4c00] silence_start: 4.000000
[silencedetect @ 0x7f8a4c00] silence_end: 5.000000 | silence_duration: 1.000000
[silencedetect @ 0x7f8a4c00] silence_start: 7.500000
[silencedetect @ 0x7f8a4c00] silence_end: 8.200000 | silence_duration: 0.700000
size=     N/A time=00:00:10.00 bitrate=N/A speed= 100x
```

`tests/fixtures/smm/silence_trim/silencedetect_no_silence.txt`:
```
ffmpeg version 6.0 Copyright (c) 2000-2023 the FFmpeg developers
  Stream #0:0: Audio: aac, 44100 Hz, mono, fltp, 128 kb/s
size=     N/A time=00:00:10.00 bitrate=N/A speed= 100x
```

`tests/fixtures/smm/silence_trim/silencedetect_trailing_open.txt`:
```
ffmpeg version 6.0 Copyright (c) 2000-2023 the FFmpeg developers
  Stream #0:0: Audio: aac, 44100 Hz, mono, fltp, 128 kb/s
[silencedetect @ 0x7f8a4c00] silence_start: 8.500000
size=     N/A time=00:00:10.00 bitrate=N/A speed= 100x
```

- [ ] **Step 2: Write failing tests for the silencedetect parser and write_srt helper**

`tests/test_smm_silence_trim.py`:
```python
"""Unit tests for src/smm/source_prep/silence_trim.py.

All tests use canned fixtures or monkeypatched subprocess. Real-ffmpeg
integration lives in tests/integration/test_smm_silence_trim_real.py.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from smm.heygen.srt import SrtCue, parse_srt, write_srt
from smm.source_prep.silence_trim import (
    TrimError,
    TrimResult,
    parse_silencedetect_stderr,
)

FIXTURES = Path(__file__).parent / "fixtures" / "smm" / "silence_trim"


# -- silencedetect stderr parser --------------------------------------------

def test_parse_silencedetect_two_regions():
    stderr = (FIXTURES / "silencedetect_two_regions.txt").read_text()
    regions = parse_silencedetect_stderr(stderr, total_duration_s=10.0)
    assert regions == [(4.0, 5.0), (7.5, 8.2)]


def test_parse_silencedetect_no_silence():
    stderr = (FIXTURES / "silencedetect_no_silence.txt").read_text()
    assert parse_silencedetect_stderr(stderr, total_duration_s=10.0) == []


def test_parse_silencedetect_trailing_open_uses_total_duration():
    """silence_start without matching silence_end → silence runs to EOF."""
    stderr = (FIXTURES / "silencedetect_trailing_open.txt").read_text()
    regions = parse_silencedetect_stderr(stderr, total_duration_s=10.0)
    assert regions == [(8.5, 10.0)]


def test_parse_silencedetect_invalid_orders_raise():
    """A silence_end before silence_start is malformed and should raise."""
    bad = (
        "[silencedetect] silence_end: 3.0 | silence_duration: 1.0\n"
        "[silencedetect] silence_start: 5.0\n"
    )
    with pytest.raises(TrimError):
        parse_silencedetect_stderr(bad, total_duration_s=10.0)


# -- write_srt round-trip ---------------------------------------------------

def test_write_srt_roundtrip(tmp_path):
    cues = [
        SrtCue(index=1, start_s=0.0, end_s=1.5, text="Hello world"),
        SrtCue(index=2, start_s=2.0, end_s=3.25, text="Line two\nwith newline"),
    ]
    out = tmp_path / "out.srt"
    write_srt(cues, out)
    parsed = parse_srt(out)
    assert parsed == cues


def test_write_srt_empty_raises(tmp_path):
    with pytest.raises(ValueError):
        write_srt([], tmp_path / "x.srt")
```

- [ ] **Step 3: Run tests to confirm import failures**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_silence_trim.py -v`
Expected: collection ImportError on `smm.source_prep.silence_trim` and `write_srt`.

- [ ] **Step 4: Implement silence_trim.py skeleton + parse_silencedetect_stderr**

`src/smm/source_prep/silence_trim.py`:
```python
"""Silence-trim transformation for HeyGen-rendered source.mp4 + sidecar SRT.

Public API:
    trim_silence(src_video, src_srt, out_video, out_srt, *, threshold_db,
                 min_silence_s, max_remove_ratio) -> TrimResult

Pipeline:
    1. Probe input duration (ffprobe).
    2. Run ffmpeg silencedetect; parse stderr for [silence_start, silence_end] pairs.
    3. Invert silence regions to speech regions clipped to [0, duration].
    4. Sanity-check: removed_total_s / duration must not exceed max_remove_ratio.
    5. Run ffmpeg select+aselect+concat to emit trimmed mp4.
    6. Re-time SRT cues against the speech regions; drop cues entirely inside
       silence; clip cues that partially overlap.
    7. Write retimed SRT atomically.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from smm.heygen.srt import SrtCue, parse_srt, write_srt


class TrimError(RuntimeError):
    """Raised on silence-trim failures (ffmpeg, no audio, sanity-check fail, malformed stderr)."""


@dataclass(frozen=True)
class TrimResult:
    """Output of trim_silence(). All paths absolute."""

    out_video: Path
    out_srt: Path
    removed_total_s: float
    speech_regions: list[tuple[float, float]]  # in original input timeline
    new_duration_s: float
    dropped_cue_indices: list[int]  # 1-based cue indices dropped (rare for HeyGen)


_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?\d+\.?\d*)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*(-?\d+\.?\d*)")


def parse_silencedetect_stderr(
    stderr: str, *, total_duration_s: float
) -> list[tuple[float, float]]:
    """Parse ffmpeg `-af silencedetect` stderr into (start, end) tuples.

    A trailing `silence_start` without a matching `silence_end` (silence at
    EOF) is closed at total_duration_s. Raises TrimError if the stream of
    events is malformed (e.g. silence_end before any silence_start).
    """
    events: list[tuple[str, float]] = []
    for line in stderr.splitlines():
        m = _SILENCE_START_RE.search(line)
        if m:
            events.append(("start", float(m.group(1))))
            continue
        m = _SILENCE_END_RE.search(line)
        if m:
            events.append(("end", float(m.group(1))))

    regions: list[tuple[float, float]] = []
    open_start: float | None = None
    for kind, t in events:
        if kind == "start":
            if open_start is not None:
                raise TrimError(
                    f"silencedetect: unexpected silence_start at {t} "
                    f"while previous region (started {open_start}) still open"
                )
            open_start = t
        else:  # "end"
            if open_start is None:
                raise TrimError(
                    f"silencedetect: silence_end at {t} with no preceding silence_start"
                )
            if t < open_start:
                raise TrimError(
                    f"silencedetect: silence_end ({t}) before silence_start ({open_start})"
                )
            regions.append((open_start, t))
            open_start = None

    if open_start is not None:
        # Trailing silence at EOF — close at total duration.
        regions.append((open_start, total_duration_s))
    return regions
```

- [ ] **Step 5: Add write_srt to src/smm/heygen/srt.py**

Append to `src/smm/heygen/srt.py`:
```python
def _format_timestamp(t_s: float) -> str:
    """Seconds → `HH:MM:SS,mmm`. Negative times raise ValueError."""
    if t_s < 0:
        raise ValueError(f"timestamp must be non-negative, got {t_s}")
    total_ms = round(t_s * 1000)
    h, rem = divmod(total_ms, 3600 * 1000)
    m, rem = divmod(rem, 60 * 1000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: list[SrtCue], path: Path) -> None:
    """Serialize cues to UTF-8 SRT at `path`. Atomic via .tmp + replace.

    Cue indices are written as-is (1-based by convention). Empty cue list raises.
    """
    if not cues:
        raise ValueError("write_srt: cues must be non-empty")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for c in cues:
        if c.end_s < c.start_s:
            raise ValueError(
                f"cue {c.index}: end ({c.end_s}) before start ({c.start_s})"
            )
        blocks.append(
            f"{c.index}\n"
            f"{_format_timestamp(c.start_s)} --> {_format_timestamp(c.end_s)}\n"
            f"{c.text}\n"
        )
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(blocks), encoding="utf-8")
    tmp.replace(path)
```

- [ ] **Step 6: Run tests; confirm all 6 pass**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_silence_trim.py -v`
Expected: 6 passed (3 parser tests, 1 malformed-stderr test, 2 write_srt tests).

- [ ] **Step 7: Commit**

```bash
git add src/smm/source_prep/silence_trim.py src/smm/heygen/srt.py \
        tests/test_smm_silence_trim.py tests/fixtures/smm/silence_trim/
git commit -m "feat(smm-silence-trim): TrimError + TrimResult + silencedetect parser + write_srt"
```

---

## Task 2: invert_to_speech_regions

**Files:**
- Modify: `src/smm/source_prep/silence_trim.py` (add `invert_to_speech_regions`)
- Modify: `tests/test_smm_silence_trim.py` (add tests)

- [ ] **Step 1: Write failing tests**

Append to `tests/test_smm_silence_trim.py`:
```python
from smm.source_prep.silence_trim import invert_to_speech_regions


# -- speech-region inversion ------------------------------------------------

def test_invert_no_silence_returns_full_range():
    assert invert_to_speech_regions([], 10.0) == [(0.0, 10.0)]


def test_invert_silence_in_middle():
    assert invert_to_speech_regions([(4.0, 5.0)], 10.0) == [
        (0.0, 4.0), (5.0, 10.0),
    ]


def test_invert_silence_at_start():
    assert invert_to_speech_regions([(0.0, 2.0)], 10.0) == [(2.0, 10.0)]


def test_invert_silence_at_end():
    assert invert_to_speech_regions([(8.0, 10.0)], 10.0) == [(0.0, 8.0)]


def test_invert_multiple_silences():
    silences = [(1.0, 2.0), (4.0, 5.0), (7.0, 8.5)]
    assert invert_to_speech_regions(silences, 10.0) == [
        (0.0, 1.0), (2.0, 4.0), (5.0, 7.0), (8.5, 10.0),
    ]


def test_invert_silence_covers_entire_video_returns_empty():
    assert invert_to_speech_regions([(0.0, 10.0)], 10.0) == []


def test_invert_adjacent_silences_merged_implicitly():
    """Adjacent silences (end_a == start_b) collapse the speech gap to empty."""
    # invert([(0, 2), (2, 4)], 10) → [(4, 10)] (the (2, 2) zero-length gap is dropped)
    assert invert_to_speech_regions([(0.0, 2.0), (2.0, 4.0)], 10.0) == [(4.0, 10.0)]


def test_invert_rejects_unsorted_or_overlapping():
    with pytest.raises(TrimError):
        invert_to_speech_regions([(5.0, 6.0), (4.0, 4.5)], 10.0)
    with pytest.raises(TrimError):
        invert_to_speech_regions([(2.0, 5.0), (4.0, 6.0)], 10.0)


def test_invert_rejects_silence_past_duration():
    with pytest.raises(TrimError):
        invert_to_speech_regions([(8.0, 11.0)], 10.0)
```

- [ ] **Step 2: Run tests to confirm import failure**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_silence_trim.py -v -k invert`
Expected: ImportError on `invert_to_speech_regions`.

- [ ] **Step 3: Implement**

Append to `src/smm/source_prep/silence_trim.py`:
```python
def invert_to_speech_regions(
    silence_regions: list[tuple[float, float]],
    total_duration_s: float,
) -> list[tuple[float, float]]:
    """Return [0, total_duration] minus the silence regions.

    silence_regions must be sorted ascending and non-overlapping; raises
    TrimError otherwise. Zero-length speech gaps (adjacent silences) are
    omitted from the output.
    """
    prev_end = 0.0
    for start, end in silence_regions:
        if start < prev_end:
            raise TrimError(
                f"silence regions must be sorted and non-overlapping; "
                f"saw start={start} after previous end={prev_end}"
            )
        if end > total_duration_s + 1e-6:
            raise TrimError(
                f"silence region ({start}, {end}) extends past total_duration_s={total_duration_s}"
            )
        prev_end = end

    result: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in silence_regions:
        if start > cursor:
            result.append((cursor, start))
        cursor = end
    if cursor < total_duration_s:
        result.append((cursor, total_duration_s))
    return result
```

- [ ] **Step 4: Run tests; confirm 9 new tests pass**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_silence_trim.py -v -k invert`
Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/source_prep/silence_trim.py tests/test_smm_silence_trim.py
git commit -m "feat(smm-silence-trim): invert silence regions to speech regions"
```

---

## Task 3: retime_cues — re-time, clip, drop

**Files:**
- Modify: `src/smm/source_prep/silence_trim.py` (add `retime_cues`)
- Modify: `tests/test_smm_silence_trim.py` (add tests)

- [ ] **Step 1: Write failing tests**

Append to `tests/test_smm_silence_trim.py`:
```python
from smm.source_prep.silence_trim import retime_cues


# -- cue re-timing ----------------------------------------------------------

def _cue(idx: int, start: float, end: float, text: str = "x") -> SrtCue:
    return SrtCue(index=idx, start_s=start, end_s=end, text=text)


def test_retime_cues_simple_shift_after_silence():
    """Cue starts after a 1s silence → both timestamps shift back by 1s."""
    cues = [_cue(1, 5.0, 6.0)]
    speech = [(0.0, 4.0), (5.0, 10.0)]  # 1s silence at [4, 5]
    retimed, dropped = retime_cues(cues, speech)
    assert dropped == []
    assert len(retimed) == 1
    assert retimed[0].index == 1
    assert retimed[0].start_s == pytest.approx(4.0)
    assert retimed[0].end_s == pytest.approx(5.0)
    assert retimed[0].text == "x"


def test_retime_cues_no_silence_passthrough():
    cues = [_cue(1, 0.5, 1.0), _cue(2, 1.5, 2.0)]
    speech = [(0.0, 10.0)]
    retimed, dropped = retime_cues(cues, speech)
    assert dropped == []
    assert retimed == cues


def test_retime_cues_inside_silence_is_dropped():
    cues = [
        _cue(1, 0.5, 1.0),
        _cue(2, 4.2, 4.8),  # entirely inside silence [4, 5]
        _cue(3, 6.0, 7.0),
    ]
    speech = [(0.0, 4.0), (5.0, 10.0)]
    retimed, dropped = retime_cues(cues, speech)
    assert dropped == [2]
    assert [c.index for c in retimed] == [1, 3]
    # cue 1 untouched (before silence)
    assert retimed[0].start_s == pytest.approx(0.5)
    assert retimed[0].end_s == pytest.approx(1.0)
    # cue 3 shifts back by 1.0s (cumulative silence before it = 1)
    assert retimed[1].start_s == pytest.approx(5.0)
    assert retimed[1].end_s == pytest.approx(6.0)


def test_retime_cues_overlapping_silence_is_clipped():
    """Cue spanning a gap → clipped to the speech region around it.

    Cue [3.5, 5.5] with silence [4, 5]:
      - start 3.5 is in speech region (0,4) — no shift before, becomes 3.5
      - end 5.5 is in speech region (5,10) — shift back by 1.0s, becomes 4.5
    """
    cues = [_cue(1, 3.5, 5.5)]
    speech = [(0.0, 4.0), (5.0, 10.0)]
    retimed, dropped = retime_cues(cues, speech)
    assert dropped == []
    assert len(retimed) == 1
    assert retimed[0].index == 1
    assert retimed[0].start_s == pytest.approx(3.5)
    assert retimed[0].end_s == pytest.approx(4.5)


def test_retime_cues_starting_in_silence_clipped_to_speech_start():
    """Cue starting inside silence → start clipped forward to next speech region."""
    cues = [_cue(1, 4.5, 6.0)]  # starts in silence [4,5], ends in speech [5,10]
    speech = [(0.0, 4.0), (5.0, 10.0)]
    retimed, dropped = retime_cues(cues, speech)
    assert dropped == []
    # start clipped to 5.0; new timeline: 5.0 - 1.0 = 4.0
    # end 6.0 - 1.0 = 5.0
    assert retimed[0].start_s == pytest.approx(4.0)
    assert retimed[0].end_s == pytest.approx(5.0)


def test_retime_cues_preserves_original_index_after_drop():
    """Surviving cues keep original 1-based indices (extractor cue_range contract)."""
    cues = [_cue(1, 0.5, 1.0), _cue(2, 4.2, 4.8), _cue(3, 6.0, 7.0)]
    speech = [(0.0, 4.0), (5.0, 10.0)]
    retimed, _ = retime_cues(cues, speech)
    assert [c.index for c in retimed] == [1, 3]  # NOT renumbered to [1, 2]
```

- [ ] **Step 2: Run tests to confirm import failure**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_silence_trim.py -v -k retime`
Expected: ImportError on `retime_cues`.

- [ ] **Step 3: Implement**

Append to `src/smm/source_prep/silence_trim.py` (no new imports — `SrtCue` is already imported at module top from Task 1):
```python
def _shift_to_new_timeline(t_s: float, speech_regions: list[tuple[float, float]]) -> float | None:
    """Map an original-timeline timestamp into the trimmed timeline.

    Returns None if t_s falls inside a silence region (no speech region contains it).
    Otherwise returns t_s minus the cumulative silence before t_s.
    """
    cumulative_speech = 0.0
    for start, end in speech_regions:
        if t_s < start:
            return None  # t_s is in the silence between previous and this region
        if t_s <= end:
            return cumulative_speech + (t_s - start)
        cumulative_speech += end - start
    # t_s is past the last speech region (in trailing silence)
    return None


def retime_cues(
    cues: list[SrtCue],
    speech_regions: list[tuple[float, float]],
) -> tuple[list[SrtCue], list[int]]:
    """Re-time cues onto the trimmed timeline; drop cues fully inside silence.

    Cues partially overlapping silence are clipped: start advances to the next
    speech region's start, end retreats to the previous speech region's end.
    Surviving cues keep their original 1-based indices (the extractor's
    cue_range contract depends on stable indexing).

    Returns (retimed_cues_in_order, dropped_indices_in_order).
    """
    if not speech_regions:
        return [], [c.index for c in cues]

    retimed: list[SrtCue] = []
    dropped: list[int] = []

    # Pre-compute speech-region starts and ends for clipping lookups.
    speech_starts = [s for s, _ in speech_regions]
    speech_ends = [e for _, e in speech_regions]

    for c in cues:
        new_start = _shift_to_new_timeline(c.start_s, speech_regions)
        new_end = _shift_to_new_timeline(c.end_s, speech_regions)

        if new_start is None and new_end is None:
            # Both endpoints in silence (and same silence region) → drop.
            # Edge case: cue spans an entire speech region — handled below.
            spans_speech = any(
                c.start_s <= s and c.end_s >= e for s, e in speech_regions
            )
            if not spans_speech:
                dropped.append(c.index)
                continue

        # Clip start: if in silence, push to start of the next speech region.
        if new_start is None:
            next_start = next((s for s in speech_starts if s >= c.start_s), None)
            if next_start is None or next_start >= c.end_s:
                dropped.append(c.index)
                continue
            new_start = _shift_to_new_timeline(next_start, speech_regions)

        # Clip end: if in silence, pull back to end of the previous speech region.
        if new_end is None:
            prev_end = next(
                (e for e in reversed(speech_ends) if e <= c.end_s), None
            )
            if prev_end is None or prev_end <= c.start_s:
                dropped.append(c.index)
                continue
            new_end = _shift_to_new_timeline(prev_end, speech_regions)

        if new_end <= new_start:
            dropped.append(c.index)
            continue

        retimed.append(SrtCue(
            index=c.index, start_s=new_start, end_s=new_end, text=c.text,
        ))

    return retimed, dropped
```

- [ ] **Step 4: Run tests**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_silence_trim.py -v -k retime`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/source_prep/silence_trim.py tests/test_smm_silence_trim.py
git commit -m "feat(smm-silence-trim): retime SRT cues; clip overlap, drop in-silence"
```

---

## Task 4: subprocess wrappers — silencedetect runner, trim+concat runner, ffprobe helpers

**Files:**
- Modify: `src/smm/source_prep/silence_trim.py` (add `_probe_duration_s`, `_probe_has_audio`, `_run_silencedetect`, `_run_trim_concat`)
- Modify: `tests/test_smm_silence_trim.py` (add subprocess-mock tests)

- [ ] **Step 1: Write failing tests**

Append to `tests/test_smm_silence_trim.py`:
```python
import subprocess
from unittest.mock import MagicMock

from smm.source_prep import silence_trim as st_mod


# -- _probe_duration_s -------------------------------------------------------

def test_probe_duration_parses_ffprobe_output(monkeypatch):
    fake = subprocess.CompletedProcess(args=[], returncode=0, stdout="12.345\n", stderr="")
    monkeypatch.setattr(st_mod.subprocess, "run", lambda *a, **k: fake)
    assert st_mod._probe_duration_s(Path("/x")) == pytest.approx(12.345)


def test_probe_duration_subprocess_error_raises_trim_error(monkeypatch):
    def boom(*a, **k):
        raise subprocess.CalledProcessError(1, "ffprobe", stderr="boom")
    monkeypatch.setattr(st_mod.subprocess, "run", boom)
    with pytest.raises(TrimError):
        st_mod._probe_duration_s(Path("/x"))


def test_probe_duration_non_float_raises(monkeypatch):
    fake = subprocess.CompletedProcess(args=[], returncode=0, stdout="N/A\n", stderr="")
    monkeypatch.setattr(st_mod.subprocess, "run", lambda *a, **k: fake)
    with pytest.raises(TrimError):
        st_mod._probe_duration_s(Path("/x"))


# -- _probe_has_audio --------------------------------------------------------

def test_probe_has_audio_true(monkeypatch):
    fake = subprocess.CompletedProcess(args=[], returncode=0, stdout="audio\n", stderr="")
    monkeypatch.setattr(st_mod.subprocess, "run", lambda *a, **k: fake)
    assert st_mod._probe_has_audio(Path("/x")) is True


def test_probe_has_audio_false_when_empty(monkeypatch):
    fake = subprocess.CompletedProcess(args=[], returncode=0, stdout="\n", stderr="")
    monkeypatch.setattr(st_mod.subprocess, "run", lambda *a, **k: fake)
    assert st_mod._probe_has_audio(Path("/x")) is False


# -- _run_silencedetect ------------------------------------------------------

def test_run_silencedetect_invokes_ffmpeg_with_filter(monkeypatch):
    captured: dict = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        captured["kw"] = kw
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="",
            stderr="[silencedetect] silence_start: 4.0\n"
                   "[silencedetect] silence_end: 5.0 | silence_duration: 1.0\n",
        )
    monkeypatch.setattr(st_mod.subprocess, "run", fake_run)

    regions = st_mod._run_silencedetect(
        Path("/in.mp4"), threshold_db=-30.0, min_silence_s=0.4,
        total_duration_s=10.0,
    )
    assert regions == [(4.0, 5.0)]
    cmd = captured["cmd"]
    assert "ffmpeg" in cmd[0]
    assert "-af" in cmd
    af_idx = cmd.index("-af")
    assert "silencedetect" in cmd[af_idx + 1]
    assert "n=-30" in cmd[af_idx + 1] or "n=-30.0" in cmd[af_idx + 1]
    assert "d=0.4" in cmd[af_idx + 1]
    assert "-f" in cmd and "null" in cmd
    # subprocess kwargs sanity
    assert captured["kw"].get("capture_output") is True
    assert captured["kw"].get("text") is True
    assert captured["kw"].get("check") is True
    assert captured["kw"].get("timeout") == 60


def test_run_silencedetect_propagates_ffmpeg_failure(monkeypatch):
    def boom(*a, **k):
        raise subprocess.CalledProcessError(1, "ffmpeg", stderr="ffmpeg error")
    monkeypatch.setattr(st_mod.subprocess, "run", boom)
    with pytest.raises(TrimError):
        st_mod._run_silencedetect(
            Path("/in.mp4"), threshold_db=-30.0, min_silence_s=0.4,
            total_duration_s=10.0,
        )


# -- _run_trim_concat --------------------------------------------------------

def test_run_trim_concat_builds_select_filter(monkeypatch, tmp_path):
    captured: dict = {}
    out = tmp_path / "trimmed.mp4"

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        # Production passes the .tmp path as the final argv element; write
        # there so the subsequent .replace() finds it (atomic-write contract).
        Path(cmd[-1]).write_bytes(b"\x00" * 1024)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
    monkeypatch.setattr(st_mod.subprocess, "run", fake_run)

    st_mod._run_trim_concat(
        src=Path("/in.mp4"),
        speech_regions=[(0.0, 4.0), (5.0, 10.0)],
        out=out,
    )
    # Atomic-rename succeeded → final output exists, .tmp gone
    assert out.exists()
    assert not out.with_suffix(".mp4.tmp").exists()
    cmd = captured["cmd"]
    fc_idx = cmd.index("-filter_complex")
    fc = cmd[fc_idx + 1]
    # Filter references both speech regions exactly (substring is the rendered
    # float form so a future format change is caught).
    assert "between(t,0.0,4.0)" in fc
    assert "between(t,5.0,10.0)" in fc
    assert "select=" in fc and "aselect=" in fc
    assert "setpts=" in fc and "asetpts=" in fc
    # Codec flags per spec
    assert "-c:v" in cmd and "libx264" in cmd
    assert "-c:a" in cmd and "aac" in cmd


def test_run_trim_concat_failure_raises(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise subprocess.CalledProcessError(2, "ffmpeg", stderr="bad")
    monkeypatch.setattr(st_mod.subprocess, "run", boom)
    with pytest.raises(TrimError):
        st_mod._run_trim_concat(
            src=Path("/in.mp4"),
            speech_regions=[(0.0, 5.0)],
            out=tmp_path / "out.mp4",
        )


def test_run_trim_concat_rejects_empty_regions(tmp_path):
    with pytest.raises(TrimError):
        st_mod._run_trim_concat(
            src=Path("/in.mp4"), speech_regions=[], out=tmp_path / "out.mp4",
        )
```

- [ ] **Step 2: Run tests; confirm AttributeError on the four helpers**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_silence_trim.py -v -k "probe or run_silence or run_trim"`
Expected: AttributeError on `_probe_duration_s` etc.

- [ ] **Step 3: Implement the four helpers**

Append to `src/smm/source_prep/silence_trim.py` (no new imports — `subprocess` is already imported at module top from Task 1):
```python
def _probe_duration_s(path: Path) -> float:
    """Return duration in seconds via ffprobe. Raises TrimError on failure."""
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise TrimError(f"ffprobe failed for {path}: {e}") from e
    try:
        return float(out.stdout.strip())
    except ValueError as e:
        raise TrimError(
            f"ffprobe gave non-float duration for {path}: {out.stdout!r}"
        ) from e


def _probe_has_audio(path: Path) -> bool:
    """True iff ffprobe reports at least one audio stream."""
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "a",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0",
                str(path),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise TrimError(f"ffprobe (audio probe) failed for {path}: {e}") from e
    return bool(out.stdout.strip())


def _run_silencedetect(
    src: Path, *,
    threshold_db: float, min_silence_s: float, total_duration_s: float,
) -> list[tuple[float, float]]:
    """Run ffmpeg silencedetect; return parsed silence regions.

    timeout=60 (silencedetect on a 30s mp4 takes <1s in practice; 60s
    leaves headroom for slow disks / cold filesystem caches).
    """
    af = f"silencedetect=n={threshold_db}dB:d={min_silence_s}"
    try:
        out = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(src),
             "-af", af, "-f", "null", "-"],
            capture_output=True, text=True, check=True, timeout=60,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise TrimError(f"ffmpeg silencedetect failed for {src}: {e}") from e
    return parse_silencedetect_stderr(out.stderr, total_duration_s=total_duration_s)


def _build_filter_complex(speech_regions: list[tuple[float, float]]) -> str:
    """Build the select+aselect+concat filter_complex string.

    Assumes input 0 has at least one video stream and at least one audio
    stream (the [0:v] / [0:a] selectors). HeyGen v3 output guarantees both.
    """
    expr = "+".join(f"between(t,{s},{e})" for s, e in speech_regions)
    return (
        f"[0:v]select='{expr}',setpts=N/FRAME_RATE/TB[v];"
        f"[0:a]aselect='{expr}',asetpts=N/SR/TB[a]"
    )


def _run_trim_concat(
    *, src: Path, speech_regions: list[tuple[float, float]], out: Path,
) -> None:
    """Run ffmpeg select+aselect+concat → re-encoded mp4 at `out`.

    Atomic via .tmp + os.replace. Raises TrimError if speech_regions is
    empty (caller's job to handle the no-speech edge case) or ffmpeg fails.
    """
    if not speech_regions:
        raise TrimError("_run_trim_concat: speech_regions must be non-empty")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    fc = _build_filter_complex(speech_regions)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-nostdin", "-hide_banner",
             "-i", str(src),
             "-filter_complex", fc,
             "-map", "[v]", "-map", "[a]",
             "-c:v", "libx264", "-c:a", "aac",
             str(tmp)],
            capture_output=True, text=True, check=True, timeout=600,
        )
    except (subprocess.SubprocessError, OSError) as e:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise TrimError(f"ffmpeg trim+concat failed for {src}: {e}") from e
    tmp.replace(out)
```

- [ ] **Step 4: Run tests**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_silence_trim.py -v -k "probe or run_silence or run_trim"`
Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/source_prep/silence_trim.py tests/test_smm_silence_trim.py
git commit -m "feat(smm-silence-trim): ffprobe + ffmpeg subprocess wrappers"
```

---

## Task 5: Public trim_silence() — wire it together

**Files:**
- Modify: `src/smm/source_prep/silence_trim.py` (add `trim_silence`)
- Modify: `src/smm/source_prep/__init__.py` (re-export)
- Modify: `tests/test_smm_silence_trim.py` (end-to-end mocked tests)

- [ ] **Step 1: Write failing tests**

Append to `tests/test_smm_silence_trim.py`:
```python
import shutil

from smm.source_prep.silence_trim import trim_silence


# -- trim_silence end-to-end (mocked) ---------------------------------------

@pytest.fixture
def fake_input(tmp_path):
    """Write a placeholder mp4 + 3-cue SRT in tmp_path."""
    src_video = tmp_path / "source.mp4"
    src_srt = tmp_path / "source.srt"
    src_video.write_bytes(b"\x00" * 1024)
    src_srt.write_text(
        "1\n00:00:00,500 --> 00:00:01,000\nCue one\n\n"
        "2\n00:00:06,000 --> 00:00:07,000\nCue two\n\n"
        "3\n00:00:08,500 --> 00:00:09,000\nCue three\n",
        encoding="utf-8",
    )
    return src_video, src_srt


def _patch_pipeline(monkeypatch, *, duration_s, has_audio, silence_regions, new_duration_s):
    monkeypatch.setattr(st_mod, "_probe_has_audio", lambda p: has_audio)
    durations = [duration_s, new_duration_s]
    monkeypatch.setattr(st_mod, "_probe_duration_s", lambda p: durations.pop(0))
    monkeypatch.setattr(
        st_mod, "_run_silencedetect",
        lambda src, *, threshold_db, min_silence_s, total_duration_s: silence_regions,
    )

    def fake_concat(*, src, speech_regions, out):
        out.write_bytes(b"\x00" * 2048)
    monkeypatch.setattr(st_mod, "_run_trim_concat", fake_concat)


def test_trim_silence_end_to_end(monkeypatch, fake_input, tmp_path):
    src_video, src_srt = fake_input
    out_video = tmp_path / "trimmed.mp4"
    out_srt = tmp_path / "retimed.srt"
    _patch_pipeline(
        monkeypatch, duration_s=10.0, has_audio=True,
        silence_regions=[(4.0, 5.0)], new_duration_s=9.0,
    )

    result = trim_silence(src_video, src_srt, out_video, out_srt)

    assert isinstance(result, TrimResult)
    assert result.out_video == out_video
    assert result.out_srt == out_srt
    assert result.removed_total_s == pytest.approx(1.0)
    assert result.new_duration_s == pytest.approx(9.0)
    assert result.speech_regions == [(0.0, 4.0), (5.0, 10.0)]
    assert result.dropped_cue_indices == []
    # Output SRT exists and parses; cue 1 unchanged, cue 2 shifted back 1s
    cues = parse_srt(out_srt)
    assert [c.index for c in cues] == [1, 2, 3]
    assert cues[0].start_s == pytest.approx(0.5)
    assert cues[1].start_s == pytest.approx(5.0)
    assert cues[2].start_s == pytest.approx(7.5)


def test_trim_silence_no_silence_short_circuits(monkeypatch, fake_input, tmp_path):
    src_video, src_srt = fake_input
    out_video = tmp_path / "trimmed.mp4"
    out_srt = tmp_path / "retimed.srt"

    monkeypatch.setattr(st_mod, "_probe_has_audio", lambda p: True)
    monkeypatch.setattr(st_mod, "_probe_duration_s", lambda p: 10.0)
    monkeypatch.setattr(
        st_mod, "_run_silencedetect",
        lambda src, *, threshold_db, min_silence_s, total_duration_s: [],
    )

    def must_not_call(**kw):
        raise AssertionError("_run_trim_concat should not be invoked when no silence")
    monkeypatch.setattr(st_mod, "_run_trim_concat", must_not_call)

    result = trim_silence(src_video, src_srt, out_video, out_srt)

    assert result.removed_total_s == 0.0
    assert result.new_duration_s == pytest.approx(10.0)
    assert result.speech_regions == [(0.0, 10.0)]
    assert result.dropped_cue_indices == []
    # Output files are byte-identical copies of the inputs
    assert out_video.read_bytes() == src_video.read_bytes()
    assert out_srt.read_bytes() == src_srt.read_bytes()


def test_trim_silence_over_threshold_raises(monkeypatch, fake_input, tmp_path):
    src_video, src_srt = fake_input
    _patch_pipeline(
        monkeypatch, duration_s=10.0, has_audio=True,
        silence_regions=[(0.0, 6.0)],  # 60% silence
        new_duration_s=4.0,
    )
    with pytest.raises(TrimError, match="exceeds max_remove_ratio"):
        trim_silence(src_video, src_srt, tmp_path / "x.mp4", tmp_path / "x.srt")


def test_trim_silence_custom_max_remove_ratio_allows_high_silence(monkeypatch, fake_input, tmp_path):
    src_video, src_srt = fake_input
    _patch_pipeline(
        monkeypatch, duration_s=10.0, has_audio=True,
        silence_regions=[(0.0, 6.0)], new_duration_s=4.0,
    )
    result = trim_silence(
        src_video, src_srt, tmp_path / "x.mp4", tmp_path / "x.srt",
        max_remove_ratio=0.9,
    )
    assert result.removed_total_s == pytest.approx(6.0)


def test_trim_silence_no_audio_raises(monkeypatch, fake_input, tmp_path):
    src_video, src_srt = fake_input
    monkeypatch.setattr(st_mod, "_probe_has_audio", lambda p: False)
    monkeypatch.setattr(st_mod, "_probe_duration_s", lambda p: 10.0)
    with pytest.raises(TrimError, match="no audio"):
        trim_silence(src_video, src_srt, tmp_path / "x.mp4", tmp_path / "x.srt")


def test_trim_silence_missing_input_raises(tmp_path):
    with pytest.raises(TrimError, match="src_video"):
        trim_silence(
            tmp_path / "missing.mp4", tmp_path / "x.srt",
            tmp_path / "out.mp4", tmp_path / "out.srt",
        )


def test_trim_silence_missing_srt_raises(tmp_path):
    src = tmp_path / "src.mp4"
    src.write_bytes(b"\x00")
    with pytest.raises(TrimError, match="src_srt"):
        trim_silence(
            src, tmp_path / "missing.srt",
            tmp_path / "out.mp4", tmp_path / "out.srt",
        )
```

- [ ] **Step 2: Run tests; confirm import failure**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_silence_trim.py -v -k trim_silence`
Expected: ImportError on `trim_silence`.

- [ ] **Step 3: Implement trim_silence**

Append to `src/smm/source_prep/silence_trim.py` (no new imports — `shutil`, `parse_srt`, and `write_srt` are already imported at module top from Task 1):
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
) -> TrimResult:
    """Cut silence from src_video and re-time src_srt onto the trimmed timeline.

    Defaults match sub-spec 03: -30dB threshold, 0.4s minimum silence,
    50% maximum removal ratio (above which we raise rather than guess
    the threshold was wrong).

    Raises:
        TrimError: missing inputs, no audio stream, ffmpeg/ffprobe failure,
                   removal ratio exceeds max_remove_ratio, malformed SRT.
    """
    src_video = Path(src_video)
    src_srt = Path(src_srt)
    out_video = Path(out_video)
    out_srt = Path(out_srt)

    if not src_video.is_file():
        raise TrimError(f"src_video does not exist: {src_video}")
    if not src_srt.is_file():
        raise TrimError(f"src_srt does not exist: {src_srt}")
    if not _probe_has_audio(src_video):
        raise TrimError(f"src_video has no audio stream: {src_video}")

    duration_s = _probe_duration_s(src_video)
    silence_regions = _run_silencedetect(
        src_video,
        threshold_db=threshold_db,
        min_silence_s=min_silence_s,
        total_duration_s=duration_s,
    )

    if not silence_regions:
        # No-op fast path: copy inputs to outputs.
        out_video.parent.mkdir(parents=True, exist_ok=True)
        out_srt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_video, out_video)
        shutil.copyfile(src_srt, out_srt)
        return TrimResult(
            out_video=out_video, out_srt=out_srt,
            removed_total_s=0.0,
            speech_regions=[(0.0, duration_s)],
            new_duration_s=duration_s,
            dropped_cue_indices=[],
        )

    speech_regions = invert_to_speech_regions(silence_regions, duration_s)
    removed_total_s = sum(end - start for start, end in silence_regions)
    # `>` not `>=`: spec wording is "removes >50% of duration", so exactly 50% passes.
    if removed_total_s / duration_s > max_remove_ratio:
        raise TrimError(
            f"silencedetect would remove {removed_total_s:.2f}s of {duration_s:.2f}s "
            f"({removed_total_s / duration_s:.1%}) which exceeds max_remove_ratio "
            f"{max_remove_ratio:.1%}; the threshold ({threshold_db} dB) is likely wrong"
        )

    _run_trim_concat(src=src_video, speech_regions=speech_regions, out=out_video)
    new_duration_s = _probe_duration_s(out_video)

    cues = parse_srt(src_srt)
    retimed, dropped = retime_cues(cues, speech_regions)
    if not retimed:
        raise TrimError(
            f"all SRT cues fell into silence regions or were clipped to zero duration; "
            f"original cue count {len(cues)}, dropped {dropped}"
        )
    write_srt(retimed, out_srt)

    return TrimResult(
        out_video=out_video, out_srt=out_srt,
        removed_total_s=removed_total_s,
        speech_regions=speech_regions,
        new_duration_s=new_duration_s,
        dropped_cue_indices=dropped,
    )
```

- [ ] **Step 4: Re-export from src/smm/source_prep/__init__.py**

Read current contents first; if it's empty/auto-generated, write:
```python
"""Source-video pre-processing: matting and silence trimming."""
from smm.source_prep.matte import MatteError, matte_speaker
from smm.source_prep.silence_trim import (
    TrimError,
    TrimResult,
    trim_silence,
)

__all__ = [
    "MatteError", "matte_speaker",
    "TrimError", "TrimResult", "trim_silence",
]
```

If the current file already exports `matte_speaker`, just append the silence_trim entries; preserve any existing imports.

- [ ] **Step 5: Run tests; confirm 7 new tests pass**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_silence_trim.py -v`
Expected: 30+ passed (all unit tests).

Also run the full SMM suite to confirm no regressions in heygen/srt.py from `write_srt` addition:
Run: `PYTHONPATH=src python -m pytest tests/test_smm_*.py -v`
Expected: all green; no regressions.

- [ ] **Step 6: Commit**

```bash
git add src/smm/source_prep/silence_trim.py src/smm/source_prep/__init__.py \
        tests/test_smm_silence_trim.py
git commit -m "feat(smm-silence-trim): public trim_silence() wiring"
```

---

## Task 6: Real-ffmpeg integration test + spec doc + memory update

**Files:**
- Create: `tests/integration/test_smm_silence_trim_real.py`
- Modify: `src/smm/specs/03-silence-trim.md`

- [ ] **Step 1: Write the gated integration test**

`tests/integration/test_smm_silence_trim_real.py`:
```python
"""Real-ffmpeg integration smoke for silence_trim.

Generates a 10s MP4 fixture in tmp_path via ffmpeg lavfi:
    [0, 4)    sine 440Hz at lavfi default amplitude (~-9 dBFS RMS, well above -30 dB threshold)
    [4, 5)    silence (anullsrc)
    [5, 10)   sine 440Hz

Pairs with a hand-written SRT that places one cue in each speech region.
Asserts trim_silence produces ~9s output with cues correctly re-timed.

Gated behind RUN_FFMPEG=1 because lavfi generation + two ffmpeg passes take
2-4 seconds and require ffmpeg/ffprobe on PATH.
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


def _make_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Generate src.mp4 + src.srt with known speech / silence regions."""
    src_video = tmp_path / "src.mp4"
    src_srt = tmp_path / "src.srt"

    # 4s tone, 1s silence, 5s tone via the concat audio filter; black video
    # of matching duration via the color source. Single ffmpeg invocation.
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-filter_complex",
        "sine=frequency=440:sample_rate=44100:duration=4[a0];"
        "anullsrc=r=44100:cl=mono:duration=1[a1];"
        "sine=frequency=440:sample_rate=44100:duration=5[a2];"
        "[a0][a1][a2]concat=n=3:v=0:a=1[aout];"
        # Black video matching audio duration
        "color=c=black:s=320x240:r=25:d=10[vout]",
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(src_video),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)

    src_srt.write_text(
        "1\n00:00:00,500 --> 00:00:03,500\nFirst phrase\n\n"
        "2\n00:00:06,000 --> 00:00:09,000\nSecond phrase\n",
        encoding="utf-8",
    )
    return src_video, src_srt


@requires_ffmpeg
def test_trim_silence_real_ffmpeg(tmp_path):
    from smm.heygen.srt import parse_srt
    from smm.source_prep.silence_trim import TrimResult, trim_silence

    src_video, src_srt = _make_fixture(tmp_path)
    out_video = tmp_path / "trimmed.mp4"
    out_srt = tmp_path / "retimed.srt"

    result = trim_silence(
        src_video, src_srt, out_video, out_srt,
        threshold_db=-30.0, min_silence_s=0.4,
    )

    assert isinstance(result, TrimResult)
    # ~1s of silence removed (exact value within ±0.1 s due to silencedetect granularity)
    assert 0.7 <= result.removed_total_s <= 1.3, result.removed_total_s
    # New duration ~9s
    assert 8.5 <= result.new_duration_s <= 9.5, result.new_duration_s
    # Output files exist and are non-trivial
    assert out_video.is_file() and out_video.stat().st_size > 1000
    assert out_srt.is_file() and out_srt.stat().st_size > 0
    # Cues re-timed: cue 2 should now start ~5.0s (was 6.0s, 1s silence removed before it)
    cues = parse_srt(out_srt)
    assert [c.index for c in cues] == [1, 2]
    assert cues[0].start_s == pytest.approx(0.5, abs=0.2)
    assert 4.7 <= cues[1].start_s <= 5.3, cues[1].start_s
    # No cues dropped (both phrases sit in speech regions)
    assert result.dropped_cue_indices == []
```

- [ ] **Step 2: Run the integration test**

```bash
RUN_FFMPEG=1 PYTHONPATH=src python -m pytest tests/integration/test_smm_silence_trim_real.py -v
```
Expected: 1 passed.

If the test fails on tolerance bounds, log actual values and tighten/relax. Common causes:
- silencedetect rounding (±50ms is normal at -30dB / 0.4s)
- ffmpeg concat re-encode adding ±1 frame at boundaries (40ms at 25fps)

- [ ] **Step 3: Update spec doc**

Edit `src/smm/specs/03-silence-trim.md`:

(a) Add status header right after the opening title line:
```markdown
**Status:** implemented 2026-05-04
```

(b) Replace the `TrimResult` dataclass block in the "Public API" section to match the implemented signature:
```python
@dataclass(frozen=True)
class TrimResult:
    out_video: Path
    out_srt: Path
    removed_total_s: float
    speech_regions: list[tuple[float, float]]
    new_duration_s: float
    dropped_cue_indices: list[int]
```

(c) Append below "Failure surface":
```markdown
## Module layout

- `src/smm/source_prep/silence_trim.py` — `trim_silence`, `TrimResult`, `TrimError`,
  `parse_silencedetect_stderr`, `invert_to_speech_regions`, `retime_cues`
- `src/smm/heygen/srt.py` — adds `write_srt(cues, path)` (atomic, .tmp+rename)
- `tests/test_smm_silence_trim.py` — unit tests (mocked subprocess)
- `tests/integration/test_smm_silence_trim_real.py` — gated `RUN_FFMPEG=1` smoke
```

- [ ] **Step 4: Run the entire SMM unit suite + integration smoke; confirm green**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_*.py -v
RUN_FFMPEG=1 PYTHONPATH=src python -m pytest tests/integration/test_smm_silence_trim_real.py -v
```
Expected: all SMM unit tests green, integration smoke green.

- [ ] **Step 5: Commit**

```bash
git add tests/integration/test_smm_silence_trim_real.py src/smm/specs/03-silence-trim.md
git commit -m "docs(smm-silence-trim): mark sub-spec 03 implemented; add gated integration smoke"
```

---

## Self-Review Checklist (controller runs this before dispatch)

**Spec coverage:**
- [x] Public API `trim_silence(src_video, src_srt, out_video, out_srt, *, threshold_db, min_silence_s)` — covered in Task 5
- [x] `TrimResult` dataclass — covered in Task 1 (extended with `out_video`, `out_srt`, `dropped_cue_indices` per Q&A decision 1)
- [x] `TrimError` exception — Task 1
- [x] silencedetect → parse stderr — Task 1 (parser) + Task 4 (runner)
- [x] Build speech regions (inverse) — Task 2
- [x] Concat speech regions via select+aselect+concat — Task 4 (`_run_trim_concat`)
- [x] Re-time SRT cues — Task 3
- [x] Failure: silencedetect finds no silence → no-op copy — Task 5 fast path + test
- [x] Failure: >50% removed → raise TrimError — Task 5 + test
- [x] Failure: ffmpeg concat fails → raise — Task 4 + test
- [x] Failure: SRT cue inside silence → drop + log warning — Task 3 (drop tested; log left to caller)
- [x] Test list (parser, inversion, simple retime, overlapping, integration) — all covered
- [x] No-audio-stream edge case (Q&A decision 8) — Task 5

**Placeholder scan:**
- [x] No TBD / TODO in any task body
- [x] Every step that produces code shows the code
- [x] Every test step shows the test code

**Type consistency:**
- [x] `TrimResult` shape consistent across Task 1 (definition), Task 5 (construction), Task 6 (spec doc update)
- [x] `_run_silencedetect` keyword args (`threshold_db`, `min_silence_s`, `total_duration_s`) match between Task 4 implementation, Task 4 tests, and Task 5 caller
- [x] `_run_trim_concat` keyword args (`src`, `speech_regions`, `out`) match between Task 4 implementation, Task 4 tests, and Task 5 caller
- [x] `retime_cues` returns `(list[SrtCue], list[int])` consistently in Task 3 implementation, Task 3 tests, and Task 5 caller
- [x] `write_srt(cues, path)` signature consistent between Task 1 implementation, Task 1 test, and Task 5 caller

---

## Test count target

- Task 1: 6 tests (3 parser + 1 malformed + 2 write_srt)
- Task 2: 9 tests (region inversion)
- Task 3: 6 tests (cue re-timing)
- Task 4: 9 tests (probe + silencedetect runner + trim_concat runner)
- Task 5: 7 tests (end-to-end + edge cases)
- **Total unit: 37**
- **Gated integration: 1** (`RUN_FFMPEG=1`)
- **Grand total: 38 tests added**

Pre-merge SMM suite: 213 → ~250 passing + 4 skipped.

---

## Branch + merge strategy

- Branch: `smm-silence-trim` off `main` HEAD `234f082`
- Per-task two-stage review (spec compliance → code quality) via subagent-driven-development
- Final code review over the whole branch before merge
- `--no-ff` merge to main (matches bootstrap/cleanup-v1/cleanup-v2/extractor/heygen pattern)
- Update `~/.claude/projects/.../memory/project_color_combos_smm.md` and add a new session handoff note after merge
