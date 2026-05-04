# SMM Sub-Spec 02 — HeyGen Speaker Source Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement `src/smm/heygen/client.py` — given a script + avatar/voice config, render a HeyGen avatar MP4 plus an SRT sidecar and return a `HeygenArtifacts` value object that downstream stages (silence-trim, RVM matter, compositor) consume. Replaces today's manual upload of `assets/full_sample.mp4`.

**Architecture:** Single public function `render(...) → HeygenArtifacts`. POST to HeyGen v3 `Create Video` with `caption.file_format: "srt"`, poll status every 5 s up to 5 min, download the returned `video_url` and `subtitle_url` to `<out_dir>/source.mp4` and `<out_dir>/source.srt`, then ffprobe the MP4 for duration. All HTTP I/O goes through `httpx.Client` (mockable via `respx` or hand-rolled `MockTransport`). Custom `HeygenError` hierarchy; never bare `assert`. Defaults (avatar/voice/aspect/resolution) live in a small `defaults.py` module so they can be overridden without code edits.

**Tech Stack:** Python 3.11, Poetry, **`httpx ^0.28`** (new direct dep — already pinned at 0.28.1 in `poetry.lock` via `elevenlabs`/`openai`/`google-genai` transitive dependency), pytest, ffprobe subprocess (existing convention from `src/smm/source_prep/matte.py`), dataclasses (frozen).

**Sub-spec:** `src/smm/specs/02-heygen-source.md` (parent: `00-architecture.md`).

**Out of scope (deferred to other sub-specs / future plans):**
- Silence trim (sub-spec 03 — runs *after* this stage).
- Transparent-WebM rendering (`avatar_4` retrain — see project memory `project_heygen_transparent_avatar.md`). When that lands, this module gains an `output_format: "webm_transparent"` branch and downstream RVM matting becomes optional. **Not v1.**
- Avatar/voice listing CLI (the existing `scripts/test_heygen_webm.py --list` continues to serve that purpose).
- Orchestrator wiring (`smm reel` / `smm render-source`) — sub-spec 07.

---

## SRT-sidecar verification — already done

Probe completed 2026-05-04 (memory `project_heygen_v3_srt_sidecar_verified.md`, script `scripts/probe_heygen_srt.py`, saved response `tmp/heygen_srt_probe_response.json`). Field name on the completed status payload is **`subtitle_url`** (flat, no `data` envelope). All 9 tasks below are written against this verified shape; no runtime branching on probe outcome is needed.

---

## File Structure

**New files:**
- `src/smm/heygen/client.py` — `render()`, `HeygenArtifacts`, polling/download helpers.
- `src/smm/heygen/defaults.py` — `DEFAULT_AVATAR_ID`, `DEFAULT_VOICE_ID`, `DEFAULT_ASPECT_RATIO`, `DEFAULT_RESOLUTION`, `POLL_INTERVAL_S`, `POLL_TIMEOUT_S`.
- `src/smm/heygen/errors.py` — `HeygenError` base + four subclasses.
- `src/smm/heygen/_http.py` — thin `httpx.Client` factory + `_load_api_key()` + retry helper. (`_` prefix because it's an internal seam, not public API.)
- `tests/test_smm_heygen_errors.py` — error-hierarchy unit test.
- `tests/test_smm_heygen_defaults.py` — defaults-module unit test.
- `tests/test_smm_heygen_http.py` — `_load_api_key` + retry unit tests (mocked httpx).
- `tests/test_smm_heygen_client.py` — happy/sad-path unit tests for `render()` (mocked httpx + mocked ffprobe).
- `tests/integration/test_smm_heygen_real.py` — gated `RUN_EXTERNAL=1` smoke against the real HeyGen API.
- `tests/fixtures/smm/heygen/create_response.json` — canned POST `/v3/videos` response.
- `tests/fixtures/smm/heygen/status_processing.json` — canned in-progress GET response.
- `tests/fixtures/smm/heygen/status_completed.json` — canned completed GET response with `video_url` + `subtitle_url` (flat shape, mirrors `tmp/heygen_srt_probe_response.json`).
- `tests/fixtures/smm/heygen/status_failed.json` — canned failed GET response.
- `tests/fixtures/smm/heygen/sample.srt` — minimal SRT body served as the `subtitle_url` download.
- `tests/fixtures/smm/heygen/sample.mp4` — copy of `assets/full_sample.mp4` truncated to ~1 s OR a 256-byte stub (real ffprobe is mocked, so any byte payload is fine).

**Modified files:**
- `src/smm/heygen/__init__.py` — re-export public API (`render`, `HeygenArtifacts`, errors).
- `src/smm/paths.py` — add `HEYGEN_RUNS_DIR = ASSETS / "smm" / "runs"` so callers anchor outputs at PROJECT_ROOT.
- `pyproject.toml` — add `httpx = "^0.28"` to `[tool.poetry.dependencies]`.

**Module boundaries:**
- `client.py` is the only file with `render()` (the public API).
- `_http.py` is the only file that imports `httpx` (single seam for mocking + future swap to a real session).
- `defaults.py` has no I/O and no third-party imports.
- `errors.py` is import-cycle-safe (depends on nothing from this package).
- `srt.py` (already exists, parser-only) is **not** modified by this plan; only consumed by smoke tests.

---

## Conventions for this plan

- All `pytest` runs use the project host venv: `PYTHONPATH=src pytest tests/test_smm_heygen_*.py -v`. Do **not** invoke docker compose.
- All new modules begin with `from __future__ import annotations`.
- Commit prefixes: `feat(smm-heygen): ...` / `test(smm-heygen): ...` / `chore(smm-heygen): ...` / `docs(smm-heygen): ...`.
- Mock `httpx` for all unit tests using `httpx.MockTransport` (vendored in httpx, no extra dep). Real-API tests live behind `RUN_EXTERNAL=1`.
- Never use CWD-relative paths in module code — call into `smm.paths` helpers. User-supplied paths in arguments to `render()` are interpreted as the user gave them (Path-like; no implicit anchoring).
- Atomic writes: download to `<target>.tmp` then `os.replace`. Both the MP4 and SRT writers use this pattern.
- Subprocess: for short-lived ffprobe one-shots, use `subprocess.run(..., check=True, timeout=30)`. For long-running ffmpeg pipes, use the `try/finally kill+wait` pattern from `src/smm/source_prep/matte.py:139-146`.
- Custom exceptions extend `HeygenError`; never raise bare `assert` (use `raise ValueError(...)` for argument validation).
- Frozen dataclasses for value objects (`HeygenArtifacts`).

---

## Two-stage review checkpoints

**After every task** (between tasks 1–9), the orchestrating session must run two-stage review per `superpowers:subagent-driven-development`:

1. **Spec-conformance review:** Does the task as committed satisfy the contract section of `src/smm/specs/02-heygen-source.md` that it claims to implement? List any missing/incorrect behaviors against the spec text.
2. **Quality review:** Does the code follow the conventions section above (atomic writes, frozen dataclasses, error hierarchy, no asserts, no CWD paths, ffprobe try/finally)? Are tests genuinely exercising the failure path (not just stubbed to pass)?

Both reviews use the `superpowers:requesting-code-review` skill. Failures must be addressed in a follow-up commit on the same branch before the next task starts.

---

## Task 1: Errors + defaults + http seam (no external behavior)

**Files:**
- Create: `src/smm/heygen/errors.py`
- Create: `src/smm/heygen/defaults.py`
- Create: `src/smm/heygen/_http.py`
- Test: `tests/test_smm_heygen_errors.py`
- Test: `tests/test_smm_heygen_defaults.py`
- Test: `tests/test_smm_heygen_http.py`
- Modify: `pyproject.toml` (add `httpx = "^0.28"`)
- Modify: `src/smm/heygen/__init__.py`

This task lays down the bones without the network behavior. Tests are pure-Python and exercise only argument shapes + error-class inheritance + a single httpx.MockTransport handler.

- [ ] **Step 1: Add `httpx` to pyproject.toml**

Open `pyproject.toml`. Under `[tool.poetry.dependencies]`, add (alphabetical, after `google-auth-oauthlib`):

```toml
httpx = "^0.28"
```

- [ ] **Step 2: Lock and install**

Run: `poetry lock --no-update && poetry install`
Expected: lock file updates only the direct-dep marker for httpx (it was already transitive); no version conflicts.

- [ ] **Step 3: Write the failing errors test**

Create `tests/test_smm_heygen_errors.py`:

```python
"""Unit tests for src/smm/heygen/errors.py."""
from __future__ import annotations


def test_error_hierarchy():
    from smm.heygen.errors import (
        HeygenError,
        HeygenAPIError,
        HeygenPollingTimeoutError,
        HeygenRenderFailedError,
        HeygenDownloadError,
    )
    assert issubclass(HeygenError, RuntimeError)
    for sub in (
        HeygenAPIError,
        HeygenPollingTimeoutError,
        HeygenRenderFailedError,
        HeygenDownloadError,
    ):
        assert issubclass(sub, HeygenError)


def test_api_error_carries_status_and_body():
    from smm.heygen.errors import HeygenAPIError
    e = HeygenAPIError(400, {"error": "bad avatar_id"})
    assert e.status == 400
    assert e.body == {"error": "bad avatar_id"}
    # str includes both for triage
    s = str(e)
    assert "400" in s
    assert "bad avatar_id" in s


def test_render_failed_carries_video_id_and_message():
    from smm.heygen.errors import HeygenRenderFailedError
    e = HeygenRenderFailedError("vid_42", "audio synthesis failed")
    assert e.video_id == "vid_42"
    assert "vid_42" in str(e)
    assert "audio synthesis failed" in str(e)


def test_polling_timeout_carries_video_id_and_elapsed():
    from smm.heygen.errors import HeygenPollingTimeoutError
    e = HeygenPollingTimeoutError("vid_99", 305.0)
    assert e.video_id == "vid_99"
    assert e.elapsed_s == 305.0
    assert "vid_99" in str(e)
    assert "305" in str(e)


def test_download_error_carries_url_and_path():
    from pathlib import Path
    from smm.heygen.errors import HeygenDownloadError
    e = HeygenDownloadError("https://example.com/x.mp4", Path("/tmp/x.mp4"), "connection reset")
    assert "x.mp4" in str(e)
    assert "connection reset" in str(e)
```

- [ ] **Step 4: Run test to verify it fails**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_errors.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'smm.heygen.errors'`.

- [ ] **Step 5: Implement `errors.py`**

Create `src/smm/heygen/errors.py`:

```python
"""Exception hierarchy for the HeyGen client. Never raise bare assertions —
construct one of these so callers can catch the right level of granularity."""
from __future__ import annotations

from pathlib import Path


class HeygenError(RuntimeError):
    """Base for every error this module raises."""


class HeygenAPIError(HeygenError):
    """Non-2xx response from a HeyGen endpoint (after retries on 5xx)."""

    def __init__(self, status: int, body: dict | str) -> None:
        self.status = status
        self.body = body
        super().__init__(f"HeyGen API HTTP {status}: {body!r}")


class HeygenPollingTimeoutError(HeygenError):
    """Render did not reach `completed` within the polling window."""

    def __init__(self, video_id: str, elapsed_s: float) -> None:
        self.video_id = video_id
        self.elapsed_s = elapsed_s
        super().__init__(
            f"HeyGen render {video_id!r} did not complete in {elapsed_s:.1f}s"
        )


class HeygenRenderFailedError(HeygenError):
    """API returned status=failed for the render."""

    def __init__(self, video_id: str, message: str) -> None:
        self.video_id = video_id
        self.message = message
        super().__init__(f"HeyGen render {video_id!r} failed: {message}")


class HeygenDownloadError(HeygenError):
    """video_url or subtitle_url download failed (after one retry)."""

    def __init__(self, url: str, dest: Path, reason: str) -> None:
        self.url = url
        self.dest = dest
        self.reason = reason
        super().__init__(f"download {url!r} → {dest}: {reason}")
```

- [ ] **Step 6: Run errors test to verify pass**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_errors.py -v`
Expected: 5 PASS.

- [ ] **Step 7: Write the failing defaults test**

Create `tests/test_smm_heygen_defaults.py`:

```python
"""Unit tests for src/smm/heygen/defaults.py."""
from __future__ import annotations


def test_constants_present_and_typed():
    from smm.heygen import defaults as d
    assert isinstance(d.API_BASE, str) and d.API_BASE.startswith("https://")
    assert isinstance(d.POLL_INTERVAL_S, (int, float)) and d.POLL_INTERVAL_S > 0
    assert isinstance(d.POLL_TIMEOUT_S, (int, float)) and d.POLL_TIMEOUT_S > 0
    assert d.POLL_TIMEOUT_S >= d.POLL_INTERVAL_S
    # Avatar/voice IDs default to None until the team picks one (see spec open Q2)
    assert d.DEFAULT_AVATAR_ID is None or isinstance(d.DEFAULT_AVATAR_ID, str)
    assert d.DEFAULT_VOICE_ID is None or isinstance(d.DEFAULT_VOICE_ID, str)
    # Aspect + resolution are pre-set to spec defaults
    assert d.DEFAULT_ASPECT_RATIO == "9:16"
    assert d.DEFAULT_RESOLUTION == "1080p"


def test_create_url_and_status_url_helpers():
    from smm.heygen.defaults import create_url, status_url
    assert create_url() == "https://api.heygen.com/v3/videos"
    assert status_url("vid_42") == "https://api.heygen.com/v3/videos/vid_42"


def test_status_url_url_encodes_video_id():
    from smm.heygen.defaults import status_url
    # video IDs are alphanumeric in practice, but be defensive
    assert "%2F" in status_url("a/b") or "/a/b" not in status_url("a/b").rsplit(
        "/", 1
    )[1]
```

- [ ] **Step 8: Run test to verify it fails**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_defaults.py -v`
Expected: FAIL — module missing.

- [ ] **Step 9: Implement `defaults.py`**

Create `src/smm/heygen/defaults.py`:

```python
"""Module-level defaults for the HeyGen client.

Override at call site (`render(..., avatar_id="...")`) rather than mutating
these. Avatar/voice defaults stay None until the team commits to a primary
look — see open question 2 in src/smm/specs/02-heygen-source.md.
"""
from __future__ import annotations

import urllib.parse

API_BASE = "https://api.heygen.com"

POLL_INTERVAL_S: float = 5.0
POLL_TIMEOUT_S: float = 300.0  # 5 minutes per spec

DEFAULT_AVATAR_ID: str | None = None
DEFAULT_VOICE_ID: str | None = None
DEFAULT_ASPECT_RATIO: str = "9:16"
DEFAULT_RESOLUTION: str = "1080p"

# 5xx retry policy
MAX_5XX_RETRIES: int = 3
RETRY_BASE_DELAY_S: float = 1.0  # exponential: 1, 2, 4

# Download retry policy
DOWNLOAD_RETRIES: int = 1  # spec: "Retry once; then raise"


def create_url() -> str:
    """`POST {API_BASE}/v3/videos` — Create Video endpoint."""
    return f"{API_BASE}/v3/videos"


def status_url(video_id: str) -> str:
    """`GET {API_BASE}/v3/videos/{video_id}` — poll endpoint."""
    return f"{API_BASE}/v3/videos/{urllib.parse.quote(video_id, safe='')}"
```

- [ ] **Step 10: Run defaults test to verify pass**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_defaults.py -v`
Expected: 3 PASS.

- [ ] **Step 11: Write the failing http-seam test**

Create `tests/test_smm_heygen_http.py`:

```python
"""Unit tests for src/smm/heygen/_http.py.

Covers: API-key loading from env + .env, retry-on-5xx with exponential backoff,
non-retried 4xx, x-api-key header injection.
"""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest


def test_load_api_key_from_env(monkeypatch):
    from smm.heygen._http import load_api_key
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key_xyz")
    assert load_api_key() == "test_key_xyz"


def test_load_api_key_from_dotenv(monkeypatch, tmp_path):
    from smm.heygen import _http
    # Force env to be empty so the .env path is exercised
    monkeypatch.delenv("HEYGEN_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text('HEYGEN_API_KEY="dotenv_key"\n')
    monkeypatch.setattr(_http, "DOTENV_PATH", env)
    assert _http.load_api_key() == "dotenv_key"


def test_load_api_key_missing_raises(monkeypatch, tmp_path):
    from smm.heygen import _http
    from smm.heygen.errors import HeygenError
    monkeypatch.delenv("HEYGEN_API_KEY", raising=False)
    monkeypatch.setattr(_http, "DOTENV_PATH", tmp_path / "missing.env")
    with pytest.raises(HeygenError, match="HEYGEN_API_KEY"):
        _http.load_api_key()


def test_make_client_injects_x_api_key_header():
    from smm.heygen._http import make_client
    with make_client(api_key="key_abc") as c:
        assert c.headers["x-api-key"] == "key_abc"
        assert c.headers["Accept"] == "application/json"


def test_request_with_retry_succeeds_on_first_try():
    from smm.heygen._http import request_with_retry

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        resp = request_with_retry(client, "GET", "https://x.y/z")
    assert resp.status_code == 200
    assert calls["n"] == 1


def test_request_with_retry_retries_5xx_then_succeeds():
    from smm.heygen._http import request_with_retry

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={"error": "transient"})
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        # sleep_fn=lambda _: None — collapse exponential backoff in tests
        resp = request_with_retry(client, "GET", "https://x.y/z", sleep_fn=lambda _: None)
    assert resp.status_code == 200
    assert calls["n"] == 3


def test_request_with_retry_gives_up_after_max_5xx():
    from smm.heygen._http import request_with_retry
    from smm.heygen.errors import HeygenAPIError

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(HeygenAPIError) as ei:
            request_with_retry(client, "GET", "https://x.y/z", sleep_fn=lambda _: None)
    assert ei.value.status == 500


def test_request_with_retry_does_not_retry_4xx():
    from smm.heygen._http import request_with_retry
    from smm.heygen.errors import HeygenAPIError

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={"error": "bad avatar_id"})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(HeygenAPIError) as ei:
            request_with_retry(client, "GET", "https://x.y/z", sleep_fn=lambda _: None)
    assert ei.value.status == 400
    assert calls["n"] == 1   # not retried
```

- [ ] **Step 12: Run test to verify it fails**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_http.py -v`
Expected: FAIL — `_http` module missing.

- [ ] **Step 13: Implement `_http.py`**

Create `src/smm/heygen/_http.py`:

```python
"""Internal HTTP seam: httpx.Client factory + API-key loader + 5xx retry.

Kept private (`_` prefix) so `client.py` can swap the transport in tests
without exposing httpx specifics in the public API.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable

import httpx

from smm.heygen.defaults import MAX_5XX_RETRIES, RETRY_BASE_DELAY_S
from smm.heygen.errors import HeygenAPIError, HeygenError
from smm.paths import PROJECT_ROOT

DOTENV_PATH: Path = PROJECT_ROOT / ".env"

_DEFAULT_TIMEOUT = httpx.Timeout(30.0, connect=10.0)


def load_api_key() -> str:
    """Load HEYGEN_API_KEY from env or PROJECT_ROOT/.env. Raise on miss."""
    key = os.environ.get("HEYGEN_API_KEY", "").strip()
    if key:
        return key
    if DOTENV_PATH.exists():
        for line in DOTENV_PATH.read_text().splitlines():
            line = line.strip()
            if line.startswith("HEYGEN_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise HeygenError(
        "HEYGEN_API_KEY not set (checked env and PROJECT_ROOT/.env)"
    )


def make_client(*, api_key: str, timeout: httpx.Timeout | None = None,
                transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """Build an httpx.Client preconfigured with HeyGen headers.

    `transport` lets unit tests inject `httpx.MockTransport`.
    """
    return httpx.Client(
        timeout=timeout or _DEFAULT_TIMEOUT,
        transport=transport,
        headers={
            "x-api-key": api_key,
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )


def request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    json: dict | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """Issue an HTTP request, retrying transient 5xx with exponential backoff.

    Raises HeygenAPIError on:
      - any 4xx (no retry)
      - 5xx after MAX_5XX_RETRIES exhausted

    The `sleep_fn` injection keeps tests fast (pass `lambda _: None`).
    """
    last_resp: httpx.Response | None = None
    for attempt in range(MAX_5XX_RETRIES):
        try:
            resp = client.request(method, url, json=json)
        except httpx.HTTPError as e:
            # network errors get exponential-backoff retry too
            if attempt + 1 == MAX_5XX_RETRIES:
                raise HeygenAPIError(0, f"network error: {e}") from e
            sleep_fn(RETRY_BASE_DELAY_S * (2 ** attempt))
            continue

        if resp.status_code < 400:
            return resp
        if resp.status_code < 500:
            # 4xx — surface immediately, no retry
            try:
                body = resp.json()
            except (ValueError, httpx.DecodingError):
                body = resp.text
            raise HeygenAPIError(resp.status_code, body)

        # 5xx — retry unless last attempt
        last_resp = resp
        if attempt + 1 < MAX_5XX_RETRIES:
            sleep_fn(RETRY_BASE_DELAY_S * (2 ** attempt))

    if last_resp is None:
        raise HeygenError(
            "request_with_retry exited loop without a response (unreachable)"
        )
    try:
        body = last_resp.json()
    except (ValueError, httpx.DecodingError):
        body = last_resp.text
    raise HeygenAPIError(last_resp.status_code, body)
```

- [ ] **Step 14: Run http test to verify pass**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_http.py -v`
Expected: 8 PASS.

- [ ] **Step 15: Update package init**

Edit `src/smm/heygen/__init__.py`. Replace the placeholder content with:

```python
"""HeyGen v3 client + SRT parsing for the SMM pipeline.

Public API:
    render(...)                  — render avatar speaking the script
    HeygenArtifacts              — output value object
    HeygenError + 4 subclasses   — error hierarchy
    parse_srt, SrtCue, ...       — SRT parser (see srt.py)
"""
from __future__ import annotations

from smm.heygen.errors import (
    HeygenAPIError,
    HeygenDownloadError,
    HeygenError,
    HeygenPollingTimeoutError,
    HeygenRenderFailedError,
)
from smm.heygen.srt import (
    SrtCue,
    SrtParseError,
    cue_range_to_seconds,
    parse_srt,
    parse_timestamp,
)

__all__ = [
    "HeygenAPIError",
    "HeygenDownloadError",
    "HeygenError",
    "HeygenPollingTimeoutError",
    "HeygenRenderFailedError",
    "SrtCue",
    "SrtParseError",
    "cue_range_to_seconds",
    "parse_srt",
    "parse_timestamp",
]
```

(`render` and `HeygenArtifacts` are added to this `__all__` in Task 5.)

- [ ] **Step 16: Run all heygen unit tests**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_*.py -v`
Expected: 16 PASS (5 + 3 + 8).

- [ ] **Step 17: Commit**

```bash
git add pyproject.toml poetry.lock \
        src/smm/heygen/__init__.py \
        src/smm/heygen/defaults.py \
        src/smm/heygen/errors.py \
        src/smm/heygen/_http.py \
        tests/test_smm_heygen_defaults.py \
        tests/test_smm_heygen_errors.py \
        tests/test_smm_heygen_http.py
git commit -m "feat(smm-heygen): errors + defaults + http seam (httpx)"
```

**Two-stage review checkpoint:** spec-conformance review against the failure-surface table in `02-heygen-source.md`, quality review against the conventions section above. Address findings before Task 2.

---

## Task 2: Add HEYGEN_RUNS_DIR path

**Files:**
- Modify: `src/smm/paths.py`
- Test: `tests/test_smm_paths.py` (extend if it exists; create otherwise)

> **Verified knowledge (2026-05-04):** the SRT-sidecar probe completed —
> outcome A confirmed. Field name on the GET `/v3/videos/{id}` completed
> response is `subtitle_url`; status response shape is flat (no `data`
> envelope); Create response retains the `data.video_id` envelope. Proceed
> with Tasks 2–9 as written; no probe-outcome branching is needed.

- [ ] **Step 1: Add HEYGEN_RUNS_DIR to paths**

Edit `src/smm/paths.py`. Append after the `CARDS_DIR` line:

```python
# Where smm.heygen.client.render() writes source.mp4 + source.srt by default.
# Callers normally pass an explicit out_dir; this constant is the suggested
# parent for per-reel run directories (e.g. <HEYGEN_RUNS_DIR>/2026-05-04-foo/).
HEYGEN_RUNS_DIR = ASSETS / "smm" / "runs"
```

- [ ] **Step 2: Add a path-constant test**

If `tests/test_smm_paths.py` exists, append the test below. Otherwise create the file with:

```python
"""Verify smm.paths constants are absolute and PROJECT_ROOT-anchored."""
from __future__ import annotations

from pathlib import Path

from smm.paths import (
    ASSETS, CARDS_DIR, CUTOUTS_DIR, HEYGEN_RUNS_DIR,
    MATTED_MOV, OVERLAYS_DIR, PALETTE_JSON, PROJECT_ROOT,
)


def test_all_path_constants_are_absolute():
    for p in (
        ASSETS, CARDS_DIR, CUTOUTS_DIR, HEYGEN_RUNS_DIR,
        MATTED_MOV, OVERLAYS_DIR, PALETTE_JSON, PROJECT_ROOT,
    ):
        assert isinstance(p, Path)
        assert p.is_absolute(), f"{p} must be absolute (PROJECT_ROOT-anchored)"


def test_heygen_runs_dir_under_assets():
    assert HEYGEN_RUNS_DIR.parent == ASSETS / "smm"
```

- [ ] **Step 3: Run paths test**

Run: `PYTHONPATH=src pytest tests/test_smm_paths.py -v`
Expected: 2 PASS (`test_all_path_constants_are_absolute`, `test_heygen_runs_dir_under_assets`). If `tests/test_smm_paths.py` already existed and had pre-existing tests, the count is `2 + N_existing`.

- [ ] **Step 4: Commit**

```bash
git add src/smm/paths.py tests/test_smm_paths.py
git commit -m "feat(smm-heygen): add HEYGEN_RUNS_DIR for run-output anchoring"
```

**Two-stage review checkpoint** as above.

---

## Task 3: HeygenArtifacts value object + create-payload builder

**Files:**
- Create: `src/smm/heygen/client.py` (skeleton — `render()` body added in Task 5)
- Test: `tests/test_smm_heygen_client.py` (create — first three tests)

This task introduces the public types and the `_build_create_payload()` helper, both pure (no I/O).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_smm_heygen_client.py`:

```python
"""Unit tests for smm.heygen.client.

Network is mocked via httpx.MockTransport. ffprobe is mocked via monkeypatch
of `_probe_duration_s`. No real network or subprocess calls.
"""
from __future__ import annotations

from pathlib import Path

import pytest


def test_artifacts_is_frozen_dataclass():
    from dataclasses import FrozenInstanceError, is_dataclass
    from smm.heygen.client import HeygenArtifacts

    assert is_dataclass(HeygenArtifacts)
    a = HeygenArtifacts(
        video_path=Path("/tmp/x.mp4"),
        srt_path=Path("/tmp/x.srt"),
        duration_s=12.5,
    )
    with pytest.raises(FrozenInstanceError):
        a.duration_s = 13.0


def test_artifacts_field_types():
    from smm.heygen.client import HeygenArtifacts
    a = HeygenArtifacts(
        video_path=Path("/tmp/x.mp4"),
        srt_path=Path("/tmp/x.srt"),
        duration_s=12.5,
    )
    assert isinstance(a.video_path, Path)
    assert isinstance(a.srt_path, Path)
    assert isinstance(a.duration_s, float)


def test_build_create_payload_has_required_fields():
    from smm.heygen.client import _build_create_payload

    payload = _build_create_payload(
        script="Red and black is bold.",
        avatar_id="ava_1",
        voice_id="voi_1",
        aspect_ratio="9:16",
        resolution="1080p",
    )
    assert payload["type"] == "avatar"
    assert payload["avatar_id"] == "ava_1"
    assert payload["voice_id"] == "voi_1"
    assert payload["script"] == "Red and black is bold."
    assert payload["output_format"] == "mp4"
    assert payload["resolution"] == "1080p"
    assert payload["aspect_ratio"] == "9:16"
    assert payload["caption"] == {"file_format": "srt"}


def test_build_create_payload_rejects_empty_script():
    from smm.heygen.client import _build_create_payload
    with pytest.raises(ValueError, match="script"):
        _build_create_payload(
            script="   ", avatar_id="a", voice_id="v",
            aspect_ratio="9:16", resolution="1080p",
        )


def test_build_create_payload_rejects_empty_avatar_or_voice():
    from smm.heygen.client import _build_create_payload
    with pytest.raises(ValueError, match="avatar_id"):
        _build_create_payload(
            script="ok", avatar_id="", voice_id="v",
            aspect_ratio="9:16", resolution="1080p",
        )
    with pytest.raises(ValueError, match="voice_id"):
        _build_create_payload(
            script="ok", avatar_id="a", voice_id="",
            aspect_ratio="9:16", resolution="1080p",
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_client.py -v`
Expected: FAIL with `ModuleNotFoundError: smm.heygen.client`.

- [ ] **Step 3: Implement the client skeleton**

Create `src/smm/heygen/client.py`:

```python
"""HeyGen v3 client: render speaker MP4 + SRT sidecar from a script.

Public API:
    render(script, avatar_id, voice_id, out_dir, *, aspect_ratio, resolution)
        → HeygenArtifacts

The full render() body is implemented in Task 5; this skeleton holds
HeygenArtifacts + _build_create_payload (both pure).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HeygenArtifacts:
    """Output of `render()`. All paths absolute; duration probed by ffprobe."""

    video_path: Path
    srt_path: Path
    duration_s: float


def _build_create_payload(
    *,
    script: str,
    avatar_id: str,
    voice_id: str,
    aspect_ratio: str,
    resolution: str,
) -> dict:
    """Construct the JSON body for POST /v3/videos.

    Validates non-empty script + avatar_id + voice_id. Caption block requests
    the SRT sidecar so the response carries `subtitle_url` alongside `video_url`.
    """
    if not script.strip():
        raise ValueError("script must be a non-empty string")
    if not avatar_id.strip():
        raise ValueError("avatar_id must be a non-empty string")
    if not voice_id.strip():
        raise ValueError("voice_id must be a non-empty string")
    return {
        "type": "avatar",
        "avatar_id": avatar_id,
        "voice_id": voice_id,
        "script": script,
        "output_format": "mp4",
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "caption": {"file_format": "srt"},
    }
```

- [ ] **Step 4: Run tests to verify pass**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_client.py -v`
Expected: 5 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/smm/heygen/client.py tests/test_smm_heygen_client.py
git commit -m "feat(smm-heygen): HeygenArtifacts + create-payload builder"
```

**Two-stage review checkpoint** as above.

---

## Task 4: Polling + payload-unwrap + ffprobe duration helpers

**Files:**
- Modify: `src/smm/heygen/client.py` (add `_unwrap`, `_poll_until_ready`, `_probe_duration_s`)
- Modify: `tests/test_smm_heygen_client.py` (add tests)
- Create: `tests/fixtures/smm/heygen/status_processing.json`
- Create: `tests/fixtures/smm/heygen/status_completed.json`
- Create: `tests/fixtures/smm/heygen/status_failed.json`

- [ ] **Step 1: Create canned response fixtures**

> Shape mirrors `tmp/heygen_srt_probe_response.json` from the probe verified
> 2026-05-04: top-level fields are flat (no `data` envelope), the video id is
> under key `id` (not `video_id`), and the SRT URL is `subtitle_url`. Signed-URL
> query params are stripped for fixture readability.

Create `tests/fixtures/smm/heygen/status_processing.json`:

```json
{
  "id": "vid_42",
  "status": "processing"
}
```

Create `tests/fixtures/smm/heygen/status_completed.json`:

```json
{
  "completed_at": 1777880141,
  "created_at": 1777880094,
  "duration": 5.40735,
  "id": "vid_42",
  "status": "completed",
  "subtitle_url": "https://files2.heygen.ai/aws_pacific/avatar_tmp/abc/subtitles_vid_42.srt",
  "thumbnail_url": "https://files2.heygen.ai/aws_pacific/avatar_tmp/abc/vid_42.jpeg",
  "title": "vid_42",
  "video_page_url": "https://app.heygen.com/videos/vid_42",
  "video_url": "https://files2.heygen.ai/aws_pacific/avatar_tmp/abc/vid_42.mp4"
}
```

Create `tests/fixtures/smm/heygen/status_failed.json`:

```json
{
  "id": "vid_42",
  "status": "failed",
  "error": {"message": "audio synthesis failed"}
}
```

- [ ] **Step 2: Write the failing tests**

Append to `tests/test_smm_heygen_client.py`:

```python
import json
from pathlib import Path

import httpx

FIX = Path(__file__).parent / "fixtures" / "smm" / "heygen"


def _load_fixture(name: str) -> dict:
    return json.loads((FIX / name).read_text())


def test_unwrap_handles_data_envelope():
    from smm.heygen.client import _unwrap
    assert _unwrap({"data": {"x": 1}}) == {"x": 1}


def test_unwrap_passes_flat_payload():
    from smm.heygen.client import _unwrap
    assert _unwrap({"x": 1}) == {"x": 1}


def test_unwrap_does_not_unwrap_data_when_not_dict():
    from smm.heygen.client import _unwrap
    assert _unwrap({"data": [1, 2]}) == [1, 2]


def test_poll_until_ready_returns_payload_on_completed():
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready

    seq = iter([
        _load_fixture("status_processing.json"),
        _load_fixture("status_processing.json"),
        _load_fixture("status_completed.json"),
    ])

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(seq))

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        payload = _poll_until_ready(
            client, "vid_42",
            interval_s=0.0, timeout_s=10.0, sleep_fn=lambda _: None,
        )
    assert payload["status"] == "completed"
    assert payload["video_url"].endswith(".mp4")
    assert payload["subtitle_url"].endswith(".srt")


def test_poll_until_ready_raises_on_failed():
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready
    from smm.heygen.errors import HeygenRenderFailedError

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_load_fixture("status_failed.json"))

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        with pytest.raises(HeygenRenderFailedError) as ei:
            _poll_until_ready(
                client, "vid_42",
                interval_s=0.0, timeout_s=10.0, sleep_fn=lambda _: None,
            )
    assert ei.value.video_id == "vid_42"
    assert "audio synthesis failed" in str(ei.value)


def test_poll_until_ready_raises_on_timeout():
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready
    from smm.heygen.errors import HeygenPollingTimeoutError

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_load_fixture("status_processing.json"))

    elapsed = {"t": 0.0}
    def fake_sleep(s: float) -> None:
        elapsed["t"] += s
    def fake_monotonic() -> float:
        return elapsed["t"]

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        with pytest.raises(HeygenPollingTimeoutError) as ei:
            _poll_until_ready(
                client, "vid_42",
                interval_s=1.0, timeout_s=3.0,
                sleep_fn=fake_sleep, monotonic_fn=fake_monotonic,
            )
    assert ei.value.video_id == "vid_42"
    assert ei.value.elapsed_s >= 3.0


def test_poll_until_ready_raises_on_missing_video_url():
    """`status: completed` but no `video_url` is a HeygenRenderFailedError."""
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready
    from smm.heygen.errors import HeygenRenderFailedError

    payload = {"id": "vid_42", "status": "completed"}  # no video_url

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        with pytest.raises(HeygenRenderFailedError, match="video_url"):
            _poll_until_ready(
                client, "vid_42",
                interval_s=0.0, timeout_s=10.0, sleep_fn=lambda _: None,
            )


def test_poll_until_ready_raises_on_missing_subtitle_url():
    """`status: completed` with video_url but no subtitle_url is a HeygenRenderFailedError."""
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready
    from smm.heygen.errors import HeygenRenderFailedError

    payload = {
        "id": "vid_42",
        "status": "completed",
        "video_url": "https://x.example.com/vid_42.mp4",
        # no subtitle_url
    }

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        with pytest.raises(HeygenRenderFailedError, match="subtitle_url"):
            _poll_until_ready(
                client, "vid_42",
                interval_s=0.0, timeout_s=10.0, sleep_fn=lambda _: None,
            )


def test_probe_duration_s_runs_ffprobe(monkeypatch, tmp_path):
    from smm.heygen import client as cmod

    captured = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        class R:
            stdout = "12.345\n"
        return R()

    monkeypatch.setattr(cmod.subprocess, "run", fake_run)
    out = cmod._probe_duration_s(tmp_path / "any.mp4")
    assert out == 12.345
    assert captured["cmd"][0] == "ffprobe"
    assert "format=duration" in " ".join(captured["cmd"])
```

- [ ] **Step 3: Run to verify failure**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_client.py -v`
Expected: FAIL — `_unwrap`, `_poll_until_ready`, `_probe_duration_s` not defined.

- [ ] **Step 4: Extend `client.py` with the three helpers**

Append to `src/smm/heygen/client.py` (full updated file):

```python
"""HeyGen v3 client: render speaker MP4 + SRT sidecar from a script.

Public API:
    render(script, avatar_id, voice_id, out_dir, *, aspect_ratio, resolution)
        → HeygenArtifacts
"""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from smm.heygen._http import request_with_retry
from smm.heygen.defaults import (
    POLL_INTERVAL_S,
    POLL_TIMEOUT_S,
    status_url,
)
from smm.heygen.errors import (
    HeygenError,
    HeygenPollingTimeoutError,
    HeygenRenderFailedError,
)


@dataclass(frozen=True)
class HeygenArtifacts:
    """Output of `render()`. All paths absolute; duration probed by ffprobe."""

    video_path: Path
    srt_path: Path
    duration_s: float


def _build_create_payload(
    *,
    script: str,
    avatar_id: str,
    voice_id: str,
    aspect_ratio: str,
    resolution: str,
) -> dict:
    if not script.strip():
        raise ValueError("script must be a non-empty string")
    if not avatar_id.strip():
        raise ValueError("avatar_id must be a non-empty string")
    if not voice_id.strip():
        raise ValueError("voice_id must be a non-empty string")
    return {
        "type": "avatar",
        "avatar_id": avatar_id,
        "voice_id": voice_id,
        "script": script,
        "output_format": "mp4",
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "caption": {"file_format": "srt"},
    }


def _unwrap(body: Any) -> Any:
    """v3 endpoints sometimes wrap the payload in `data`, sometimes return flat."""
    if isinstance(body, dict) and isinstance(body.get("data"), (dict, list)):
        return body["data"]
    return body


def _poll_until_ready(
    client: httpx.Client,
    video_id: str,
    *,
    interval_s: float = POLL_INTERVAL_S,
    timeout_s: float = POLL_TIMEOUT_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict:
    """Poll GET /v3/videos/{id} until status==completed.

    Returns the unwrapped payload on success.
    Raises HeygenRenderFailedError on status=failed OR completed-without-urls.
    Raises HeygenPollingTimeoutError when elapsed exceeds timeout_s.
    Per-request HTTP errors propagate as HeygenAPIError (from _http).
    """
    start = monotonic_fn()
    while True:
        elapsed = monotonic_fn() - start
        if elapsed > timeout_s:
            raise HeygenPollingTimeoutError(video_id, elapsed)

        resp = request_with_retry(client, "GET", status_url(video_id),
                                  sleep_fn=sleep_fn)
        payload = _unwrap(resp.json())
        if not isinstance(payload, dict):
            raise HeygenRenderFailedError(
                video_id, f"unexpected status payload shape: {payload!r}"
            )
        status = payload.get("status", "unknown")

        if status == "completed":
            video_url = payload.get("video_url")
            subtitle_url = payload.get("subtitle_url")
            if not video_url:
                raise HeygenRenderFailedError(
                    video_id, "completed but no video_url in payload"
                )
            if not subtitle_url:
                raise HeygenRenderFailedError(
                    video_id,
                    "completed but no subtitle_url in payload "
                    "(SRT sidecar missing — see sub-spec 02 open Q1)"
                )
            return payload

        if status == "failed":
            err = payload.get("error") or {}
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise HeygenRenderFailedError(video_id, msg or "no error message")

        # processing / pending / queued — keep polling
        sleep_fn(interval_s)


def _probe_duration_s(path: Path) -> float:
    """Return duration in seconds via ffprobe. Raises HeygenError on failure."""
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
        raise HeygenError(f"ffprobe failed for {path}: {e}") from e
    try:
        return float(out.stdout.strip())
    except ValueError as e:
        raise HeygenError(f"ffprobe gave non-float duration for {path}: {out.stdout!r}") from e
```

(Note: this file does not yet contain `render()` — that lands in Task 5. The skeleton from Task 3 is replaced wholesale by the file above, then extended in Task 5.)

- [ ] **Step 5: Run tests to confirm pass**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_client.py -v`
Expected: 14 PASS (5 from Task 3 + 9 from Task 4 = 3 unwrap + 5 polling + 1 ffprobe).

If `pytest -v` reports a different count, treat it as a real bug and reconcile before proceeding.

- [ ] **Step 6: Commit**

```bash
git add src/smm/heygen/client.py tests/test_smm_heygen_client.py \
        tests/fixtures/smm/heygen/status_processing.json \
        tests/fixtures/smm/heygen/status_completed.json \
        tests/fixtures/smm/heygen/status_failed.json
git commit -m "feat(smm-heygen): polling + ffprobe + payload unwrap"
```

**Two-stage review checkpoint** as above.

---

## Task 5: Atomic downloads + render() public function

**Files:**
- Modify: `src/smm/heygen/client.py` (add `_download_atomic` and `render`)
- Modify: `tests/test_smm_heygen_client.py` (happy-path test for `render()`)
- Create: `tests/fixtures/smm/heygen/create_response.json`
- Create: `tests/fixtures/smm/heygen/sample.srt`
- Modify: `src/smm/heygen/__init__.py` (export `render` + `HeygenArtifacts`)

- [ ] **Step 1: Create canned create-response fixture + sample SRT**

> Shape mirrors the v3 `POST /v3/videos` response observed in
> `scripts/test_heygen_webm.py:cmd_test` — wrapped in a `data` envelope with
> `video_id` inside. (Status responses are flat — see Task 4 fixtures — which is
> why the `_unwrap` helper exists for the Create endpoint.)

Create `tests/fixtures/smm/heygen/create_response.json`:

```json
{
  "data": {
    "video_id": "vid_42"
  }
}
```

Create `tests/fixtures/smm/heygen/sample.srt`:

```
1
00:00:00,000 --> 00:00:02,500
Red and black is bold.

2
00:00:02,500 --> 00:00:05,000
Cream feels elegant.
```

- [ ] **Step 2: Write the failing tests**

Append to `tests/test_smm_heygen_client.py`:

```python
def test_download_atomic_writes_and_renames(monkeypatch, tmp_path):
    from smm.heygen import client as cmod

    body = b"hello world" * 100

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(handler)
    dest = tmp_path / "out.bin"
    with httpx.Client(transport=transport) as client:
        cmod._download_atomic(client, "https://x.example.com/file.bin", dest,
                              sleep_fn=lambda _: None)
    assert dest.read_bytes() == body
    # No leftover .tmp
    assert not (tmp_path / "out.bin.tmp").exists()


def test_download_atomic_retries_once_then_fails(tmp_path):
    from smm.heygen import client as cmod
    from smm.heygen.errors import HeygenDownloadError

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, content=b"boom")

    transport = httpx.MockTransport(handler)
    dest = tmp_path / "out.bin"
    with httpx.Client(transport=transport) as client:
        with pytest.raises(HeygenDownloadError):
            cmod._download_atomic(client, "https://x.example.com/file.bin", dest,
                                  sleep_fn=lambda _: None)
    assert calls["n"] == 2  # initial + 1 retry
    assert not dest.exists()
    assert not (tmp_path / "out.bin.tmp").exists()


def test_download_atomic_succeeds_on_retry(tmp_path):
    from smm.heygen import client as cmod

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, content=b"transient")
        return httpx.Response(200, content=b"second-try-payload")

    transport = httpx.MockTransport(handler)
    dest = tmp_path / "out.bin"
    with httpx.Client(transport=transport) as client:
        cmod._download_atomic(client, "https://x.example.com/file.bin", dest,
                              sleep_fn=lambda _: None)
    assert calls["n"] == 2
    assert dest.read_bytes() == b"second-try-payload"


def _install_mock_transport(monkeypatch, transport: httpx.MockTransport) -> None:
    """Make `smm.heygen._http.make_client` build clients with the given transport.

    This patches the single seam (`_http.make_client`) so the public
    `render()` signature stays clean. We also collapse `time.sleep` and
    `time.monotonic` so the polling loop never actually waits.
    """
    from smm.heygen import _http as _http_mod

    real_make_client = _http_mod.make_client

    def fake_make_client(*, api_key: str, **kw):
        # Force-inject the transport regardless of what the caller passed.
        kw["transport"] = transport
        return real_make_client(api_key=api_key, **kw)

    monkeypatch.setattr(_http_mod, "make_client", fake_make_client)
    # Also patch the import already bound inside client.py.
    from smm.heygen import client as cmod
    monkeypatch.setattr(cmod, "make_client", fake_make_client, raising=False)
    # Collapse polling sleeps; tests for timeout call helpers directly.
    monkeypatch.setattr("time.sleep", lambda _s: None)


def test_render_happy_path(monkeypatch, tmp_path):
    """End-to-end: POST → poll → download mp4 + srt → ffprobe."""
    from smm.heygen import client as cmod
    from smm.heygen.client import HeygenArtifacts, render

    srt_text = (FIX / "sample.srt").read_bytes()
    mp4_payload = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 200  # any bytes; ffprobe is mocked

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path == "/v3/videos":
            return httpx.Response(200, json=_load_fixture("create_response.json"))
        if req.method == "GET" and "/v3/videos/" in str(req.url):
            return httpx.Response(200, json=_load_fixture("status_completed.json"))
        if str(req.url).endswith(".mp4"):
            return httpx.Response(200, content=mp4_payload)
        if str(req.url).endswith(".srt"):
            return httpx.Response(200, content=srt_text)
        return httpx.Response(404, json={"error": f"unexpected url {req.url}"})

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setattr(cmod, "_probe_duration_s", lambda p: 12.34)
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    out_dir = tmp_path / "run-2026-05-04"
    art = render(
        script="Red and black is bold.",
        avatar_id="ava_1",
        voice_id="voi_1",
        out_dir=out_dir,
    )
    assert isinstance(art, HeygenArtifacts)
    assert art.video_path == out_dir / "source.mp4"
    assert art.srt_path == out_dir / "source.srt"
    assert art.duration_s == 12.34
    assert art.video_path.read_bytes() == mp4_payload
    assert art.srt_path.read_bytes() == srt_text


def test_render_4xx_create_raises(monkeypatch, tmp_path):
    from smm.heygen.client import render
    from smm.heygen.errors import HeygenAPIError

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad avatar_id"})

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    with pytest.raises(HeygenAPIError) as ei:
        render(
            script="ok", avatar_id="bad", voice_id="voi",
            out_dir=tmp_path / "run",
        )
    assert ei.value.status == 400


def test_render_5xx_create_propagates_after_retries(monkeypatch, tmp_path):
    """5xx on POST exhausts MAX_5XX_RETRIES and surfaces as HeygenAPIError."""
    from smm.heygen.client import render
    from smm.heygen.defaults import MAX_5XX_RETRIES
    from smm.heygen.errors import HeygenAPIError

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, json={"error": "boom"})

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    with pytest.raises(HeygenAPIError) as ei:
        render(
            script="ok", avatar_id="ava_1", voice_id="voi_1",
            out_dir=tmp_path / "run",
        )
    assert ei.value.status == 500
    # Exactly MAX_5XX_RETRIES attempts on POST (the only request issued
    # before we give up); proves retries actually happened, not just one shot.
    assert calls["n"] == MAX_5XX_RETRIES


def test_render_failed_status_raises(monkeypatch, tmp_path):
    from smm.heygen.client import render
    from smm.heygen.errors import HeygenRenderFailedError

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json=_load_fixture("create_response.json"))
        return httpx.Response(200, json=_load_fixture("status_failed.json"))

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    with pytest.raises(HeygenRenderFailedError):
        render(
            script="ok", avatar_id="ava_1", voice_id="voi_1",
            out_dir=tmp_path / "run",
        )


def test_render_partial_download_leaves_no_source_mp4(monkeypatch, tmp_path):
    """Partial mp4 download (network drop mid-stream) must not leave source.mp4
    or source.mp4.tmp behind — atomic-write guarantee from spec failure-surface."""
    from smm.heygen.client import render
    from smm.heygen.errors import HeygenDownloadError

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json=_load_fixture("create_response.json"))
        if "/v3/videos/" in str(req.url) and req.method == "GET":
            return httpx.Response(200, json=_load_fixture("status_completed.json"))
        # Any download attempt raises a transport error.
        raise httpx.ReadError("simulated network drop")

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    out_dir = tmp_path / "run"
    with pytest.raises(HeygenDownloadError):
        render(
            script="ok", avatar_id="ava_1", voice_id="voi_1",
            out_dir=out_dir,
        )
    # No source.mp4, no leftover .tmp.
    assert not (out_dir / "source.mp4").exists()
    assert list(out_dir.glob("*.tmp")) == []


def test_render_writes_source_mp4_and_srt_at_expected_paths(monkeypatch, tmp_path):
    """Spec contract: output is exactly <out_dir>/source.mp4 + <out_dir>/source.srt."""
    from smm.heygen import client as cmod
    from smm.heygen.client import render

    srt_text = (FIX / "sample.srt").read_bytes()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json=_load_fixture("create_response.json"))
        if "/v3/videos/" in str(req.url) and req.method == "GET":
            return httpx.Response(200, json=_load_fixture("status_completed.json"))
        if str(req.url).endswith(".mp4"):
            return httpx.Response(200, content=b"mp4-bytes")
        if str(req.url).endswith(".srt"):
            return httpx.Response(200, content=srt_text)
        return httpx.Response(404)

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setattr(cmod, "_probe_duration_s", lambda p: 1.23)
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    out = tmp_path / "deep" / "nested" / "dir"
    art = render(
        script="x", avatar_id="a", voice_id="v",
        out_dir=out,
    )
    # out_dir auto-created
    assert out.is_dir()
    # exact filenames
    assert art.video_path.name == "source.mp4"
    assert art.srt_path.name == "source.srt"
    # no leftover .tmp
    assert list(out.glob("*.tmp")) == []
```

> Polling-timeout coverage lives in
> `test_poll_until_ready_raises_on_timeout` (Task 4), which calls
> `_poll_until_ready` directly with `interval_s`/`timeout_s`/`sleep_fn`/
> `monotonic_fn` injection — that helper keeps its private seams. The
> public `render()` no longer accepts those kwargs, so end-to-end timeout
> coverage at the `render()` level is intentionally omitted.

- [ ] **Step 3: Run to verify failure**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_client.py -v`
Expected: FAIL — `_download_atomic` and `render` not defined.

- [ ] **Step 4: Extend `client.py` with `_download_atomic` and `render`**

Append to `src/smm/heygen/client.py` (after `_probe_duration_s`):

```python
def _download_atomic(
    client: httpx.Client,
    url: str,
    dest: Path,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Stream `url` → `dest`. Atomic rename via .tmp suffix.

    Retries once on any non-2xx or transport error, per spec failure-surface
    table. Raises HeygenDownloadError after the retry is exhausted.
    """
    from smm.heygen.defaults import DOWNLOAD_RETRIES
    from smm.heygen.errors import HeygenDownloadError

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")

    last_reason: str | None = None
    for attempt in range(DOWNLOAD_RETRIES + 1):
        try:
            with client.stream("GET", url) as resp:
                if resp.status_code >= 400:
                    last_reason = f"HTTP {resp.status_code}"
                    if attempt < DOWNLOAD_RETRIES:
                        sleep_fn(1.0)
                        continue
                    raise HeygenDownloadError(url, dest, last_reason)
                with tmp.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=64 * 1024):
                        f.write(chunk)
            tmp.replace(dest)
            return
        except httpx.HTTPError as e:
            last_reason = str(e)
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if attempt < DOWNLOAD_RETRIES:
                sleep_fn(1.0)
                continue
            raise HeygenDownloadError(url, dest, last_reason) from e
        except OSError as e:
            # disk-full, permission denied, etc — do NOT retry
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise HeygenDownloadError(url, dest, f"OS error: {e}") from e

    # Should be unreachable, but be explicit
    raise HeygenDownloadError(url, dest, last_reason or "unknown")


def render(
    script: str,
    avatar_id: str,
    voice_id: str,
    out_dir: Path,
    *,
    aspect_ratio: str = "9:16",
    resolution: str = "1080p",
) -> HeygenArtifacts:
    """Render a HeyGen avatar speaking the script.

    Writes <out_dir>/source.mp4 and <out_dir>/source.srt. Returns artifact
    paths + ffprobe-measured duration.

    Raises:
        HeygenAPIError: 4xx, or 5xx after retries (from request_with_retry).
        HeygenRenderFailedError: status=failed, missing video_url/subtitle_url.
        HeygenPollingTimeoutError: render exceeds POLL_TIMEOUT_S.
        HeygenDownloadError: video/srt download fails after one retry.
        HeygenError: ffprobe / API-key / unexpected payload shape.
    """
    from smm.heygen._http import load_api_key, make_client
    from smm.heygen.defaults import create_url

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    api_key = load_api_key()

    payload = _build_create_payload(
        script=script, avatar_id=avatar_id, voice_id=voice_id,
        aspect_ratio=aspect_ratio, resolution=resolution,
    )

    with make_client(api_key=api_key) as client:
        # 1. Create video
        resp = request_with_retry(client, "POST", create_url(), json=payload)
        body = _unwrap(resp.json())
        if not isinstance(body, dict):
            raise HeygenError(f"unexpected create-response shape: {body!r}")
        video_id = body.get("video_id") or body.get("id")
        if not video_id:
            raise HeygenError(f"create-response missing video_id: {body!r}")

        # 2. Poll
        completed = _poll_until_ready(client, video_id)

        # 3. Download mp4 + srt
        video_path = out_dir / "source.mp4"
        srt_path = out_dir / "source.srt"
        _download_atomic(client, completed["video_url"], video_path)
        _download_atomic(client, completed["subtitle_url"], srt_path)

    # 4. Probe duration
    duration_s = _probe_duration_s(video_path)
    return HeygenArtifacts(
        video_path=video_path, srt_path=srt_path, duration_s=duration_s,
    )
```

Note that `_poll_until_ready` and `_download_atomic` keep their `sleep_fn`/
`monotonic_fn`/`interval_s`/`timeout_s` injection points — those helpers are
private (underscore-prefixed) and the seams stay there for the helper-level
tests in Tasks 4 and 5. The public `render()` signature is now
spec-compliant: only `script`, `avatar_id`, `voice_id`, `out_dir`,
`aspect_ratio`, `resolution`. End-to-end `render()` tests below
monkeypatch `smm.heygen._http.make_client` (and `time.sleep` if needed) to
inject the `httpx.MockTransport`, instead of leaking seams through the
public API.

- [ ] **Step 5: Update package init**

Edit `src/smm/heygen/__init__.py`. Update the imports + `__all__`:

```python
"""HeyGen v3 client + SRT parsing for the SMM pipeline.

Public API:
    render(...)                  — render avatar speaking the script
    HeygenArtifacts              — output value object
    HeygenError + 4 subclasses   — error hierarchy
    parse_srt, SrtCue, ...       — SRT parser (see srt.py)
"""
from __future__ import annotations

from smm.heygen.client import HeygenArtifacts, render
from smm.heygen.errors import (
    HeygenAPIError,
    HeygenDownloadError,
    HeygenError,
    HeygenPollingTimeoutError,
    HeygenRenderFailedError,
)
from smm.heygen.srt import (
    SrtCue,
    SrtParseError,
    cue_range_to_seconds,
    parse_srt,
    parse_timestamp,
)

__all__ = [
    "HeygenAPIError",
    "HeygenArtifacts",
    "HeygenDownloadError",
    "HeygenError",
    "HeygenPollingTimeoutError",
    "HeygenRenderFailedError",
    "SrtCue",
    "SrtParseError",
    "cue_range_to_seconds",
    "parse_srt",
    "parse_timestamp",
    "render",
]
```

- [ ] **Step 6: Run tests to confirm pass**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_client.py -v`
Expected: 23 PASS (5 from Task 3 + 9 from Task 4 + 9 from Task 5 = 3 download_atomic + 6 render integration). The 6 render-integration tests are: happy_path, 4xx_create_raises, 5xx_create_propagates_after_retries (I4), failed_status_raises, partial_download_leaves_no_source_mp4 (I4), writes_source_mp4_and_srt_at_expected_paths.

- [ ] **Step 7: Commit**

```bash
git add src/smm/heygen/client.py src/smm/heygen/__init__.py \
        tests/test_smm_heygen_client.py \
        tests/fixtures/smm/heygen/create_response.json \
        tests/fixtures/smm/heygen/sample.srt
git commit -m "feat(smm-heygen): public render() with atomic downloads"
```

**Two-stage review checkpoint** as above. Reviewer specifically checks:
- Atomic write pattern (.tmp + replace) is used in BOTH download paths.
- `_download_atomic` cleans up the .tmp on failure (including transport-error mid-stream — covered by `test_render_partial_download_leaves_no_source_mp4`).
- Public `render()` signature contains ONLY production args (no `_transport`/`_sleep_fn`/etc. leaks). Tests inject the `httpx.MockTransport` by monkeypatching `smm.heygen._http.make_client` via the `_install_mock_transport` helper.
- Helper-level seams (`_poll_until_ready(sleep_fn=, monotonic_fn=, interval_s=, timeout_s=)` and `_download_atomic(sleep_fn=)`) remain — those helpers are underscore-prefixed and never exposed in `__all__`.

---

## Task 6: Output written to `assets/full_sample.mp4`-equivalent layout (smoke against fixture)

**Files:**
- Modify: `tests/test_smm_heygen_client.py` (add one integration-shape test)

This is a small wiring test: confirm the SRT downloaded by `render()` is parseable by the existing `smm.heygen.srt.parse_srt` (so the contract with downstream stages holds). No new code; pure consumer-side check.

- [ ] **Step 1: Write the test**

Append to `tests/test_smm_heygen_client.py`:

```python
def test_rendered_srt_is_parseable_by_existing_parser(monkeypatch, tmp_path):
    """Downstream stages call smm.heygen.srt.parse_srt on the artifact —
    confirm the bytes we write are well-formed."""
    from smm.heygen import client as cmod
    from smm.heygen.client import render
    from smm.heygen.srt import parse_srt

    srt_text = (FIX / "sample.srt").read_bytes()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json=_load_fixture("create_response.json"))
        if "/v3/videos/" in str(req.url) and req.method == "GET":
            return httpx.Response(200, json=_load_fixture("status_completed.json"))
        if str(req.url).endswith(".mp4"):
            return httpx.Response(200, content=b"any-bytes")
        if str(req.url).endswith(".srt"):
            return httpx.Response(200, content=srt_text)
        return httpx.Response(404)

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setattr(cmod, "_probe_duration_s", lambda p: 5.0)
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    art = render(
        script="x", avatar_id="a", voice_id="v",
        out_dir=tmp_path / "run",
    )
    cues = parse_srt(art.srt_path)
    assert len(cues) == 2
    assert cues[0].index == 1
    assert cues[0].start_s == 0.0
    assert cues[0].end_s == 2.5
    assert "Red and black" in cues[0].text
```

- [ ] **Step 2: Run to confirm pass (no new code)**

Run: `PYTHONPATH=src pytest tests/test_smm_heygen_client.py::test_rendered_srt_is_parseable_by_existing_parser -v`
Expected: 1 PASS. Re-running the full file should now show 24 PASS (23 from Tasks 3-5 + 1 from Task 6).

- [ ] **Step 3: Commit**

```bash
git add tests/test_smm_heygen_client.py
git commit -m "test(smm-heygen): rendered SRT round-trips through parse_srt"
```

**Two-stage review checkpoint** as above.

---

## Task 7: ENV documentation + .env.example update

**Files:**
- Modify: `.env.example` (root)

- [ ] **Step 1: Add HEYGEN_API_KEY to .env.example**

Edit `.env.example`. Append (or insert next to other API keys):

```
# HeyGen v3 API key. Used by smm.heygen.client.render() to render the speaker
# MP4 + SRT sidecar. Get yours from https://app.heygen.com/settings → API.
HEYGEN_API_KEY=
```

- [ ] **Step 2: Verify the example file still parses as KEY=VALUE**

Run: `python -c "from pathlib import Path; [print(l) for l in Path('.env.example').read_text().splitlines() if l and not l.startswith('#') and '=' not in l]"`
Expected: no output (every non-comment, non-empty line contains `=`).

- [ ] **Step 3: Commit**

```bash
git add .env.example
git commit -m "docs(smm-heygen): document HEYGEN_API_KEY in .env.example"
```

**Two-stage review checkpoint** as above.

---

## Task 8: Spec doc — mark sub-spec 02 as implemented

**Files:**
- Modify: `src/smm/specs/02-heygen-source.md`
- Modify: `src/smm/specs/00-architecture.md`

- [ ] **Step 1: Annotate the spec with implementation status**

Edit `src/smm/specs/02-heygen-source.md`. Insert at the very top, after the heading line:

```
**Status:** implemented 2026-05-04 — see `src/smm/heygen/client.py`. Tests at `tests/test_smm_heygen_*.py`. Sidecar-SRT field name (`subtitle_url`) verified against the live API on 2026-05-04 (memory `project_heygen_v3_srt_sidecar_verified.md`).
```

- [ ] **Step 2: Update architecture index**

Edit `src/smm/specs/00-architecture.md`. In the "Module layout" section, find:

```
├── heygen/
│   ├── client.py                # render + poll + download MP4 + SRT
│   └── srt.py                   # SRT parse helpers (cue index ↔ timestamps)
```

Replace with:

```
├── heygen/
│   ├── client.py                # render(): POST + poll + download MP4 + SRT
│   ├── defaults.py              # API_BASE, polling/retry constants, default IDs
│   ├── errors.py                # HeygenError + 4 subclasses
│   ├── _http.py                 # internal: httpx.Client factory + load_api_key + 5xx retry
│   └── srt.py                   # SRT parse helpers (cue index ↔ timestamps)
```

- [ ] **Step 3: Commit**

```bash
git add src/smm/specs/02-heygen-source.md src/smm/specs/00-architecture.md
git commit -m "docs(smm-heygen): mark sub-spec 02 implemented; update module layout"
```

**Two-stage review checkpoint** as above.

---

## Task 9: Real-API integration test (gated by `RUN_EXTERNAL=1`)

**Files:**
- Create: `tests/integration/__init__.py` (if missing — `touch`)
- Create: `tests/integration/test_smm_heygen_real.py`

This test is opt-in (no CI cost). It verifies the full real flow against HeyGen, catching contract drift between our mocks and the production API. **Cost:** one short render (≈ 1 s of speech, billed by length).

- [ ] **Step 1: Confirm integration dir exists**

```bash
mkdir -p tests/integration
[ -f tests/integration/__init__.py ] || touch tests/integration/__init__.py
```

- [ ] **Step 2: Write the gated integration test**

Create `tests/integration/test_smm_heygen_real.py`:

```python
"""Real-API smoke for smm.heygen.client.render(). Opt-in via RUN_EXTERNAL=1.

Costs HeyGen credits — keep the script ~1 s. Requires:
  HEYGEN_API_KEY in env or PROJECT_ROOT/.env
  HEYGEN_TEST_AVATAR_ID, HEYGEN_TEST_VOICE_ID env vars (your dev avatar/voice)

Runs through the same code path as production, against the real endpoint.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

requires_external = pytest.mark.skipif(
    os.environ.get("RUN_EXTERNAL") != "1",
    reason="set RUN_EXTERNAL=1 to run real-API smoke test",
)
requires_ffprobe = pytest.mark.skipif(
    shutil.which("ffprobe") is None,
    reason="ffprobe not installed",
)


@requires_external
@requires_ffprobe
def test_render_short_script(tmp_path):
    avatar_id = os.environ.get("HEYGEN_TEST_AVATAR_ID")
    voice_id = os.environ.get("HEYGEN_TEST_VOICE_ID")
    if not avatar_id or not voice_id:
        pytest.skip("set HEYGEN_TEST_AVATAR_ID and HEYGEN_TEST_VOICE_ID")

    from smm.heygen import HeygenArtifacts, render
    from smm.heygen.srt import parse_srt

    out_dir = tmp_path / "real-smoke"
    art = render(
        script="One two three.",
        avatar_id=avatar_id,
        voice_id=voice_id,
        out_dir=out_dir,
    )

    assert isinstance(art, HeygenArtifacts)
    assert art.video_path == out_dir / "source.mp4"
    assert art.srt_path == out_dir / "source.srt"
    assert art.video_path.is_file() and art.video_path.stat().st_size > 1000
    assert art.srt_path.is_file() and art.srt_path.stat().st_size > 0
    assert 0.5 <= art.duration_s <= 30.0   # short script → small duration
    cues = parse_srt(art.srt_path)
    assert len(cues) >= 1
```

- [ ] **Step 3: Verify the test is properly skipped by default**

Run: `PYTHONPATH=src pytest tests/integration/test_smm_heygen_real.py -v`
Expected: SKIPPED (RUN_EXTERNAL not set).

- [ ] **Step 4: (Optional, on-demand) Run the test against real API**

```
RUN_EXTERNAL=1 \
HEYGEN_API_KEY=<real key> \
HEYGEN_TEST_AVATAR_ID=<your avatar> \
HEYGEN_TEST_VOICE_ID=<your voice> \
PYTHONPATH=src pytest tests/integration/test_smm_heygen_real.py -v
```

Expected: PASS within ~60 s (depends on HeyGen queue depth). If `subtitle_url` is missing from the response, the test fails with `HeygenRenderFailedError("…subtitle_url…")` — investigate before re-running, since the probe (2026-05-04) confirmed the field is always present for this avatar/voice pairing.

- [ ] **Step 5: Commit**

```bash
git add tests/integration/__init__.py tests/integration/test_smm_heygen_real.py
git commit -m "test(smm-heygen): gated real-API integration smoke"
```

**Two-stage review checkpoint** as above.

---

## Verification before completion

- [ ] **All heygen tests pass:** `PYTHONPATH=src pytest tests/test_smm_heygen_*.py -v` — green.
- [ ] **No regressions in existing SMM tests:** `PYTHONPATH=src pytest tests/test_smm_*.py -v` — green.
- [ ] **Real-API smoke (if credentials available):** `RUN_EXTERNAL=1 HEYGEN_TEST_AVATAR_ID=… HEYGEN_TEST_VOICE_ID=… PYTHONPATH=src pytest tests/integration/test_smm_heygen_real.py -v` — green.
- [ ] **Integration round-trip (manual):** Run `render()` against a real script, then immediately call `parse_srt(art.srt_path)` and confirm cue count matches expected.
- [ ] **Spec doc reflects implementation:** `02-heygen-source.md` is annotated with status + the sidecar-SRT verification reference.
- [ ] **Architecture doc reflects new layout:** `00-architecture.md` lists `defaults.py`, `errors.py`, `_http.py` under `heygen/`.
- [ ] **Atomic-write invariant:** for any failed download, no `*.tmp` files survive in `out_dir` — verify by inspecting failing test runs.

---

## Self-Review (engineer notes)

**Plan shape:** 9 tasks (Task 1 errors+defaults+http; Task 2 paths; Task 3 artifacts+payload; Task 4 polling+ffprobe+unwrap; Task 5 atomic download + render(); Task 6 SRT round-trip smoke; Task 7 ENV doc; Task 8 spec doc; Task 9 gated real-API smoke). Total expected new tests when fully executed: **42** unit/integration + **1** gated real-API smoke (43 total). Per-task new-test counts: T1=16 (5 errors + 3 defaults + 8 http), T2=2 (paths), T3=5 (artifacts + payload-builder), T4=9 (3 unwrap + 5 polling + 1 ffprobe), T5=9 (3 download_atomic + 6 render-integration), T6=1 (SRT round-trip), T7=0, T8=0, T9=1 (gated, skipped by default).

**Revisions applied 2026-05-04 per deep review #1 (4 critical + 7 important):**

| ID  | Fix |
|-----|-----|
| C1  | Renamed `caption_url` → `subtitle_url` everywhere; flattened status fixtures to mirror `tmp/heygen_srt_probe_response.json` (no `data` envelope); documented Create response keeps the `data.video_id` envelope. |
| C2  | Deleted Task 10 (ASR fallback). Probe confirmed sidecar SRT is always present; ASR moved to Out-of-scope as v2 contingency. |
| C3  | Removed pretend "ls \| grep" pre-flight gate; baked verified knowledge (field name, payload shape) into Task 2 paragraph. Dropped multi-outcome A/B/C ceremony and `outcome=<A\|B\|C>` commit-message tag. |
| C4  | Replaced bare `assert last_resp is not None` in `_http.py` with explicit `if … raise HeygenError(...)` (convention #4). |
| I1  | Status fixtures now carry a `> Shape mirrors tmp/heygen_srt_probe_response.json` comment. |
| I2  | `_build_create_payload` uses `if not avatar_id.strip()` / `if not voice_id.strip()` for symmetry with the script validator. |
| I3  | Public `render()` signature stripped of `_transport`/`_sleep_fn`/`_monotonic_fn`/`_poll_interval_s`/`_poll_timeout_s`. Tests monkeypatch `smm.heygen._http.make_client` (and `client.make_client` import) via the new `_install_mock_transport` helper. Helper-level seams retained on `_poll_until_ready` / `_download_atomic` (those helpers are private). |
| I4  | Added `test_render_5xx_create_propagates_after_retries` and `test_render_partial_download_leaves_no_source_mp4` to Task 5. |
| I5  | Fixed httpx dep rationale: pinned at 0.28.1 in `poetry.lock` via `elevenlabs`/`openai`/`google-genai` (not anthropic SDK). |
| I6  | Subprocess-hygiene line clarified: `subprocess.run(..., check=True, timeout=30)` for short-lived ffprobe one-shots; `try/finally kill+wait` (matte.py:139-146) for long-running ffmpeg pipes. |
| I7  | Replaced "double-check after addition" hedges with exact counts: T1 16 PASS, T4 step 5 14 PASS in client.py, T5 step 6 23 PASS, T6 step 2 24 PASS. |

**Spec coverage check (against `src/smm/specs/02-heygen-source.md`):**

- Public API `render(script, avatar_id, voice_id, out_dir, *, aspect_ratio, resolution) → HeygenArtifacts` — Task 3 (skeleton) + Task 5 (body). Signature is spec-exact post-I3.
- `HeygenArtifacts(video_path, srt_path, duration_s)` frozen dataclass — Task 3.
- POST `/v3/videos` payload shape (type, avatar_id, voice_id, script, output_format=mp4, resolution, aspect_ratio, caption.file_format=srt) — Task 3 (`_build_create_payload`).
- GET `/v3/videos/{video_id}` polling every 5 s up to 5 min — Task 4 (`_poll_until_ready`); defaults from Task 1.
- On `failed`: raise `HeygenRenderFailedError` with API message — Task 4.
- On `completed`: download both URLs to `<out_dir>/source.mp4` + `<out_dir>/source.srt` — Task 5.
- Probe duration with ffprobe — Task 4 (`_probe_duration_s`) + Task 5 (`render()`).
- Failure surface: 4xx immediate, 5xx three retries with backoff, polling >5 min raise, missing subtitle_url raise, download retry once then raise — Tasks 1, 4, 5.
- Run directory survives partial downloads — Task 5 (`test_render_partial_download_leaves_no_source_mp4` + atomic .tmp removed on failure; existing files left in place).
- Tests covering spec scenarios: `test_render_happy_path`, `test_poll_until_ready_raises_on_timeout`, `test_render_failed_status_raises`, `test_poll_until_ready_raises_on_missing_subtitle_url`, `test_render_writes_source_mp4_and_srt_at_expected_paths` — Tasks 4 and 5. Polling-timeout coverage now lives at the helper level (no longer at `render()` level — see I3 deviation below).
- Real-API gated test — Task 9.
- Open Q1 (sidecar SRT) — RESOLVED 2026-05-04 by probe (memory `project_heygen_v3_srt_sidecar_verified.md`); field is `subtitle_url` and is always returned for `caption.file_format: "srt"`.
- Open Q2 (avatar selection) — handled via `defaults.py` (Task 1) + caller override (`render(..., avatar_id=...)`).
- Open Q3 (transparent WebM) — explicitly out of scope (top of plan).

**Type-consistency check:**
- `HeygenArtifacts.video_path: Path`, `srt_path: Path`, `duration_s: float` — used identically across `render()`, tests, and integration test.
- `_poll_until_ready(client, video_id, *, interval_s, timeout_s, sleep_fn, monotonic_fn) → dict` — consistent in Task 4 + 5.
- `_download_atomic(client, url, dest, *, sleep_fn)` — consistent in Task 5.
- `request_with_retry(client, method, url, *, json, sleep_fn) → httpx.Response` — consistent in Task 1 + 5.
- `_build_create_payload(*, script, avatar_id, voice_id, aspect_ratio, resolution) → dict` — consistent in Task 3 + 5.

**Deviations from the spec (intentional):**
- Spec lists `HeygenRenderError` as the single exception; this plan uses a `HeygenError` base + four specific subclasses (API/Timeout/Failed/Download). Callers can still `except HeygenError` to get the spec's surface, but get richer triage when they want it. Spec text in `02-heygen-source.md` should be updated accordingly in Task 8.
- `subtitle_url` missing is treated as a hard error (`HeygenRenderFailedError`). The probe verified the field is always present, so absence indicates contract drift worth surfacing rather than masking with an ASR fallback.
- Polling-timeout coverage is at the helper level only (`test_poll_until_ready_raises_on_timeout`), not at the `render()` level. Public `render()` no longer accepts `_poll_interval_s`/`_poll_timeout_s` overrides per I3, so an end-to-end `render()` polling-timeout test would have to wait the real 5 minutes — out of scope for unit tests. The helper-level coverage exercises the same code path.

**Removed deviations (no longer apply post-revision):**
- ~~Test seams (`_transport`, `_sleep_fn`, `_monotonic_fn`, `_poll_interval_s`, `_poll_timeout_s`) on `render()`~~ — removed per I3.
- ~~Conditional Task 10 (ASR fallback)~~ — deleted per C2; moved to Out-of-scope.

---

## Out of scope — captured for follow-up plans

- **Per-avatar default selection** — `defaults.py` ships with `DEFAULT_AVATAR_ID = None`. The orchestrator (sub-spec 07) will likely set a project-wide default once Sophie/Lara/Jen lands.
- **Transparent WebM render path** (`output_format: "webm_transparent"`) — depends on `avatar_4`-engine retrain. New sub-spec when ready.
- **Cost telemetry** — log render duration + script length so the team can monitor HeyGen spend. Belongs to the orchestrator's reporting layer.
- **Concurrent renders** — `render()` is synchronous; parallelism (e.g. batch reels) is the orchestrator's job.
- **Retries beyond download/5xx** — per spec, polling timeout and 4xx are terminal. No additional retry logic in scope.
- **Whisper ASR fallback** (v2 contingency) — if production ever observes a `completed` payload without `subtitle_url`, add `src/smm/heygen/asr_fallback.py` using `whisper-large-v3` over the downloaded MP4 (~30 s/render on CPU, ~5 s on MPS/CUDA; reuses existing `transformers`/`torch` install). Wired by relaxing the `_poll_until_ready` strict check and branching in `render()`. Memory note `project_heygen_v3_srt_sidecar_verified.md` (2026-05-04) explicitly says "Drop the ASR fallback from the v1 plan; keep it as a v2 contingency only if production reveals reliability issues."

---

Plan complete and saved to `docs/superpowers/plans/2026-05-04-smm-sub-spec-02-heygen-source.md`. Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints

Which approach?
