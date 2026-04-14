"""Shared exponential-backoff retry for Google Gemini API calls.

Used by VisionJudge, ShotPlanner (via GeminiProvider), and any other
call path that talks to `google.genai`. Centralizes the retry policy
so changes happen in one place.

Retry policy (matches Phase 1.5 VisionJudge loop):
  - Max 5 attempts
  - Delays: 2, 4, 8, 16, 32 seconds
  - Retries on: ServerError (503/UNAVAILABLE), ClientError with code 429 (RESOURCE_EXHAUSTED),
    and httpx.ReadTimeout (client-side 60s timeout)
  - Does NOT retry on: auth errors, malformed JSON, other ClientErrors, unknown exceptions
"""
from __future__ import annotations

import logging
import time
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

MAX_ATTEMPTS = 5
RETRY_DELAYS_SEC = (2, 4, 8, 16, 32)  # indexed by attempt number (0-indexed)


def _is_retriable(exc: BaseException) -> bool:
    """True iff this exception is safe to retry on."""
    # Lazy imports to avoid hard dependency on google.genai at module load
    try:
        from google.genai.errors import ClientError, ServerError
    except ImportError:
        ClientError = ServerError = None  # type: ignore[assignment]

    try:
        import httpx
        read_timeout_cls = httpx.ReadTimeout
    except ImportError:
        read_timeout_cls = None  # type: ignore[assignment]

    if ServerError is not None and isinstance(exc, ServerError):
        return True
    if ClientError is not None and isinstance(exc, ClientError):
        # Retry only on rate-limit style client errors
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        return code == 429
    if read_timeout_cls is not None and isinstance(exc, read_timeout_cls):
        return True
    return False


def call_with_retry(
    fn: Callable[[], T],
    *,
    label: str = "gemini",
    max_attempts: int = MAX_ATTEMPTS,
    delays_sec: tuple[int, ...] = RETRY_DELAYS_SEC,
) -> T:
    """Invoke ``fn`` with exponential-backoff retry on transient Gemini errors.

    Args:
        fn: Zero-arg callable that performs the API call. Should raise
            `google.genai.errors.ServerError`, `ClientError(code=429)`, or
            `httpx.ReadTimeout` on transient failures.
        label: Short tag for log messages (e.g. "shot_planner", "vision_judge").
        max_attempts: Maximum total attempts including the first.
        delays_sec: Sleep durations between attempts, indexed 0..max_attempts-2.

    Returns:
        Whatever ``fn`` returns on first success.

    Raises:
        The last exception from ``fn`` if all attempts fail, or any
        non-retriable exception immediately.
    """
    last_exc: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            if not _is_retriable(exc):
                raise
            last_exc = exc
            if attempt >= max_attempts - 1:
                break
            delay = delays_sec[min(attempt, len(delays_sec) - 1)]
            logger.warning(
                "%s: transient Gemini error (%s); retrying in %ds (attempt %d/%d)",
                label, type(exc).__name__, delay, attempt + 2, max_attempts,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc
