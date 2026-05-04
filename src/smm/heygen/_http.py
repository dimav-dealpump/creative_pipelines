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
            if not line or line.startswith("#"):
                continue
            if line.startswith("HEYGEN_API_KEY="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    return value
                # Empty value → fall through to "not set" error below
                break
    raise HeygenError(
        "HEYGEN_API_KEY not set (checked env and PROJECT_ROOT/.env)"
    )


def make_client(
    *,
    api_key: str,
    timeout: httpx.Timeout | None = None,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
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
    sleep_fn: Callable[[float], None] | None = None,
) -> httpx.Response:
    """Issue an HTTP request, retrying transient 5xx with exponential backoff.

    Raises HeygenAPIError on:
      - any 4xx (no retry)
      - 5xx after MAX_5XX_RETRIES exhausted

    The `sleep_fn` injection keeps tests fast (pass `lambda _: None`).
    """
    if sleep_fn is None:
        sleep_fn = time.sleep
    last_resp: httpx.Response | None = None
    for attempt in range(MAX_5XX_RETRIES):
        try:
            resp = client.request(method, url, json=json)
        except httpx.HTTPError as e:
            if attempt + 1 == MAX_5XX_RETRIES:
                raise HeygenAPIError(0, f"network error: {e}") from e
            sleep_fn(RETRY_BASE_DELAY_S * (2 ** attempt))
            continue

        if resp.status_code < 400:
            return resp
        if resp.status_code < 500:
            try:
                body = resp.json()
            except (ValueError, httpx.DecodingError):
                body = resp.text
            raise HeygenAPIError(resp.status_code, body)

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
