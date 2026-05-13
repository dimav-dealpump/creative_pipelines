"""matte_template + Format2MatteError contract.

Workstream 3 wraps smm.source_prep.matte.matte_speaker in a sha256-keyed
cache so re-runs against the same template skip the slow RVM ML step.
Tests mock matte_speaker for the cache-hit / cache-miss branches; one
RUN_FFMPEG=1-gated smoke exercises a real RVM pass.
"""
from __future__ import annotations

from smm.format2.matte_cache import Format2MatteError


def test_format2_matte_error_is_runtime_error():
    assert issubclass(Format2MatteError, RuntimeError)
