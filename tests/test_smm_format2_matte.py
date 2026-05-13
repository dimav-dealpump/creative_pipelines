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


# ---------------------------------------------------------------------------
# template_sha
# ---------------------------------------------------------------------------

import hashlib
from pathlib import Path

import pytest

from smm.format2.matte_cache import template_sha


def test_template_sha_is_64_char_sha256_hex(tmp_path):
    src = tmp_path / "t.mp4"
    src.write_bytes(b"hello world")
    h = template_sha(src)
    assert isinstance(h, str)
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_template_sha_matches_hashlib(tmp_path):
    src = tmp_path / "t.mp4"
    payload = b"hello world"
    src.write_bytes(payload)
    assert template_sha(src) == hashlib.sha256(payload).hexdigest()


def test_template_sha_deterministic_for_same_bytes(tmp_path):
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    a.write_bytes(b"X" * 1024)
    b.write_bytes(b"X" * 1024)
    assert template_sha(a) == template_sha(b)


def test_template_sha_differs_across_files(tmp_path):
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    a.write_bytes(b"AAA")
    b.write_bytes(b"BBB")
    assert template_sha(a) != template_sha(b)


def test_template_sha_raises_on_missing_file(tmp_path):
    with pytest.raises(Format2MatteError, match="not found"):
        template_sha(tmp_path / "nope.mp4")
