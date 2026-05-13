"""Format-2 overlay renderers — public surface + path constant.

WS4 ships two PIL renderers (render_collage, render_reveal) that produce
1080×1920 RGBA PNG overlays consumed by the WS5 compositor. This module
establishes the public surface; renderer bodies land in Tasks 2 and 3.

Spec: docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md
"""
from __future__ import annotations

from pathlib import Path

import pytest

from smm.format2.overlays import (
    Format2OverlayError,
    render_collage,
    render_reveal,
)
from smm.paths import FORMAT2_OVERLAYS_RUN_SUBDIR


def test_overlays_run_subdir_constant():
    assert FORMAT2_OVERLAYS_RUN_SUBDIR == "overlays"
    assert isinstance(FORMAT2_OVERLAYS_RUN_SUBDIR, str)


def test_format2_overlay_error_subclasses_runtime_error():
    assert issubclass(Format2OverlayError, RuntimeError)


def test_render_collage_signature_kw_only(tmp_path):
    with pytest.raises(NotImplementedError):
        render_collage(
            portraits={
                "summer": tmp_path / "s.png",
                "spring": tmp_path / "p.png",
                "autumn": tmp_path / "a.png",
                "winter": tmp_path / "w.png",
            },
            name="Jessica Alba",
            output_path=tmp_path / "collage.png",
        )


def test_render_reveal_signature_kw_only(tmp_path):
    with pytest.raises(NotImplementedError):
        render_reveal(
            portrait_path=tmp_path / "s.png",
            season="summer",
            output_path=tmp_path / "reveal_summer.png",
        )
