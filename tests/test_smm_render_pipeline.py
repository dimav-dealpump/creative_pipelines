"""Tests for `render_brief()` — the callable extracted from cli_render.render_cmd."""
from __future__ import annotations

from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIX = PROJECT_ROOT / "tests" / "fixtures" / "smm" / "sample_brief.yaml"


def test_render_brief_validates_brief(monkeypatch, tmp_path):
    """Bad brief surfaces as RuntimeError (not silent fallback)."""
    from smm.render_pipeline import render_brief

    bad = tmp_path / "bad.yaml"
    bad.write_text(FIX.read_text().replace("base: red", "base: chartreuse"))
    with pytest.raises(RuntimeError):
        render_brief(bad, tmp_path / "out.mp4")


def test_render_brief_passes_transition_s_to_compose(monkeypatch, tmp_path):
    """compose() must receive the brief's transition_s."""
    import smm.render_pipeline as rp

    captured = {}

    def fake_compose(**kwargs):
        captured.update(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(rp, "compose", fake_compose)
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr("pathlib.Path.exists", lambda self: True)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    src = FIX.read_text().replace(
        "  transitions: { default: alpha_fade, segment_boundary: alpha_fade }",
        "  transitions: { default: alpha_fade, segment_boundary: alpha_fade }\n  transition_s: 0.7",
    )
    brief_path = tmp_path / "b.yaml"
    brief_path.write_text(src)

    rp.render_brief(brief_path, tmp_path / "test.mp4")
    assert captured.get("transition_s") == 0.7


def test_render_brief_returns_out_path(monkeypatch, tmp_path):
    """render_brief returns the output Path on success."""
    import smm.render_pipeline as rp

    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr("pathlib.Path.exists", lambda self: True)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    out = tmp_path / "reel.mp4"
    result = rp.render_brief(FIX, out)
    assert result == out


def test_render_brief_missing_brief_raises_filenotfound(tmp_path):
    from smm.render_pipeline import render_brief
    with pytest.raises(FileNotFoundError):
        render_brief(tmp_path / "missing.yaml", tmp_path / "out.mp4")


def test_render_brief_too_few_cutouts_raises(monkeypatch, tmp_path):
    """Fewer than 4 cutouts in CUTOUTS_DIR is fatal."""
    import smm.render_pipeline as rp

    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    # Empty cutouts directory
    monkeypatch.setattr("pathlib.Path.glob", lambda self, p: [])
    with pytest.raises(RuntimeError, match="cutouts"):
        rp.render_brief(FIX, tmp_path / "out.mp4")
