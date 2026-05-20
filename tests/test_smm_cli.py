import os
import subprocess
import sys
from pathlib import Path


# Project quirk: the source layout requires PYTHONPATH=src for
# `python -m smm` invocations. All subprocess CLI tests need this.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(PROJECT_ROOT / "src")
ENV = {**os.environ, "PYTHONPATH": SRC_PATH}


def test_smm_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "render" in r.stdout


def test_smm_render_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "render", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "brief" in r.stdout
    assert "--out" in r.stdout or "-o" in r.stdout


def test_smm_render_help_shows_legacy_rng():
    r = subprocess.run([sys.executable, "-m", "smm", "render", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "--legacy-rng" in r.stdout


def test_smm_render_missing_brief_fails(tmp_path):
    out = tmp_path / "out.mp4"
    r = subprocess.run(
        [sys.executable, "-m", "smm", "render", "/nonexistent.yaml",
         "-o", str(out)],
        capture_output=True, text=True, env=ENV,
        cwd=str(PROJECT_ROOT),
    )
    assert r.returncode != 0


def test_render_cmd_validates_brief(monkeypatch, tmp_path):
    """The CLI should call validate_brief; injecting a bad brief fails fast."""
    from smm.cli_render import render_cmd
    from argparse import Namespace

    # Use a brief with an invalid color
    fix = Path("tests/fixtures/smm/sample_brief.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text(fix.read_text().replace("base: red", "base: zznotacolor"))

    args = Namespace(
        brief=str(bad), out=str(tmp_path / "out.mp4"),
        rebuild_matte=False, rebuild_overlays=False, legacy_rng=False,
        speedup=1.0,
    )
    rc = render_cmd(args)
    assert rc != 0


def _stub_render_layer(spec, **kwargs):
    from PIL import Image
    return Image.new("RGBA", (10, 10))


def test_render_cmd_passes_brief_transition_s_to_compose(tmp_path, monkeypatch):
    """cli_render.render_cmd must thread brief.compositor.transition_s into compose()."""
    import argparse
    import smm.cli_render as cli_render
    import smm.render_pipeline as rp

    captured = {}

    def fake_compose(**kwargs):
        captured.update(kwargs)
        return kwargs["out"]

    # Mock the heavy steps in render_pipeline (where they now live)
    monkeypatch.setattr(rp, "compose", fake_compose)
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    # Stub all 5 per-element renderers (replacing the pre-FB6 back/front pair).
    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "render_left_card_state", _stub_render_layer)
    monkeypatch.setattr(rp, "render_right_card_state", _stub_render_layer)
    monkeypatch.setattr(rp, "render_caption_state", _stub_render_layer)
    monkeypatch.setattr(rp, "render_models_row_state", _stub_render_layer)
    # Ensure cutouts dir glob returns enough fake paths
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    # Build a brief in memory with transition_s=0.7
    fix = PROJECT_ROOT / "tests" / "fixtures" / "smm" / "sample_brief.yaml"
    src = fix.read_text()
    # Inject transition_s under the compositor block
    src = src.replace(
        "  transitions: { segment_boundary: alpha_fade }",
        "  transitions: { segment_boundary: alpha_fade }\n  transition_s: 0.7",
    )
    brief_path = tmp_path / "b.yaml"
    brief_path.write_text(src)

    # Stub recolor_for_segment so it doesn't hit Gemini/RVM
    monkeypatch.setattr(rp, "recolor_for_segment",
                        lambda b, c, n: [Path(f"r_{i}.png") for i in range(n)])

    args = argparse.Namespace(
        brief=str(brief_path),
        out=str(tmp_path / "test.mp4"),
        rebuild_matte=False,
        rebuild_overlays=True,
        legacy_rng=False,
        speedup=1.0,
    )
    cli_render.render_cmd(args)
    assert captured.get("transition_s") == 0.7, (
        f"compose() was called with transition_s={captured.get('transition_s')!r}, expected 0.7"
    )


def test_render_parser_accepts_speedup():
    import smm.cli_render as cr
    captured = {}
    orig = cr.render_cmd
    cr.render_cmd = lambda a: captured.update(vars(a)) or 0
    try:
        from smm.cli import main as cli_main
        cli_main(["render", "b.yaml", "-o", "o.mp4", "--speedup", "1.5"])
    finally:
        cr.render_cmd = orig
    assert captured["speedup"] == 1.5


def test_render_parser_speedup_defaults_to_one():
    import smm.cli_render as cr
    captured = {}
    orig = cr.render_cmd
    cr.render_cmd = lambda a: captured.update(vars(a)) or 0
    try:
        from smm.cli import main as cli_main
        cli_main(["render", "b.yaml", "-o", "o.mp4"])
    finally:
        cr.render_cmd = orig
    assert captured["speedup"] == 1.0
