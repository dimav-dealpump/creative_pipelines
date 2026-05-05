"""Tests for `render_brief()` — the callable extracted from cli_render.render_cmd."""
from __future__ import annotations

from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIX = PROJECT_ROOT / "tests" / "fixtures" / "smm" / "sample_brief.yaml"


def test_render_brief_validates_brief(tmp_path):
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


def test_render_pipeline_caption_y_formula():
    """Sub-spec 06 v1: render_pipeline derives caption_y from canvas_h, slot_h, y_offset.

    Rule: caption_y = canvas_h - slot_h - y_offset - 220.
    For default brief (slot_h=700, y_offset=60, canvas_h=1920): caption_y == 940.
    """
    from smm.render_pipeline import _caption_y_for_row
    assert _caption_y_for_row(canvas_h=1920, slot_h=700, y_offset=60) == 940
    assert _caption_y_for_row(canvas_h=1920, slot_h=540, y_offset=20) == 1140
    # Defensive: clamps negative results to 0
    assert _caption_y_for_row(canvas_h=1920, slot_h=1800, y_offset=200) == 0  # would be -300
    assert _caption_y_for_row(canvas_h=1920, slot_h=1700, y_offset=0) == 0    # exactly 0


def test_render_brief_calls_recolor_fn_for_each_non_outro_state(
    monkeypatch, tmp_path,
):
    """Default path: recolor_fn is called for each non-outro state with (base, contrast, 4)."""
    import smm.render_pipeline as rp

    captured_calls = []
    captured_cutouts = []

    def stub_recolor(base, contrast, n):
        captured_calls.append((base, contrast, n))
        return [Path(f"recolored_{base}_{contrast}_{i}.png") for i in range(n)]

    def stub_render_back(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    def stub_render_front(spec, *, cutouts, **kwargs):
        captured_cutouts.append(list(cutouts))
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    # Redirect OVERLAYS_DIR so .save() in render_brief writes to tmp_path
    # instead of polluting the real assets/smm/combo_overlays/.
    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_back_state", stub_render_back)
    monkeypatch.setattr(rp, "render_front_state", stub_render_front)
    # Force rebuild_overlays so render_front_state actually runs
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    rp.render_brief(
        FIX, tmp_path / "out.mp4",
        rebuild_overlays=True,
        recolor_fn=stub_recolor,
    )
    # Sample brief: 2 segments × 2 halves = 4 non-outro states
    assert len(captured_calls) == 4
    assert captured_calls[0] == ("red", "black", 4)
    assert captured_calls[1] == ("red", "cream", 4)
    assert captured_calls[2] == ("pink", "white", 4)
    assert captured_calls[3] == ("pink", "navy", 4)
    # render_front_state received the recolored paths, not the random pool
    for cuts in captured_cutouts:
        assert all("recolored_" in p.name for p in cuts)
        assert len(cuts) == 4


def test_render_brief_legacy_rng_path_does_not_call_recolor_fn(
    monkeypatch, tmp_path,
):
    """legacy_rng=True keeps the random-pool path; recolor_fn must not be called."""
    import smm.render_pipeline as rp

    recolor_calls = []

    def stub_recolor(base, contrast, n):
        recolor_calls.append((base, contrast, n))
        return []

    def stub_render_back(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    def stub_render_front(spec, *, cutouts, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_back_state", stub_render_back)
    monkeypatch.setattr(rp, "render_front_state", stub_render_front)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    rp.render_brief(
        FIX, tmp_path / "out.mp4",
        rebuild_overlays=True,
        legacy_rng=True,
        recolor_fn=stub_recolor,
    )
    assert recolor_calls == []


def test_render_brief_outro_state_skips_recolor_fn(monkeypatch, tmp_path):
    """Outro state passes empty cutouts list, recolor_fn not called for outro."""
    import smm.render_pipeline as rp

    captured_calls = []
    captured_cutouts_per_kind = []

    def stub_recolor(base, contrast, n):
        captured_calls.append((base, contrast, n))
        return [Path(f"r_{base}_{contrast}_{i}.png") for i in range(n)]

    def stub_render_back(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    def stub_render_front(spec, *, cutouts, **kwargs):
        captured_cutouts_per_kind.append((spec.kind, list(cutouts)))
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_back_state", stub_render_back)
    monkeypatch.setattr(rp, "render_front_state", stub_render_front)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    # Build brief with outro
    src = FIX.read_text() + (
        "\noutro:\n  cue_range: [3, 3]\n  text: hi\n  cta_subtitle: bye\n"
    )
    brief_path = tmp_path / "with_outro.yaml"
    brief_path.write_text(src)

    rp.render_brief(
        brief_path, tmp_path / "out.mp4",
        rebuild_overlays=True, recolor_fn=stub_recolor,
    )
    # 4 non-outro states + 1 outro = 5 calls to render_front_state
    kinds = [k for k, _ in captured_cutouts_per_kind]
    assert kinds == ["halfA", "halfB", "halfA", "halfB", "outro"]
    # Outro got empty cutouts
    outro_cutouts = next(c for k, c in captured_cutouts_per_kind if k == "outro")
    assert outro_cutouts == []
    # Recolor only called 4× (not for outro)
    assert len(captured_calls) == 4
