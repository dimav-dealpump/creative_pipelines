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
    """Default path: recolor_fn is called for each non-outro state with (base, contrast, model_pool_size)."""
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
    from smm.brief import CompositorConfig
    expected_pool_size = CompositorConfig().model_pool_size
    assert len(captured_calls) == 4
    assert captured_calls[0] == ("red", "black", expected_pool_size)
    assert captured_calls[1] == ("red", "cream", expected_pool_size)
    assert captured_calls[2] == ("pink", "white", expected_pool_size)
    assert captured_calls[3] == ("pink", "navy", expected_pool_size)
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


def _key_for(spec, **overrides):
    """Compute a cache key with default ModelRowConfig + legacy_rng=False."""
    from smm.brief import ModelRowConfig
    from smm.render_pipeline import _spec_cache_key
    return _spec_cache_key(
        spec,
        model_row=overrides.pop("model_row", ModelRowConfig()),
        legacy_rng=overrides.pop("legacy_rng", False),
        outro_text=overrides.pop("outro_text", None),
        outro_cta_subtitle=overrides.pop("outro_cta_subtitle", None),
    )


def test_spec_cache_key_changes_with_base_contrast_adj():
    """Editing any of (kind, base, contrast, adj) must invalidate the overlay cache.

    Pre-fix the overlay PNG was keyed only by state index; editing a brief's
    base/contrast and re-running smm render silently composited stale recolored
    cutouts onto fresh back cards.
    """
    from smm.overlays.compose_state import StateSpec

    base = StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                     base="red", contrast="black", adj="bold")
    assert _key_for(base) == _key_for(base)  # stable
    # Each field flip yields a different key
    assert _key_for(base) != _key_for(
        StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                  base="blue", contrast="black", adj="bold")
    )
    assert _key_for(base) != _key_for(
        StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                  base="red", contrast="white", adj="bold")
    )
    assert _key_for(base) != _key_for(
        StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                  base="red", contrast="black", adj="elegant")
    )
    assert _key_for(base) != _key_for(
        StateSpec(kind="halfB", start_s=0.0, end_s=2.0,
                  base="red", contrast="black", adj="bold")
    )


def test_spec_cache_key_changes_with_model_row_geometry():
    """Editing slot_w/slot_h/overlap/y_offset must invalidate the cache."""
    from smm.brief import ModelRowConfig
    from smm.overlays.compose_state import StateSpec

    spec = StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                     base="red", contrast="black", adj="bold")
    assert _key_for(spec) != _key_for(spec, model_row=ModelRowConfig(slot_w=999))
    assert _key_for(spec) != _key_for(spec, model_row=ModelRowConfig(slot_h=999))
    assert _key_for(spec) != _key_for(spec, model_row=ModelRowConfig(overlap=0.99))
    assert _key_for(spec) != _key_for(spec, model_row=ModelRowConfig(y_offset=999))


def test_spec_cache_key_changes_with_legacy_rng_flag():
    """legacy_rng=True picks cutouts via Random(42).sample, non-legacy via
    recolor_for_segment — same spec, different cutouts, must be different keys."""
    from smm.overlays.compose_state import StateSpec

    spec = StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                     base="red", contrast="black", adj="bold")
    assert _key_for(spec, legacy_rng=False) != _key_for(spec, legacy_rng=True)


def test_spec_cache_key_changes_with_outro_text():
    """Editing outro CTA copy must invalidate the outro overlay PNG."""
    from smm.overlays.compose_state import StateSpec

    outro = StateSpec(kind="outro", start_s=27.0, end_s=33.0,
                      base=None, contrast=None, adj=None)
    a = _key_for(outro, outro_text="FIND YOUR STYLE",
                 outro_cta_subtitle="COMMENT QUIZ → BIO")
    b = _key_for(outro, outro_text="WHICH PALETTE?",
                 outro_cta_subtitle="COMMENT QUIZ → BIO")
    c = _key_for(outro, outro_text="FIND YOUR STYLE",
                 outro_cta_subtitle="DM US")
    assert a != b
    assert a != c
    assert b != c


def test_spec_cache_key_handles_outro_with_none_fields():
    """Outro StateSpecs have base/contrast/adj=None — must hash without crashing."""
    from smm.overlays.compose_state import StateSpec

    outro = StateSpec(kind="outro", start_s=27.0, end_s=33.0,
                      base=None, contrast=None, adj=None)
    key = _key_for(outro)
    assert isinstance(key, str)
    assert len(key) == 8


def test_render_brief_overlay_filenames_include_spec_key(monkeypatch, tmp_path):
    """render_brief writes overlay PNGs to filenames containing the 8-hex spec hash.

    Asserts the filename pattern state_NN_<8hex>_back|front.png and that
    distinct (base, contrast, adj) tuples produce distinct hashes (so 4 states
    of the sample brief yield 4 distinct keys).
    """
    import re
    import smm.render_pipeline as rp

    written_paths: list[Path] = []

    def stub_render_back(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    def stub_render_front(spec, *, cutouts, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    from PIL import Image as _PILImage
    real_save = _PILImage.Image.save

    def capture_save(self, fp, *a, **kw):
        written_paths.append(Path(fp))
        return real_save(self, fp, *a, **kw)

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_back_state", stub_render_back)
    monkeypatch.setattr(rp, "render_front_state", stub_render_front)
    monkeypatch.setattr(_PILImage.Image, "save", capture_save)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    rp.render_brief(
        FIX, tmp_path / "out.mp4",
        rebuild_overlays=True,
        recolor_fn=lambda b, c, n: [Path(f"r_{i}.png") for i in range(n)],
    )
    # 4 states × 2 (back + front) = 8 PNGs written
    assert len(written_paths) == 8
    pattern = re.compile(r"state_\d{2}_[0-9a-f]{8}_(back|front)\.png$")
    for p in written_paths:
        assert pattern.search(p.name), f"unexpected filename: {p.name}"
    # Sample brief has 4 distinct (base, contrast, adj) tuples → 4 distinct keys
    back_keys = [p.name.split("_")[2] for p in written_paths if "_back" in p.name]
    assert len(set(back_keys)) == 4, f"expected 4 unique keys; got {back_keys}"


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
