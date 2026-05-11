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


def _stub_render_layer(spec, **kwargs):
    """Minimal RGBA stub for all per-element render functions."""
    from PIL import Image
    return Image.new("RGBA", (10, 10))


def _patch_render_layers(monkeypatch, rp, tmp_path):
    """Monkeypatch all per-element render functions + OVERLAYS_DIR for lightweight tests."""
    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "render_left_card_state", _stub_render_layer)
    monkeypatch.setattr(rp, "render_right_card_state", _stub_render_layer)
    monkeypatch.setattr(rp, "render_caption_state", _stub_render_layer)
    monkeypatch.setattr(rp, "render_models_row_state", _stub_render_layer)


_STUB_RECOLOR_FN = lambda b, c, n: [Path(f"r_{i}.png") for i in range(n)]
"""Lightweight recolor stub: returns n fake paths without hitting Gemini."""


def test_render_brief_passes_transition_s_to_compose(monkeypatch, tmp_path):
    """compose() must receive the brief's transition_s."""
    import smm.render_pipeline as rp

    captured = {}

    def fake_compose(**kwargs):
        captured.update(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(rp, "compose", fake_compose)
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    _patch_render_layers(monkeypatch, rp, tmp_path)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    src = FIX.read_text().replace(
        "  transitions: { segment_boundary: alpha_fade }",
        "  transitions: { segment_boundary: alpha_fade }\n  transition_s: 0.7",
    )
    brief_path = tmp_path / "b.yaml"
    brief_path.write_text(src)

    rp.render_brief(brief_path, tmp_path / "test.mp4",
                    rebuild_overlays=True, recolor_fn=_STUB_RECOLOR_FN)
    assert captured.get("transition_s") == 0.7


def test_render_brief_returns_out_path(monkeypatch, tmp_path):
    """render_brief returns the output Path on success."""
    import smm.render_pipeline as rp

    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    _patch_render_layers(monkeypatch, rp, tmp_path)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    out = tmp_path / "reel.mp4"
    result = rp.render_brief(FIX, out, rebuild_overlays=True, recolor_fn=_STUB_RECOLOR_FN)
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

    def stub_render_layer(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    def stub_render_models_row(spec, *, cutouts, **kwargs):
        captured_cutouts.append(list(cutouts))
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    # Redirect OVERLAYS_DIR so .save() in render_brief writes to tmp_path
    # instead of polluting the real assets/smm/combo_overlays/.
    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_left_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_right_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_caption_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_models_row_state", stub_render_models_row)
    # Force rebuild_overlays so render_models_row_state actually runs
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
    # render_models_row_state received the recolored paths, not the random pool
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

    def stub_render_layer(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_left_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_right_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_caption_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_models_row_state", stub_render_layer)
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
        endcard=overrides.pop("endcard", None),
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


def test_spec_cache_key_changes_with_endcard_for_outro_state(tmp_path):
    """FB7: editing endcard.mockup_path or boxes invalidates the outro overlay cache."""
    from smm.brief import EndcardConfig
    from smm.overlays.compose_state import StateSpec
    from PIL import Image

    outro = StateSpec(kind="outro", start_s=27.0, end_s=33.0,
                      base=None, contrast=None, adj=None)

    mockup_a = tmp_path / "a.png"
    mockup_b = tmp_path / "b.png"
    Image.new("RGBA", (100, 100), (255, 0, 0, 255)).save(mockup_a)
    Image.new("RGBA", (100, 100), (0, 255, 0, 255)).save(mockup_b)

    e_a = EndcardConfig(mockup_path=str(mockup_a))
    e_b = EndcardConfig(mockup_path=str(mockup_b))
    e_box_changed = EndcardConfig(mockup_path=str(mockup_a),
                                  mockup_box=(0, 0, 500, 500))
    e_hero_changed = EndcardConfig(mockup_path=str(mockup_a),
                                   hero_box=(0, 0, 500, 500))

    assert _key_for(outro, endcard=e_a) != _key_for(outro, endcard=e_b)
    assert _key_for(outro, endcard=e_a) != _key_for(outro, endcard=e_box_changed)
    assert _key_for(outro, endcard=e_a) != _key_for(outro, endcard=e_hero_changed)


def test_spec_cache_key_endcard_ignored_for_non_outro_state(tmp_path):
    """FB7: endcard fields don't affect the cache key for non-outro specs."""
    from smm.brief import EndcardConfig
    from smm.overlays.compose_state import StateSpec
    from PIL import Image

    half = StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                     base="red", contrast="black", adj="bold")
    mockup = tmp_path / "m.png"
    Image.new("RGBA", (100, 100), (255, 0, 0, 255)).save(mockup)
    e = EndcardConfig(mockup_path=str(mockup))
    assert _key_for(half, endcard=None) == _key_for(half, endcard=e)


def test_spec_cache_key_handles_outro_with_none_fields():
    """Outro StateSpecs have base/contrast/adj=None — must hash without crashing."""
    from smm.overlays.compose_state import StateSpec

    outro = StateSpec(kind="outro", start_s=27.0, end_s=33.0,
                      base=None, contrast=None, adj=None)
    key = _key_for(outro)
    assert isinstance(key, str)
    assert len(key) == 8


def test_render_brief_overlay_filenames_include_per_element_layers(monkeypatch, tmp_path):
    """render_brief writes per-element PNGs under the existing 8-hex spec hash.

    Sub-spec 06b layout: each non-outro state emits 4 PNGs (left_card,
    right_card, caption, models_row); each outro state emits 1 PNG (cta).
    All under filenames containing the 8-hex spec hash so re-renders pick
    up brief edits as before.
    """
    import re
    import smm.render_pipeline as rp

    written_paths: list[Path] = []

    def stub_render_layer(spec, **kwargs):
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
    monkeypatch.setattr(rp, "render_left_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_right_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_caption_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_models_row_state", stub_render_layer)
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

    # Filter to per-element PNGs matching the state_NN_HASH_<element>.png naming scheme.
    pattern = re.compile(
        r"state_\d{2}_[0-9a-f]{8}_(left_card|right_card|caption|models_row)\.png$"
    )
    per_element_paths = [p for p in written_paths if pattern.search(p.name)]

    # Sample brief: 4 non-outro states × 4 layer PNGs = 16 PNGs (no outro in fixture)
    assert len(per_element_paths) == 16, (
        f"expected 16 per-element PNGs; got {len(per_element_paths)}: {per_element_paths}"
    )
    for p in per_element_paths:
        assert pattern.search(p.name), f"unexpected filename: {p.name}"

    # 4 distinct (base, contrast, adj) tuples → 4 distinct keys
    keys = {p.name.split("_")[2] for p in per_element_paths}
    assert len(keys) == 4, f"expected 4 unique keys; got {keys}"


def test_render_brief_outro_state_skips_recolor_fn(monkeypatch, tmp_path):
    """Outro state passes empty cutouts list, recolor_fn not called for outro."""
    import smm.render_pipeline as rp

    captured_calls = []
    models_row_kinds = []

    def stub_recolor(base, contrast, n):
        captured_calls.append((base, contrast, n))
        return [Path(f"r_{base}_{contrast}_{i}.png") for i in range(n)]

    def stub_render_layer(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    def stub_render_models_row(spec, *, cutouts, **kwargs):
        models_row_kinds.append(spec.kind)
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_left_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_right_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_caption_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_models_row_state", stub_render_models_row)
    monkeypatch.setattr(rp, "render_endcard_mockup_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_endcard_hero_state", stub_render_layer)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    # Build brief with outro + endcard (FB7: required when outro is present)
    from PIL import Image
    from smm.brief import load_brief, save_brief
    mockup = tmp_path / "m.png"
    Image.new("RGBA", (10, 10), (255, 255, 255, 255)).save(mockup)
    src = FIX.read_text() + (
        "\noutro:\n  cue_range: [3, 3]\n  text: hi\n  cta_subtitle: bye\n"
    )
    scratch = tmp_path / "scratch.yaml"
    scratch.write_text(src)
    b = load_brief(scratch)
    b.compositor.endcard.mockup_path = str(mockup)
    brief_path = tmp_path / "with_outro.yaml"
    save_brief(b, brief_path)

    rp.render_brief(
        brief_path, tmp_path / "out.mp4",
        rebuild_overlays=True, recolor_fn=stub_recolor,
    )
    # 4 non-outro states → render_models_row_state called 4×
    assert models_row_kinds == ["halfA", "halfB", "halfA", "halfB"]
    # Recolor called 4× for non-outro states + 1× for the outro hero pool (FB7)
    assert len(captured_calls) == 5


def test_spec_cache_key_includes_row_v2_marker():
    """FB9: _spec_cache_key payload contains 'row_v2=1' so old cached PNGs invalidate."""
    from smm.brief import ModelRowConfig
    from smm.overlays.compose_state import StateSpec
    from smm.render_pipeline import _spec_cache_key

    spec = StateSpec(kind="halfA", start_s=0.0, end_s=1.0,
                     base="black", contrast="purple", adj="bold")
    mr = ModelRowConfig()
    key = _spec_cache_key(spec, model_row=mr, legacy_rng=False)
    # Stability: same input → same digest
    key_again = _spec_cache_key(spec, model_row=mr, legacy_rng=False)
    assert key == key_again, "digest unstable for identical input"
    # Pin the post-row_v2 digest. Update this when the cache-key payload
    # changes intentionally (e.g. FB7 endcard fields).
    assert key == "1c85bf43", (
        f"_spec_cache_key digest changed unexpectedly. New value: {key!r}. "
        "If the cache-key payload changed intentionally (e.g. FB7 endcard fields), "
        "update this pin to the new digest."
    )


def test_sample_hero_for_outro_is_deterministic():
    """Same outro spec + same pool → same hero pick on repeat call."""
    from smm.brief import ModelRowConfig
    from smm.overlays.compose_state import StateSpec
    from smm.render_pipeline import _sample_hero_for_outro

    pool = [Path(f"/tmp/c{i}.png") for i in range(9)]
    mr = ModelRowConfig()
    spec = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                     base=None, contrast=None, adj=None)
    h1 = _sample_hero_for_outro(spec, pool=pool, model_row=mr)
    h2 = _sample_hero_for_outro(spec, pool=pool, model_row=mr)
    assert h1 == h2
    assert h1 in pool


def test_sample_hero_for_outro_distinct_specs_diversity():
    """Different specs (differing in cache-key fields) distribute across the pool.

    The cache key hashes (kind, base, contrast, adj, model_row geometry) — not
    timing — so we vary adj to produce distinct seeds and verify that distinct
    seeds spread across the pool.
    """
    from smm.brief import ModelRowConfig
    from smm.overlays.compose_state import StateSpec
    from smm.render_pipeline import _sample_hero_for_outro

    pool = [Path(f"/tmp/c{i}.png") for i in range(9)]
    mr = ModelRowConfig()
    # Vary adj (a cache-key field) to get distinct seeds
    s1 = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                   base=None, contrast=None, adj="bold")
    s2 = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                   base=None, contrast=None, adj="elegant")
    s3 = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                   base=None, contrast=None, adj="minimal")
    picks = {_sample_hero_for_outro(s, pool=pool, model_row=mr)
             for s in (s1, s2, s3)}
    # Three distinct specs against a 9-pool: at least 2 distinct picks expected
    # (probability of all-equal with 3 independent draws from 9 is ~1/81 ≈ 1.2%).
    assert len(picks) >= 2


def test_sample_hero_for_outro_empty_pool_raises():
    """Empty pool must raise — caller's contract is non-empty pool."""
    from smm.brief import ModelRowConfig
    from smm.overlays.compose_state import StateSpec
    from smm.render_pipeline import _sample_hero_for_outro

    spec = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                     base=None, contrast=None, adj=None)
    with pytest.raises(RuntimeError, match="empty"):
        _sample_hero_for_outro(spec, pool=[], model_row=ModelRowConfig())


def test_sample_hero_for_outro_singleton_pool_returns_only_member():
    """Pool of one → that's the pick."""
    from smm.brief import ModelRowConfig
    from smm.overlays.compose_state import StateSpec
    from smm.render_pipeline import _sample_hero_for_outro

    spec = StateSpec(kind="outro", start_s=0.0, end_s=2.0,
                     base=None, contrast=None, adj=None)
    only = Path("/tmp/single.png")
    pick = _sample_hero_for_outro(spec, pool=[only], model_row=ModelRowConfig())
    assert pick == only


def test_render_brief_outro_brief_passes_endcard_overlays_to_compose(monkeypatch, tmp_path):
    """FB7: when brief has an outro, compose() receives non-None endcard overlay lists."""
    import smm.render_pipeline as rp
    from PIL import Image
    from smm.brief import load_brief, save_brief

    captured: dict = {}

    def stub_compose(**kw):
        captured.update(kw)
        return kw["out"]

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", stub_compose)
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_left_card_state", _stub_render_layer)
    monkeypatch.setattr(rp, "render_right_card_state", _stub_render_layer)
    monkeypatch.setattr(rp, "render_caption_state", _stub_render_layer)
    monkeypatch.setattr(rp, "render_models_row_state", _stub_render_layer)
    monkeypatch.setattr(rp, "render_endcard_mockup_state", _stub_render_layer)
    monkeypatch.setattr(rp, "render_endcard_hero_state", _stub_render_layer)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    # Build brief with outro + endcard (mirroring test_render_brief_outro_state_skips_recolor_fn)
    mockup = tmp_path / "m.png"
    Image.new("RGBA", (10, 10), (255, 255, 255, 255)).save(mockup)
    src = FIX.read_text() + (
        "\noutro:\n  cue_range: [3, 3]\n  text: hi\n  cta_subtitle: bye\n"
    )
    scratch = tmp_path / "scratch.yaml"
    scratch.write_text(src)
    b = load_brief(scratch)
    b.compositor.endcard.mockup_path = str(mockup)
    brief_path = tmp_path / "with_outro.yaml"
    save_brief(b, brief_path)

    rp.render_brief(
        brief_path, tmp_path / "out.mp4",
        rebuild_overlays=True,
        recolor_fn=_STUB_RECOLOR_FN,
    )

    assert captured["endcard_mockup_overlays"] is not None, (
        "endcard_mockup_overlays must be non-None when brief has an outro"
    )
    assert captured["endcard_hero_overlays"] is not None, (
        "endcard_hero_overlays must be non-None when brief has an outro"
    )
    # Length matches total state count (4 non-outro halves + 1 outro = 5 states)
    n_states = len(captured["endcard_mockup_overlays"])
    assert len(captured["endcard_hero_overlays"]) == n_states
    # Last state is outro → its endcard PNGs were written for real (file exists).
    assert captured["endcard_mockup_overlays"][-1].exists(), (
        "endcard_mockup PNG for outro state must exist on disk"
    )
    assert captured["endcard_hero_overlays"][-1].exists(), (
        "endcard_hero PNG for outro state must exist on disk"
    )


def test_render_brief_no_outro_brief_passes_none_endcard_overlays(monkeypatch, tmp_path):
    """FB7: when brief has no outro, compose() receives endcard_*_overlays=None."""
    import smm.render_pipeline as rp

    captured: dict = {}

    def stub_compose(**kw):
        captured.update(kw)
        return kw["out"]

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", stub_compose)
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    _patch_render_layers(monkeypatch, rp, tmp_path)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    rp.render_brief(
        FIX, tmp_path / "out.mp4",
        rebuild_overlays=True,
        recolor_fn=_STUB_RECOLOR_FN,
    )

    assert captured["endcard_mockup_overlays"] is None, (
        "endcard_mockup_overlays must be None when brief has no outro"
    )
    assert captured["endcard_hero_overlays"] is None, (
        "endcard_hero_overlays must be None when brief has no outro"
    )
