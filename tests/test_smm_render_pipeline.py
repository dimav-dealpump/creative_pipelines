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
    bad.write_text(FIX.read_text().replace("base: red", "base: zznotacolor"))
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
    # Force rebuild_overlays so render_models_row_state actually runs.
    # Pool size 20 is intentionally larger than CompositorConfig.model_pool_size
    # (default 12) so the pool-cap path doesn't interfere with this assertion.
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(20)],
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


def test_render_brief_caps_pool_size_to_available_cutouts(
    monkeypatch, tmp_path,
):
    """When CUTOUTS_DIR has fewer images than compositor.model_pool_size, the
    render pipeline must cap the pool_size passed to recolor_fn — otherwise
    recolor_for_segment hits 'only N fresh sources available' and aborts.
    Regression: observed 2026-05-12 with pool of 9 against default pool_size=12."""
    import smm.render_pipeline as rp

    captured_calls = []

    def stub_recolor(base, contrast, n):
        captured_calls.append((base, contrast, n))
        return [Path(f"recolored_{base}_{contrast}_{i}.png") for i in range(n)]

    def stub_render_layer(spec, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    def stub_render_models_row(spec, *, cutouts, **kwargs):
        from PIL import Image
        return Image.new("RGBA", (10, 10))

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "render_left_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_right_card_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_caption_state", stub_render_layer)
    monkeypatch.setattr(rp, "render_models_row_state", stub_render_models_row)
    # Pool of 9 cutouts (smaller than the default model_pool_size=12)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(9)],
    )

    with pytest.warns(UserWarning, match="model_pool_size=12"):
        rp.render_brief(
            FIX, tmp_path / "out.mp4",
            rebuild_overlays=True,
            recolor_fn=stub_recolor,
        )

    # Every recolor call must request at most 9 (the pool size), not 12
    assert captured_calls, "stub_recolor was never called"
    for (_, _, n) in captured_calls:
        assert n == 9, f"expected pool_size capped to 9 (cutouts available), got {n}"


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
        outro_template=overrides.pop("outro_template", None),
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


def test_spec_cache_key_changes_with_outro_template_for_outro_state(tmp_path):
    """Editing any outro_template field (clip paths, mtimes, tunables) must invalidate
    the outro state's cache key."""
    from smm.brief import OutroTemplateConfig
    from smm.overlays.compose_state import StateSpec

    clothes = tmp_path / "clothes.mp4"; clothes.write_bytes(b"a")
    quiz = tmp_path / "quiz.mp4"; quiz.write_bytes(b"b")
    outro = StateSpec(kind="outro", start_s=10.0, end_s=14.0,
                      base=None, contrast=None, adj=None)
    ot_a = OutroTemplateConfig(
        clothes_clip_path=str(clothes), quiz_clip_path=str(quiz),
    )
    ot_pct = OutroTemplateConfig(
        clothes_clip_path=str(clothes), quiz_clip_path=str(quiz),
        phase_a_pip_pct=0.30,
    )
    ot_margin = OutroTemplateConfig(
        clothes_clip_path=str(clothes), quiz_clip_path=str(quiz),
        corner_margin_px=48,
    )
    # different clip paths → different key
    clothes2 = tmp_path / "clothes2.mp4"; clothes2.write_bytes(b"c")
    ot_path = OutroTemplateConfig(
        clothes_clip_path=str(clothes2), quiz_clip_path=str(quiz),
    )
    quiz2 = tmp_path / "quiz2.mp4"; quiz2.write_bytes(b"d")
    ot_quiz_path = OutroTemplateConfig(
        clothes_clip_path=str(clothes), quiz_clip_path=str(quiz2),
    )
    ot_phase_b_pct = OutroTemplateConfig(
        clothes_clip_path=str(clothes), quiz_clip_path=str(quiz),
        phase_b_quiz_pct=0.25,
    )
    ot_chroma_sim = OutroTemplateConfig(
        clothes_clip_path=str(clothes), quiz_clip_path=str(quiz),
        chroma_similarity=0.15,
    )
    ot_chroma_blend = OutroTemplateConfig(
        clothes_clip_path=str(clothes), quiz_clip_path=str(quiz),
        chroma_blend=0.08,
    )
    assert _key_for(outro, outro_template=ot_a) != _key_for(outro, outro_template=ot_pct)
    assert _key_for(outro, outro_template=ot_a) != _key_for(outro, outro_template=ot_margin)
    assert _key_for(outro, outro_template=ot_a) != _key_for(outro, outro_template=ot_path)
    assert _key_for(outro, outro_template=ot_a) != _key_for(outro, outro_template=ot_quiz_path)
    assert _key_for(outro, outro_template=ot_a) != _key_for(outro, outro_template=ot_phase_b_pct)
    assert _key_for(outro, outro_template=ot_a) != _key_for(outro, outro_template=ot_chroma_sim)
    assert _key_for(outro, outro_template=ot_a) != _key_for(outro, outro_template=ot_chroma_blend)


def test_spec_cache_key_changes_when_clip_mtime_changes(tmp_path):
    """Touching either clip file (changing its mtime) invalidates the cache key."""
    import os
    from smm.brief import OutroTemplateConfig
    from smm.overlays.compose_state import StateSpec

    clothes = tmp_path / "clothes.mp4"; clothes.write_bytes(b"a")
    quiz = tmp_path / "quiz.mp4"; quiz.write_bytes(b"b")
    outro = StateSpec(kind="outro", start_s=10.0, end_s=14.0,
                      base=None, contrast=None, adj=None)
    ot = OutroTemplateConfig(
        clothes_clip_path=str(clothes), quiz_clip_path=str(quiz),
    )
    baseline = _key_for(outro, outro_template=ot)
    # bump clothes mtime by 1 day
    new_mtime = os.path.getmtime(clothes) + 86400
    os.utime(clothes, (new_mtime, new_mtime))
    after_clothes_touch = _key_for(outro, outro_template=ot)
    assert baseline != after_clothes_touch
    # bump quiz mtime too (combined-change scenario)
    new_quiz_mtime = os.path.getmtime(quiz) + 86400
    os.utime(quiz, (new_quiz_mtime, new_quiz_mtime))
    after_both_touch = _key_for(outro, outro_template=ot)
    assert after_clothes_touch != after_both_touch
    assert baseline != after_both_touch


def test_spec_cache_key_outro_template_ignored_for_non_outro_state(tmp_path):
    """outro_template fields don't affect cache key for non-outro specs."""
    from smm.brief import OutroTemplateConfig
    from smm.overlays.compose_state import StateSpec

    clothes = tmp_path / "clothes.mp4"; clothes.write_bytes(b"a")
    quiz = tmp_path / "quiz.mp4"; quiz.write_bytes(b"b")
    half = StateSpec(kind="halfA", start_s=0, end_s=10,
                     base="red", contrast="black", adj="bold")
    ot = OutroTemplateConfig(
        clothes_clip_path=str(clothes), quiz_clip_path=str(quiz),
    )
    assert _key_for(half, outro_template=None) == _key_for(half, outro_template=ot)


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
    """Outro state: recolor_fn is NOT called for the outro state itself."""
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
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    # Build brief with outro + outro_template (required when outro is present)
    from smm.brief import load_brief, save_brief
    clothes = tmp_path / "clothes.mp4"; clothes.write_bytes(b"x")
    quiz = tmp_path / "quiz.mp4"; quiz.write_bytes(b"x")
    src = FIX.read_text() + (
        "\noutro:\n  cue_range: [3, 3]\n  text: hi\n  cta_subtitle: bye\n"
    )
    scratch = tmp_path / "scratch.yaml"
    scratch.write_text(src)
    b = load_brief(scratch)
    b.compositor.outro_template.clothes_clip_path = str(clothes)
    b.compositor.outro_template.quiz_clip_path = str(quiz)
    brief_path = tmp_path / "with_outro.yaml"
    save_brief(b, brief_path)

    rp.render_brief(
        brief_path, tmp_path / "out.mp4",
        rebuild_overlays=True, recolor_fn=stub_recolor,
    )
    # 4 non-outro states → render_models_row_state called 4×
    assert models_row_kinds == ["halfA", "halfB", "halfA", "halfB"]
    # Recolor called exactly 4× (non-outro states only); outro no longer calls recolor
    assert len(captured_calls) == 4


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


def test_render_brief_outro_passes_clothes_and_quiz_clip_paths_to_compose(
    monkeypatch, tmp_path,
):
    """When brief has an outro, compose() receives non-None outro_clothes_overlays
    and outro_quiz_overlays whose outro-state entries match the brief's clip paths."""
    import smm.render_pipeline as rp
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
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    clothes = tmp_path / "clothes.mp4"; clothes.write_bytes(b"x")
    quiz = tmp_path / "quiz.mp4"; quiz.write_bytes(b"x")
    src = FIX.read_text() + (
        "\noutro:\n  cue_range: [3, 3]\n  text: hi\n  cta_subtitle: bye\n"
    )
    scratch = tmp_path / "scratch.yaml"
    scratch.write_text(src)
    b = load_brief(scratch)
    b.compositor.outro_template.clothes_clip_path = str(clothes)
    b.compositor.outro_template.quiz_clip_path = str(quiz)
    brief_path = tmp_path / "with_outro.yaml"
    save_brief(b, brief_path)

    rp.render_brief(
        brief_path, tmp_path / "out.mp4",
        rebuild_overlays=True,
        recolor_fn=_STUB_RECOLOR_FN,
    )

    assert captured["outro_clothes_overlays"] is not None, (
        "outro_clothes_overlays must be non-None when brief has an outro"
    )
    assert captured["outro_quiz_overlays"] is not None, (
        "outro_quiz_overlays must be non-None when brief has an outro"
    )
    # Length matches total state count (4 non-outro halves + 1 outro = 5 states)
    n_states = len(captured["outro_clothes_overlays"])
    assert n_states == 5
    assert len(captured["outro_quiz_overlays"]) == n_states
    # Last state is outro → its clip paths match the brief
    assert captured["outro_clothes_overlays"][-1] == clothes
    assert captured["outro_quiz_overlays"][-1] == quiz


def test_render_brief_no_outro_brief_passes_none_outro_clip_overlays(
    monkeypatch, tmp_path,
):
    """When brief has no outro, compose() receives outro_clothes_overlays=None
    and outro_quiz_overlays=None."""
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

    assert captured["outro_clothes_overlays"] is None, (
        "outro_clothes_overlays must be None when brief has no outro"
    )
    assert captured["outro_quiz_overlays"] is None, (
        "outro_quiz_overlays must be None when brief has no outro"
    )


def test_render_brief_rejects_outro_shorter_than_phase_a(monkeypatch, tmp_path):
    """If the outro state's duration is < 1.5s, render_brief raises RuntimeError."""
    import smm.render_pipeline as rp
    from smm.overlays.compose_state import StateSpec

    # monkeypatch compose to raise if called (it shouldn't be reached)
    def should_not_compose(**kw):
        raise AssertionError("compose() must not be called when outro is too short")

    # Inject a state_specs list with a 0.8s outro to trigger the guard
    def fake_brief_to_state_specs(brief, cues):
        return [
            StateSpec(kind="halfA", start_s=0.0, end_s=5.0,
                      base="red", contrast="black", adj="bold"),
            StateSpec(kind="outro", start_s=5.0, end_s=5.8,  # 0.8s < 1.5s
                      base=None, contrast=None, adj=None),
        ]

    monkeypatch.setattr(rp, "OVERLAYS_DIR", tmp_path / "overlays")
    monkeypatch.setattr(rp, "compose", should_not_compose)
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "brief_to_state_specs", fake_brief_to_state_specs)
    _patch_render_layers(monkeypatch, rp, tmp_path)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )

    clothes = tmp_path / "clothes.mp4"; clothes.write_bytes(b"x")
    quiz = tmp_path / "quiz.mp4"; quiz.write_bytes(b"x")
    src = FIX.read_text() + (
        "\noutro:\n  cue_range: [3, 3]\n  text: hi\n  cta_subtitle: bye\n"
    )
    from smm.brief import load_brief, save_brief
    scratch = tmp_path / "scratch.yaml"
    scratch.write_text(src)
    b = load_brief(scratch)
    b.compositor.outro_template.clothes_clip_path = str(clothes)
    b.compositor.outro_template.quiz_clip_path = str(quiz)
    brief_path = tmp_path / "short_outro.yaml"
    save_brief(b, brief_path)

    with pytest.raises(RuntimeError, match="at least 1.5s"):
        rp.render_brief(
            brief_path, tmp_path / "out.mp4",
            rebuild_overlays=True,
            recolor_fn=_STUB_RECOLOR_FN,
        )


# ---------------------------------------------------------------------------
# Helpers for speedup tests
# ---------------------------------------------------------------------------

def _write_brief_with(tmp_path: Path, *, speedup: float) -> Path:
    """Copy sample_brief.yaml to tmp_path, set compositor.speedup, return the path."""
    from smm.brief import load_brief, save_brief
    brief_path = tmp_path / "brief.yaml"
    brief_path.write_text(FIX.read_text())
    b = load_brief(brief_path)
    b.compositor.speedup = speedup
    save_brief(b, brief_path)
    return brief_path


def _stub_cutouts(n: int) -> list[Path]:
    """Return n fake cutout paths without touching the filesystem."""
    return [Path(f"c{i}.png") for i in range(n)]


# ---------------------------------------------------------------------------
# Task 5: render_brief speedup wiring tests
# ---------------------------------------------------------------------------

def test_render_brief_forwards_speedup_from_brief(tmp_path, monkeypatch):
    """render_brief reads brief.compositor.speedup and forwards to compose."""
    import smm.render_pipeline as rp
    captured = {}

    def _fake_compose(**kw):
        captured.update(kw)
        return kw["out"]

    monkeypatch.setattr(rp, "compose", _fake_compose)
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: None)
    _patch_render_layers(monkeypatch, rp, tmp_path)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )
    bp = _write_brief_with(tmp_path, speedup=1.5)
    rp.render_brief(bp, tmp_path / "o.mp4",
                    recolor_fn=lambda b, c, n: _stub_cutouts(n))
    assert captured["speedup"] == 1.5


def test_render_brief_speedup_override_beats_brief(tmp_path, monkeypatch):
    """CLI override (speedup_override) takes precedence over the brief value."""
    import smm.render_pipeline as rp
    captured = {}
    monkeypatch.setattr(rp, "compose",
                        lambda **kw: captured.update(kw) or kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: None)
    _patch_render_layers(monkeypatch, rp, tmp_path)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )
    bp = _write_brief_with(tmp_path, speedup=1.5)
    rp.render_brief(bp, tmp_path / "o.mp4", speedup_override=1.25,
                    recolor_fn=lambda b, c, n: _stub_cutouts(n))
    assert captured["speedup"] == 1.25


def test_render_brief_rejects_out_of_range_override(tmp_path, monkeypatch):
    """Override bypasses validate_brief — render_brief itself must reject."""
    import smm.render_pipeline as rp
    monkeypatch.setattr(rp, "compose", lambda **kw: kw["out"])
    monkeypatch.setattr(rp, "matte_speaker", lambda **kw: None)
    _patch_render_layers(monkeypatch, rp, tmp_path)
    monkeypatch.setattr(
        "pathlib.Path.glob",
        lambda self, p: [Path(f"c{i}.png") for i in range(10)],
    )
    bp = _write_brief_with(tmp_path, speedup=1.0)
    with pytest.raises(RuntimeError, match="speedup must be in"):
        rp.render_brief(bp, tmp_path / "o.mp4", speedup_override=3.0,
                        recolor_fn=lambda b, c, n: _stub_cutouts(n))
