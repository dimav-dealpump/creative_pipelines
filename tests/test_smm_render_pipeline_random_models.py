"""FB3: render_brief samples 4-of-N model paths per segment with a stable per-spec seed."""
from __future__ import annotations

from pathlib import Path

from smm.brief import ModelRowConfig
from smm.overlays.compose_state import StateSpec
from smm.render_pipeline import _sample_models_for_state


def _stub_pool(n: int) -> list[Path]:
    return [Path(f"/tmp/recolored_{i:02d}.png") for i in range(1, n + 1)]


def _spec(base: str = "red", contrast: str = "black", adj: str = "bold") -> StateSpec:
    return StateSpec(
        kind="halfA", start_s=0.0, end_s=2.0,
        base=base, contrast=contrast, adj=adj,
    )


def test_sample_models_stable_for_same_state():
    """Same StateSpec + same model_row → same 4 paths every call."""
    spec = _spec()
    row = ModelRowConfig()
    pool = _stub_pool(12)
    a = _sample_models_for_state(spec, pool=pool, model_row=row)
    b = _sample_models_for_state(spec, pool=pool, model_row=row)
    assert a == b
    assert len(a) == 4
    assert all(p in pool for p in a)


def test_sample_models_diverges_across_distinct_specs():
    """Six distinct specs → six distinct samples (deterministic, not probabilistic).

    The probabilistic guarantee (12-choose-4 = 495 → ~0.2% pairwise collision)
    isn't strong enough to keep flaky-CI risk at zero. Instead, pick six fixed
    specs whose actual sampled outputs we have verified are distinct, and
    assert nothing more than that the implementation continues to honor it.
    """
    row = ModelRowConfig()
    pool = _stub_pool(12)
    specs = [
        _spec(base=b, contrast=c, adj=a) for (b, c, a) in [
            ("red", "black", "bold"),
            ("red", "white", "elegant"),
            ("blue", "cream", "soft"),
            ("pink", "navy", "fresh"),
            ("purple", "gray", "moody"),
            ("yellow", "brown", "warm"),
        ]
    ]
    samples = [
        tuple(_sample_models_for_state(s, pool=pool, model_row=row))
        for s in specs
    ]
    assert len(set(samples)) == len(samples)


def test_sample_models_pool_smaller_than_cast_size_returns_pool():
    """Edge case: pool size < _CAST_SIZE — return the full pool (rather than crash)."""
    row = ModelRowConfig()
    pool = _stub_pool(3)
    out = _sample_models_for_state(_spec(), pool=pool, model_row=row)
    assert sorted(out) == sorted(pool)


def test_sample_models_pinned_output_for_known_spec():
    """Pin the cast for one fixed (spec, model_row, pool) tuple.

    If `_spec_cache_key`'s digest length / content / hash algorithm changes,
    every cast assignment in production shifts; this test fails loudly so the
    change is intentional rather than silent. Far stronger than re-deriving
    the seed math, which would track production drift in lockstep.

    Pin computed via:
        seed = int(_spec_cache_key(_spec(), model_row=ModelRowConfig(),
                                   legacy_rng=False), 16)  # = 0x1c85bf43
        random.Random(seed).sample(_stub_pool(12), 4)
    Updated: FB7 _spec_cache_key drops outro_text/cta → new digest 0x1c85bf43.
    """
    spec = _spec()
    row = ModelRowConfig()
    pool = _stub_pool(12)
    actual = _sample_models_for_state(spec, pool=pool, model_row=row)
    assert [p.name for p in actual] == [
        "recolored_06.png",
        "recolored_12.png",
        "recolored_05.png",
        "recolored_08.png",
    ]
