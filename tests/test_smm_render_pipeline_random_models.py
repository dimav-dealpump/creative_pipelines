"""FB3: render_brief samples 4-of-N model paths per segment with a stable per-spec seed."""
from __future__ import annotations

import random
from pathlib import Path

from smm.brief import ModelRowConfig
from smm.overlays.compose_state import StateSpec
from smm.render_pipeline import _sample_models_for_state, _spec_cache_key


def _stub_pool(n: int) -> list[Path]:
    return [Path(f"/tmp/recolored_{i:02d}.png") for i in range(1, n + 1)]


def _spec(base: str = "red", contrast: str = "black", adj: str = "bold") -> StateSpec:
    return StateSpec(
        kind="halfA", start_s=0.0, end_s=2.0,
        base=base, contrast=contrast, adj=adj,
    )


def test_sample_models_stable_for_same_state():
    """Same StateSpec + same model_row + same legacy_rng → same 4 paths every call."""
    spec = _spec()
    row = ModelRowConfig()
    pool = _stub_pool(12)
    a = _sample_models_for_state(spec, pool=pool, model_row=row, legacy_rng=False)
    b = _sample_models_for_state(spec, pool=pool, model_row=row, legacy_rng=False)
    assert a == b
    assert len(a) == 4
    assert all(p in pool for p in a)


def test_sample_models_diverges_for_different_states():
    """Different StateSpec → different 4 paths (with overwhelming probability)."""
    row = ModelRowConfig()
    pool = _stub_pool(12)
    a = _sample_models_for_state(
        _spec(base="red", contrast="black", adj="bold"),
        pool=pool, model_row=row, legacy_rng=False,
    )
    b = _sample_models_for_state(
        _spec(base="red", contrast="white", adj="elegant"),
        pool=pool, model_row=row, legacy_rng=False,
    )
    # Could match by luck, but with 12-choose-4 = 495 there should be ≥1 difference.
    assert a != b


def test_sample_models_pool_smaller_than_4_returns_pool():
    """Edge case: pool size < 4 — return the full pool (rather than crash)."""
    row = ModelRowConfig()
    pool = _stub_pool(3)
    out = _sample_models_for_state(
        _spec(), pool=pool, model_row=row, legacy_rng=False,
    )
    assert sorted(out) == sorted(pool)


def test_sample_models_seed_derived_from_spec_cache_key():
    """The sample is deterministic from _spec_cache_key — re-derive in test to lock the contract."""
    spec = _spec()
    row = ModelRowConfig()
    pool = _stub_pool(12)
    seed = int(_spec_cache_key(spec, model_row=row, legacy_rng=False), 16)
    expected = random.Random(seed).sample(pool, 4)
    actual = _sample_models_for_state(spec, pool=pool, model_row=row, legacy_rng=False)
    assert actual == expected
