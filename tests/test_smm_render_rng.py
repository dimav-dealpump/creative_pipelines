import os
import random
import sys
from pathlib import Path

import pytest

from smm.cli_render import _stable_seed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(PROJECT_ROOT / "src")


class _Spec:
    """Minimal stand-in for a state spec (only base/contrast/adj needed)."""
    def __init__(self, base: str, contrast: str, adj: str) -> None:
        self.base = base
        self.contrast = contrast
        self.adj = adj


def test_stable_seed_is_deterministic_across_processes():
    """Hash must NOT depend on PYTHONHASHSEED randomization."""
    import subprocess
    code = (
        "import sys; sys.path.insert(0, 'src')\n"
        "from smm.cli_render import _stable_seed\n"
        "class S: pass\n"
        "spec = S(); spec.base='red'; spec.contrast='black'; spec.adj='bold'\n"
        "print(_stable_seed(spec, 10))\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": "random", "PYTHONPATH": SRC_PATH}
    result1 = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True,
        cwd=str(PROJECT_ROOT),
    )
    result2 = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True,
        cwd=str(PROJECT_ROOT),
    )
    assert result1.returncode == 0, f"subprocess failed: {result1.stderr}"
    assert result2.returncode == 0, f"subprocess failed: {result2.stderr}"
    assert result1.stdout == result2.stdout, (
        f"_stable_seed not stable across processes: "
        f"{result1.stdout!r} vs {result2.stdout!r}"
    )


def test_stable_seed_changes_with_inputs():
    """Different (base, contrast, adj) or n_cutouts → different seed."""
    s1 = _stable_seed(_Spec("red", "black", "bold"), 10)
    s2 = _stable_seed(_Spec("red", "white", "bold"), 10)
    s3 = _stable_seed(_Spec("red", "black", "bold"), 11)
    assert s1 != s2, "same seed for different contrast"
    assert s1 != s3, "same seed for different n_cutouts"
    assert s2 != s3, "same seed for different contrast+n_cutouts"


def test_stable_seed_returns_uint32():
    """Seed must fit in a 32-bit unsigned int."""
    seed = _stable_seed(_Spec("navy", "cream", "soft"), 6)
    assert 0 <= seed < 2**32


def test_stable_seed_no_separator_collision():
    """Field values that collide under the old ``|`` separator must NOT collide
    with the length-prefixed encoding."""
    s1 = _stable_seed(_Spec("red|black", "white", "bold"), 10)
    s2 = _stable_seed(_Spec("red", "black|white", "bold"), 10)
    assert s1 != s2, f"separator collision: {s1} == {s2}"


def test_per_state_rng_independent_of_call_order():
    """Per-state RNG must be independent — sample(N) for state X must NOT
    depend on whether other states were drawn before/after."""
    cutouts = [f"cutout_{i}.png" for i in range(20)]

    spec_a = _Spec("red", "black", "bold")
    spec_b = _Spec("pink", "white", "soft")
    spec_c = _Spec("blue", "white", "fresh")

    def draw(spec):
        seed = _stable_seed(spec, len(cutouts))
        return random.Random(seed).sample(cutouts, k=4)

    # Draw in order A, B, C
    a1, b1, c1 = draw(spec_a), draw(spec_b), draw(spec_c)
    # Draw in order C, B, A — different call order
    c2, b2, a2 = draw(spec_c), draw(spec_b), draw(spec_a)
    # Draw skipping B (e.g., partial cache invalidation)
    a3, c3 = draw(spec_a), draw(spec_c)

    assert a1 == a2 == a3, "spec_a's sample shifted with call order"
    assert b1 == b2, "spec_b's sample shifted with call order"
    assert c1 == c2 == c3, "spec_c's sample shifted with call order"


def test_per_state_rng_independent_of_neighbor_specs():
    """A state's sample must NOT depend on what OTHER states are in the brief.
    Adding/removing a different state should not shift this one's cutouts."""
    cutouts = [f"cutout_{i}.png" for i in range(20)]
    spec = _Spec("red", "black", "bold")

    sample = random.Random(_stable_seed(spec, len(cutouts))).sample(cutouts, k=4)

    # Computing for an unrelated spec must not consume any RNG state shared with `spec`
    _other = random.Random(
        _stable_seed(_Spec("blue", "white", "fresh"), len(cutouts))
    ).sample(cutouts, k=4)

    sample_again = random.Random(_stable_seed(spec, len(cutouts))).sample(cutouts, k=4)
    assert sample == sample_again
