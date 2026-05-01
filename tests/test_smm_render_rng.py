import os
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
