import json
import re

import pytest
from smm.paths import PALETTE_JSON
from smm.pantone import Palette, UnknownColorError, load_palette

# Sentinel guaranteed absent from the expanded (~1037-name) palette. "chartreuse"
# is no longer usable for this — it is a valid CSS color since the 2026-05-18
# expansion (curated 29 + CSS + XKCD).
ABSENT = "zzz_definitely_not_a_real_color_name"

# The 29 curated colors must survive the expansion with byte-exact hex — these
# values are tuned for fabric-realistic Gemini recolor; CSS/XKCD never overrides
# them on a name collision.
CURATED = {
    "red", "pink", "blue", "yellow", "gray", "purple", "black", "white",
    "cream", "navy", "brown", "burgundy", "caramel", "beige", "olive",
    "mustard", "chocolate", "blush", "tan", "sage", "coral", "teal", "mint",
    "charcoal", "peach", "lavender", "mauve", "rust", "terracotta",
}


def test_load_palette_from_disk():
    p = load_palette()
    assert "red" in p
    assert "burgundy" in p
    # Expanded palette: curated 29 + CSS + XKCD. Lower-bound rather than a magic
    # exact count so adding/removing a stray name does not break the suite.
    assert len(p) > 900


def test_curated_colors_preserved_byte_exact():
    """Regression guard: the 29 curated names keep their exact original hex."""
    on_disk = json.loads(PALETTE_JSON.read_text())
    expected = {
        "red": "#d01c1f", "pink": "#f5b0bd", "blue": "#00539c",
        "yellow": "#f6d155", "gray": "#848283", "purple": "#5f4b8b",
        "black": "#2d2c2f", "white": "#f4f5f0", "cream": "#f4d8c6",
        "navy": "#223a5e", "brown": "#4e403b", "burgundy": "#582b36",
        "caramel": "#c68e4e", "beige": "#e8d4b8", "olive": "#6b7245",
        "mustard": "#d8a814", "chocolate": "#4b2c20", "blush": "#e6b3a8",
        "tan": "#d2b48c", "sage": "#9caf88", "coral": "#ff7f50",
        "teal": "#008080", "mint": "#b8e6c1", "charcoal": "#36454f",
        "peach": "#ffcba4", "lavender": "#c8a2c8", "mauve": "#b784a7",
        "rust": "#b7410e", "terracotta": "#cc6f4f",
    }
    for name, hexv in expected.items():
        assert on_disk[name] == hexv, f"curated {name!r} drifted: {on_disk[name]!r}"


def test_all_values_are_valid_hex_and_names_unique():
    raw = json.loads(PALETTE_JSON.read_text())
    hexre = re.compile(r"^#[0-9a-fA-F]{6}$")
    for name, hexv in raw.items():
        assert hexre.match(hexv), f"{name!r} has invalid hex {hexv!r}"
        # Names must be filesystem-safe — they become card_{name}.png.
        assert "/" not in name and "\\" not in name, f"unsafe name {name!r}"


def test_palette_get_returns_hex():
    p = load_palette()
    assert p["red"] == "#d01c1f"
    assert p["black"] == "#2d2c2f"


def test_palette_get_unknown_raises():
    p = load_palette()
    assert ABSENT not in p
    with pytest.raises(UnknownColorError) as exc:
        p[ABSENT]
    assert ABSENT in str(exc.value)
    assert "red" in str(exc.value)  # error lists known colors


def test_palette_contains():
    p = load_palette()
    assert "red" in p
    assert "lime" in p          # now canonical post-expansion (CSS #00ff00)
    assert ABSENT not in p


def test_palette_iter_superset_of_curated():
    p = load_palette()
    # Curated colors are a subset of the expanded palette (no longer the whole).
    assert CURATED <= set(p)


def test_palette_explicit_path(tmp_path):
    f = tmp_path / "custom.json"
    f.write_text('{"foo": "#ff0000", "bar": "#00ff00"}')
    p = load_palette(f)
    assert p["foo"] == "#ff0000"
    assert "bar" in p
