import pytest
from smm.pantone import Palette, UnknownColorError, load_palette


def test_load_palette_from_disk():
    p = load_palette()
    # 12 colors carried over from the POC
    assert "red" in p
    assert "burgundy" in p
    assert len(p) == 12


def test_palette_get_returns_hex():
    p = load_palette()
    assert p["red"] == "#d01c1f"
    assert p["black"] == "#2d2c2f"


def test_palette_get_unknown_raises():
    p = load_palette()
    with pytest.raises(UnknownColorError) as exc:
        p["chartreuse"]
    assert "chartreuse" in str(exc.value)
    assert "red" in str(exc.value)  # error lists known colors


def test_palette_contains():
    p = load_palette()
    assert "red" in p
    assert "chartreuse" not in p


def test_palette_iter():
    p = load_palette()
    assert sorted(p) == sorted([
        "red", "pink", "blue", "yellow", "gray", "purple",
        "black", "white", "cream", "navy", "brown", "burgundy",
    ])


def test_palette_explicit_path(tmp_path):
    f = tmp_path / "custom.json"
    f.write_text('{"foo": "#ff0000", "bar": "#00ff00"}')
    p = load_palette(f)
    assert p["foo"] == "#ff0000"
    assert "bar" in p
