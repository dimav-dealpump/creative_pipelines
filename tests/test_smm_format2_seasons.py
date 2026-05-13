"""seasons.json + smm.format2.seasons loader contract.

The JSON file is the source of truth for the four season prompts; bumping
its `version` field invalidates the portrait recolor cache.
"""
import json
import pytest

from smm.format2.seasons import (
    SEASON_ORDER,
    Season,
    SeasonsConfigError,
    get_seasons,
    load_seasons,
    prompt_version,
)
from smm.paths import SEASON_PROMPTS_PATH


def test_season_order_is_summer_spring_autumn_winter():
    """Order matches the template script: 'Here's what X looks like as a summer.
    Here's spring, here's autumn, and here's winter.'"""
    assert SEASON_ORDER == ("summer", "spring", "autumn", "winter")


def test_seasons_json_loads_from_canonical_path():
    version, seasons = load_seasons()
    assert isinstance(version, int)
    assert version >= 1
    assert set(seasons.keys()) == set(SEASON_ORDER)


def test_each_season_has_a_label_and_a_nonempty_prompt():
    _, seasons = load_seasons()
    for name in SEASON_ORDER:
        s = seasons[name]
        assert isinstance(s, Season)
        assert s.name == name
        assert isinstance(s.label, str) and s.label
        assert isinstance(s.prompt, str) and len(s.prompt) > 20  # prompts are sentences


def test_prompt_version_returns_an_int():
    v = prompt_version()
    assert isinstance(v, int) and v >= 1


def test_get_seasons_is_memoized(monkeypatch):
    """Second call must not hit disk a second time."""
    first = get_seasons()
    # Sabotage the loader; if get_seasons re-loads, this would raise.
    monkeypatch.setattr(
        "smm.format2.seasons.load_seasons",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not be called")),
    )
    second = get_seasons()
    assert second is first


def test_load_seasons_rejects_wrong_order(tmp_path):
    bad = tmp_path / "seasons.json"
    bad.write_text(json.dumps({
        "version": 1,
        "order": ["winter", "summer", "spring", "autumn"],
        "seasons": {k: {"label": k, "prompt": "x" * 40} for k in SEASON_ORDER},
    }), encoding="utf-8")
    with pytest.raises(SeasonsConfigError, match="order"):
        load_seasons(bad)


def test_load_seasons_rejects_missing_season(tmp_path):
    bad = tmp_path / "seasons.json"
    bad.write_text(json.dumps({
        "version": 1,
        "order": list(SEASON_ORDER),
        "seasons": {k: {"label": k, "prompt": "x" * 40} for k in SEASON_ORDER if k != "winter"},
    }), encoding="utf-8")
    with pytest.raises(SeasonsConfigError, match="winter"):
        load_seasons(bad)


def test_load_seasons_rejects_malformed_json(tmp_path):
    bad = tmp_path / "seasons.json"
    bad.write_text("not json at all", encoding="utf-8")
    with pytest.raises(SeasonsConfigError):
        load_seasons(bad)
