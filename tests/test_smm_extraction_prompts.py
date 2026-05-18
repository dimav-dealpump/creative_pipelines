"""Unit tests for prompt formatting (no LLM)."""
from __future__ import annotations

from pathlib import Path

from smm.heygen.srt import parse_srt
from smm.pantone import load_palette

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm"


def test_build_system_prompt_includes_all_palette_colors():
    """Every palette color appears as a `- name` bullet in the canonical list.

    The bullet form (vs. raw substring) prevents a false pass when a color
    appears elsewhere as part of a longer word (e.g. 'caramelize').
    """
    from smm.extraction.prompts import build_system_prompt
    palette = load_palette()
    prompt = build_system_prompt(palette)
    for color in palette:
        assert f"- {color}" in prompt, f"system prompt missing palette color {color!r}"


def test_build_system_prompt_describes_output_schema():
    from smm.extraction.prompts import build_system_prompt
    palette = load_palette()
    prompt = build_system_prompt(palette)
    # Must describe expected JSON keys so the LLM emits the right shape
    for key in ("segments", "cue_range", "base", "halves", "contrast", "adj"):
        assert key in prompt, f"system prompt missing schema key {key!r}"


def test_build_system_prompt_documents_default_outro():
    """LLM must know to use FIND YOUR STYLE / COMMENT 'QUIZ' → BIO when script
    doesn't specify a CTA. Defaults are also enforced extractor-side, but the
    prompt should ask for them explicitly to keep behavior predictable."""
    from smm.extraction.prompts import build_system_prompt
    palette = load_palette()
    prompt = build_system_prompt(palette)
    assert "FIND YOUR STYLE" in prompt
    assert "QUIZ" in prompt


def test_build_system_prompt_states_single_cue_v1_rule():
    """LLM must split source text such that each segment maps to a single SRT cue."""
    from smm.extraction.prompts import build_system_prompt
    palette = load_palette()
    prompt = build_system_prompt(palette)
    # Either phrasing is acceptable; the rule must be stated
    assert ("single" in prompt.lower() and "cue" in prompt.lower()) \
        or "cue_range[start] == cue_range[end]" in prompt


def test_format_user_prompt_numbers_cues_with_text():
    from smm.extraction.prompts import format_user_prompt
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    out = format_user_prompt("My script", cues)
    # Format: [1] 00:00:00,000 → 00:00:04,356 — Red with black ...
    assert "[1]" in out
    assert "[2]" in out
    assert "00:00:00,000" in out
    assert "00:00:04,356" in out
    # Segment text must appear (single-line collapsed)
    assert "Red with black" in out


def test_format_user_prompt_separates_script_from_cues():
    """Spec: '{script}\\n\\n---\\n\\n{numbered_srt_cues}'."""
    from smm.extraction.prompts import format_user_prompt
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    out = format_user_prompt("My script", cues)
    assert "My script" in out
    assert "---" in out
    # Script comes before the separator, cues after
    sep_idx = out.index("---")
    assert out[:sep_idx].strip().endswith("My script")
    assert "[1]" in out[sep_idx:]


def test_format_user_prompt_collapses_multiline_cue_text():
    """SRT cue text may be multi-line ('Red with black feels bold, but\\nwith cream...').
    The user prompt must collapse to a single line so '[1] ts → ts — text' stays parseable."""
    from smm.extraction.prompts import format_user_prompt
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    out = format_user_prompt("scr", cues)
    for line in out.splitlines():
        if line.startswith("[1]"):
            assert "\n" not in line
            assert "feels bold" in line
            break
    else:
        raise AssertionError("no [1] line found in user prompt")


# ---- Palette synonyms (TODO-smm-palette-coverage Option A) ----


def test_palette_synonyms_module_exports_dict():
    from smm.extraction.palette_synonyms import SYNONYMS
    assert isinstance(SYNONYMS, dict)
    # Largely retired 2026-05-18 after the palette expansion — no minimum-size
    # contract any more (may shrink to the residual off-palette long tail).
    for k, v in SYNONYMS.items():
        assert isinstance(k, str) and k == k.lower()
        assert isinstance(v, str) and v == v.lower()


def test_palette_synonyms_targets_are_canonical():
    """Every synonym must map to an entry actually present in the palette."""
    from smm.extraction.palette_synonyms import SYNONYMS
    palette = load_palette()
    for src, dst in SYNONYMS.items():
        assert dst in palette, f"synonym {src!r} → {dst!r}: target not in palette"


def test_palette_synonyms_sources_are_off_palette():
    """Synonym sources must NOT be canonical names (those don't need a mapping)."""
    from smm.extraction.palette_synonyms import SYNONYMS
    palette = load_palette()
    for src in SYNONYMS:
        assert src not in palette, (
            f"synonym source {src!r} is already canonical — drop the mapping"
        )


def test_former_offenders_are_now_canonical_not_synonyms():
    """Post-expansion invariant: the 2026-05-12 offenders became real canonical
    colors and were removed from the registry (mapping them now would tell
    Gemini to collapse an independently-selectable color)."""
    from smm.extraction.palette_synonyms import SYNONYMS
    palette = load_palette()
    for former in ("cobalt", "emerald", "lilac", "silver", "fuchsia", "crimson"):
        assert former in palette, f"{former!r} should be canonical post-expansion"
        assert former not in SYNONYMS, f"{former!r} is canonical — must not be a synonym"


def test_format_synonyms_section_renders_pairs():
    """format_synonyms_section emits a labeled block with arrow-formatted pairs."""
    from smm.extraction.palette_synonyms import format_synonyms_section
    palette = load_palette()
    section = format_synonyms_section(palette)
    # Heading present
    assert "synonym" in section.lower()
    # Surviving multi-word residual pair renders as "src → dst"
    assert "champagne → cream" in section


def test_format_synonyms_section_skips_or_raises_on_invalid_palette():
    """If a synonym target isn't in the supplied palette, format_synonyms_section
    must raise — silently dropping pairs would hide registry typos."""
    import pytest
    from smm.extraction.palette_synonyms import format_synonyms_section
    from smm.pantone import Palette
    # Palette missing the canonical 'cream' (target of the surviving
    # 'champagne' synonym) — the guard must still fire.
    minimal = Palette({"red": "#ff0000", "blue": "#0000ff", "gray": "#808080"})
    with pytest.raises(ValueError, match="cream"):
        format_synonyms_section(minimal)


def test_build_system_prompt_includes_synonyms_section():
    """The system prompt must teach Gemini the off-palette → canonical mapping."""
    from smm.extraction.prompts import build_system_prompt
    palette = load_palette()
    prompt = build_system_prompt(palette)
    assert "synonym" in prompt.lower()
    # Canonical color list still present (regression on the existing test surface)
    for color in palette:
        assert f"- {color}" in prompt
    # A surviving residual pair lands in the prompt body
    assert "champagne → cream" in prompt


def test_build_system_prompt_synonyms_section_after_canonical_list():
    """Pedagogical ordering: canonical colors first, then synonym shortcuts."""
    from smm.extraction.prompts import build_system_prompt
    palette = load_palette()
    prompt = build_system_prompt(palette)
    canonical_idx = prompt.index("Canonical color list")
    synonym_idx = prompt.lower().index("synonym")
    assert canonical_idx < synonym_idx, (
        "synonyms section must follow the canonical color list"
    )


