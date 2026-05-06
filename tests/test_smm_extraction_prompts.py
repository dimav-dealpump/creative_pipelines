"""Unit tests for prompt formatting (no LLM)."""
from __future__ import annotations

from pathlib import Path

from smm.heygen.srt import parse_srt
from smm.pantone import load_palette

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm"


def test_build_system_prompt_includes_all_palette_colors():
    from smm.extraction.prompts import build_system_prompt
    palette = load_palette()
    prompt = build_system_prompt(palette)
    for color in palette:
        assert color in prompt, f"system prompt missing palette color {color!r}"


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


def test_system_prompt_lists_new_palette_colors():
    """FB1: build_system_prompt must inject every palette key into the
    canonical color list — including the demo-run vocabulary."""
    from smm.extraction.prompts import build_system_prompt
    from smm.pantone import load_palette
    sp = build_system_prompt(load_palette())
    for name in ("caramel", "olive", "mustard", "blush", "terracotta"):
        assert f"- {name}" in sp, f"system prompt missing color: {name}"
