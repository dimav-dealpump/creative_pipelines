"""Off-palette → canonical color synonyms for the SMM extractor prompt.

The canonical palette (`assets/smm/palette.json`) has 29 names; real scripts use
many semantic cousins of those names (cobalt, emerald, lilac, silver, …). The
extractor's validator rejects anything not in the canonical list verbatim, so
when Gemini emits the off-palette word the run fails. This module curates a
mapping from common off-palette words to their closest canonical member and
exposes a formatter that injects the mapping into the extractor system prompt.

Determinism: hand-curated, not LLM-resolved — same script always produces the
same canonical color choice.

Pairs with the Layer 1 validation-retry loop in `extractor.py`: synonyms
eliminate most retries, retries catch the long tail.
"""
from __future__ import annotations

from smm.pantone import Palette


# Curated 2026-05-12 from the TODO-smm-palette-coverage analysis. Order is
# preserved in rendered output for readability.
SYNONYMS: dict[str, str] = {
    "cobalt": "blue",
    "silver": "gray",
    "butter yellow": "yellow",
    "cherry red": "red",
    "icy blue": "teal",
    "emerald": "sage",
    "lilac": "lavender",
    "chocolate brown": "chocolate",
    "jade": "sage",
    "champagne": "cream",
    "fuchsia": "pink",
    "crimson": "burgundy",
    "sky blue": "blue",
    "forest green": "olive",
    "rose gold": "blush",
}


def format_synonyms_section(palette: Palette) -> str:
    """Render the synonym list as a Markdown-style section for the system prompt.

    Raises ValueError if any synonym target is missing from the supplied palette
    — keeps the registry honest as the canonical palette evolves.
    """
    missing = [dst for dst in SYNONYMS.values() if dst not in palette]
    if missing:
        raise ValueError(
            f"palette_synonyms targets not in palette: {sorted(set(missing))}"
        )
    lines = [
        "# Palette synonyms (when the script uses a non-canonical word, "
        "emit the canonical name from the right column)",
    ]
    lines.extend(f"- {src} → {dst}" for src, dst in SYNONYMS.items())
    return "\n".join(lines)
