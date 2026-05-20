"""Off-palette → canonical color synonyms for the SMM extractor prompt.

As of 2026-05-18 the canonical palette (`assets/smm/palette.json`) was expanded
to ~1037 names (curated 29 + CSS + XKCD), so most former cousins (cobalt,
emerald, lilac, silver, …) are now first-class canonical colors. The extractor's
validator still rejects anything not in the canonical list verbatim, so this
module retains a small mapping for the residual off-palette long tail (mostly
multi-word phrases the expanded list still lacks) and exposes a formatter that
injects the mapping into the extractor system prompt.

Determinism: hand-curated, not LLM-resolved — same script always produces the
same canonical color choice.

Pairs with the Layer 1 validation-retry loop in `extractor.py`: synonyms
eliminate most retries, retries catch the long tail.
"""
from __future__ import annotations

from smm.pantone import Palette


# Curated 2026-05-12; largely retired 2026-05-18 after the palette expansion.
# Former offenders (cobalt, silver, butter yellow, cherry red, emerald, lilac,
# chocolate brown, jade, fuchsia, crimson, sky blue, forest green) are now
# canonical colors and were dropped — keeping them here would tell Gemini to
# collapse a color that is independently selectable, which is contradictory.
# Only multi-word phrases still absent from the ~1037-name palette remain. The
# registry is kept (not deleted) so the prompt's mapping mechanism and its
# target-validation guard stay live for any future long tail. Order is
# preserved in rendered output for readability.
SYNONYMS: dict[str, str] = {
    "icy blue": "teal",
    "champagne": "cream",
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
