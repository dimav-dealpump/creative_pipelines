"""Prompt-formatting helpers for the SMM extractor. No LLM dependency."""
from __future__ import annotations

from smm.extraction.palette_synonyms import format_synonyms_section
from smm.heygen.srt import SrtCue
from smm.pantone import Palette


# Cross-module canonical defaults — imported by extractor for fallback injection,
# embedded by build_system_prompt() into the LLM contract. No leading underscore
# because this is a deliberate cross-module API surface within the extraction
# package (still package-private; not re-exported via __init__.py).
DEFAULT_OUTRO_TEXT = "FIND YOUR STYLE"
DEFAULT_OUTRO_SUBTITLE = 'COMMENT "QUIZ" TO BIO'


_SYSTEM_PROMPT_TEMPLATE = """\
You convert a short voiceover script into a structured "color combo" segment list \
for a social-media reel.

# Pipeline context
A reel narrator describes color combinations (e.g. "Red with black feels bold, \
but with cream, it feels elegant"). Each SRT cue (a chunk of subtitle text \
roughly 2-5 seconds long) corresponds to one color segment. A segment names a \
"base" color and 1 or 2 "halves" — each half pairs the base with a "contrast" \
color and gives an adjective (e.g. "bold"). Use 2 halves when the cue \
mentions two distinct contrasts ("base + contrastA feels X, but with \
contrastB it feels Y"); use 1 half for a single-contrast phrase ("base + \
contrast looks adj").

# Canonical color list (the ONLY valid color names)
{color_list}

Any color you emit (in `base` or `contrast`) MUST be drawn from this list \
exactly. Do not paraphrase, lowercase variants only, no near-matches.

{synonyms_section}

# Output JSON shape (emit ONLY this JSON, no prose)
{{
  "segments": [
    {{
      "cue_range": [<int>, <int>],
      "base": "<color from list>",
      "halves": [
        {{"contrast": "<color from list>", "adj": "<short adjective>"}}
      ]
    }}
  ],
  "outro": {{
    "cue_range": [<int>, <int>],
    "text": "<≤40-char CTA title>",
    "cta_subtitle": "<≤60-char pill subtitle>"
  }}
}}

# Hard rules
- One segment = one logical "color combo" statement. If a single statement \
("base + contrastA feels X, but with contrastB it feels Y") spans MULTIPLE \
SRT cues, emit ONE segment with cue_range=[first_cue, last_cue] and TWO \
halves — do NOT fragment the statement into multiple single-cue segments. \
The compositor will render one image set covering the full cue range.
- For a simple single-contrast statement ("base + contrast looks adj") that \
fits in one cue, emit cue_range=[N, N] with one half.
- Segments MUST be contiguous and non-overlapping. The first segment starts at cue 1. \
Each subsequent segment's cue_range[start] = previous segment's cue_range[end] + 1.
- `halves` MUST contain 1 or 2 entries (see Pipeline context above).
- `adj` is a short evocative word from the script ("bold", "elegant", "soft"). \
Free-form — not validated against any list.
- If the script ends with a CTA / call-to-action that mentions no color (e.g. \
"comment 'quiz' for a guide"), emit it as `outro` covering those trailing cues. \
Otherwise omit the `outro` key entirely.
- If the outro text is not specified by the script, default to:
  text: "{default_outro_text}"
  cta_subtitle: '{default_outro_subtitle}'
- The union of segment cue_ranges and outro cue_range MUST cover ALL SRT cues \
[1..N]. No gaps, no overlap.

Output MUST be a single valid JSON object. Do not include any prose, code \
fences, or commentary.
"""


def build_system_prompt(palette: Palette) -> str:
    """Build the system prompt with the canonical color list embedded.

    The result is constant per palette. GeminiClient does not require explicit
    caching at current call volume; this stability matters mainly for test
    snapshots and any future provider that does support prompt caching.
    """
    color_list = "\n".join(f"- {name}" for name in sorted(palette))
    return _SYSTEM_PROMPT_TEMPLATE.format(
        color_list=color_list,
        synonyms_section=format_synonyms_section(palette),
        default_outro_text=DEFAULT_OUTRO_TEXT,
        default_outro_subtitle=DEFAULT_OUTRO_SUBTITLE,
    )


def _format_timestamp(seconds: float) -> str:
    """Float seconds → 'HH:MM:SS,mmm' (SRT style)."""
    ms_total = int(round(seconds * 1000))
    hh, rem = divmod(ms_total, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def format_user_prompt(script: str, srt_cues: list[SrtCue]) -> str:
    """Format the user message: '{script}\\n\\n---\\n\\n{numbered_cues}'.

    Each cue is collapsed to a single line:
        [1] 00:00:00,000 → 00:00:04,356 — Red with black feels bold, but with cream, it feels elegant.
    """
    lines = []
    for c in srt_cues:
        single_line_text = " ".join(c.text.split())  # collapse whitespace + newlines
        ts0 = _format_timestamp(c.start_s)
        ts1 = _format_timestamp(c.end_s)
        lines.append(f"[{c.index}] {ts0} → {ts1} — {single_line_text}")
    cues_block = "\n".join(lines)
    return f"{script}\n\n---\n\n{cues_block}"
