# Script-aware coverage judge

You are deciding whether the asset library has a clip that genuinely matches
one script segment, or whether the segment needs to be rewritten.

## Inputs

- **Segment narration:** {segment_text}
- **Top 5 candidate clip captions (what retrieval thinks is closest):**
{captions}

## Decision

Decide if at least one caption describes a clip that a viewer would
plausibly see while hearing this narration.

- `strong` — at least one caption genuinely matches.
- `weak` — no caption fits; narration should be rewritten.

## Output format (JSON only, no commentary)

```json
{{"verdict": "strong"}}
```

or

```json
{{"verdict": "weak"}}
```

Output ONLY the JSON. No prose, no code fences in the actual response.
