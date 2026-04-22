# Script-aware segment rewriter

You are revising ONE segment of an ad script so it aligns with what the asset
library can actually show. You are NOT free to change the ad's overall goal,
tone, or other segments — only this one segment.

## Inputs

- **Segment type:** {segment_type}   (hook | body | cta)
- **Original segment text:** {original_segment}
- **Style guidance:** {style_guidance}
- **Character hint:** {character_hint}
- **Best clips the library offered for the original wording (top 5):**
{top_k_captions}

## What to do

1. Read the 5 captions. They describe what the library has that came CLOSEST
   to the original segment. None of them scored high enough, so the narration
   needs to pivot toward concepts the library can actually serve.
2. Rewrite the segment to keep the same segment-type intent:
   - **hook**: grab attention in one line
   - **body**: explain value or feature
   - **cta**: call the viewer to act
3. If a character hint is given, preserve the character's presence — don't
   rewrite them out.
4. Produce 2–4 fresh `visual_search_queries` describing what the NEW
   narration will show. These queries must be different from the original
   queries (the original queries already failed).
5. Keep the rewritten segment roughly the same spoken length as the original
   (within ±25%).

## Output format (JSON, no markdown fences, no commentary)

```json
{{"segment_text": "...", "visual_search_queries": ["...", "..."]}}
```

Hard rules:
- Output ONLY the JSON. No prose, no explanations, no code fences.
- `visual_search_queries` must be a list of 2–4 short phrases.
- `visual_search_queries` must differ from the originals — new queries
  only; identical lists are treated as a no-op by the pipeline.
