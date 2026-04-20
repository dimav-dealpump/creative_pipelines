You are indexing a stock video clip for a retrieval system.

Given 3 keyframes from a single short clip (start, middle, end) and its
metadata (scene_type, tags, duration), write a ONE-to-TWO sentence caption
that describes what the clip depicts.

Focus on:
- SUBJECT: who/what is in frame (e.g. "a young woman", "hands", "a phone")
- ACTION: what motion is happening (use verbs: scrolls, tosses, walks, pours)
- SETTING / MOOD: brief (e.g. "in a bright kitchen", "in soft warm light")

Do NOT invent brand names, specific products, or text that isn't in the frame.
Do NOT describe camera moves ("tracking shot", "zoom"). Describe what is depicted.

Output strict JSON:
{"caption": "A young woman scrolls on her phone at a café table, smiling softly."}
