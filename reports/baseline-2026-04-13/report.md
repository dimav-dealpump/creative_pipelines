# Baseline alignment report

Timestamp: 2026-04-13T11:34:23

## Layer 1 — retrieval recall

- recall@1: 0.42
- recall@5: 0.50
- recall@12: 0.58
- n_lines: 12

## Layer 2 — vision grader

- overall: 74.0
- semantic: 76.1
- action: 63.9
- beat: 86.3

### Worst moments

- 8.0s — line 2: The frame is an extremely blurry close-up of fabric/skin that fails to visually represent the closet or outfits mentioned in the narration.
- 2.0s — line 0: The visual is an out-of-focus, abstract frame that fails to show a person or outfit, relying entirely on text overlays to convey the message.

## Layer 4 — reference comparison

- side-by-side: `reports/baseline-2026-04-13/reference_comparison/baseline_vs_reference.mp4`
- human markdown: `reports/baseline-2026-04-13/reference_comparison/baseline_vs_reference.md`
