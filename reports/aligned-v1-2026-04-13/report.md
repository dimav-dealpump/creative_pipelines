# aligned_v1 alignment report

Timestamp: 2026-04-13T14:51:08

## Layer 1 — retrieval recall

- recall@1: 0.42
- recall@5: 0.67
- recall@12: 0.83
- n_lines: 12

## Layer 2 — vision grader

- overall: 73.5
- semantic: 73.3
- action: 70.4
- beat: 82.9

### Worst moments

- 1.6s — Poor semantic and action alignment. The narration discusses 'laziest way to look chic every day' suggesting ease and style, but the video shows what appears to be a person holding a glass of wine or drink, outdoors. This is not clearly related to fashion or style, and there's no action matching 'chic'.
- 9.4s — Poor semantic and action alignment. The narration 'plenty of clothes yet nothing put together' implies a frustrated feeling about having mismatched clothes. The video clip shows a woman with a colorful, eclectic outfit walking outdoors which doesn't match the narrative of having clothes that don't go together.
- 28.5s — Poor semantic alignment. The narration says 'open my outfit plan already styled' suggesting a digital interface or app showing outfit recommendations. However, the video clip shows a woman in a floral dress walking outdoors, which doesn't match an outfit plan interface.

## Layer 4 — reference comparison

- side-by-side: `reports/aligned-v1-2026-04-13/reference_comparison/side_by_side.mp4`
- human markdown: `reports/aligned-v1-2026-04-13/reference_comparison/aligned_v1_vs_reference.md`

## Runtime notes

- ShotPlanner: 10 total shots across 4 segments
- VisionJudge: majority of per-shot calls fell back to scorer top-1 (keyframe extraction produced None for most clips)
- Gemini: 1 x 503 during Layer 2 grading (retried successfully after 1s)
- Layer 1 recall numbers confirmed from runner.py log: recall@1=0.42 recall@5=0.67 recall@12=0.83
