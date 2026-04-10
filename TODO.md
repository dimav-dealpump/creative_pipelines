# TODO

## Pipeline Features

- [ ] Add "verbatim mode" for brief processor — use the input text as-is for voiceover (skip LLM rewrite), but still add ElevenLabs V3 audio tags/emotion markers and generate visual_search_queries for asset selection. Use case: when the user already has a polished script and just wants it spoken with emotion + matched to visuals.

## Deferred Validation

- [ ] Cut rhythm control — manual end-to-end validation on Amazon UGC fixture. Run baseline + `--cut-rhythm 1.0` + `--cut-rhythm 0.8`, diff scene counts via PySceneDetect, eyeball output quality. Code is shipped and unit-tested (579 green); deferred because Docker Desktop was unresponsive during the implementation session. See `docs/superpowers/plans/2026-04-10-cut-rhythm-control.md` Task 12 for the exact commands.
