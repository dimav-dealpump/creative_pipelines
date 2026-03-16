# ADR-001: Use raw subprocess over ffmpeg-python

**Status:** Accepted

**Date:** 2026-03-16

**Context:** The project depends on `ffmpeg-python` (declared in `pyproject.toml`), which provides a Pythonic builder API for constructing ffmpeg commands. However, `VideoComposer` needs precise control over ffmpeg flags -- normalization involves conditional inputs (`anullsrc`), complex filter graphs (`fps`, `scale`, `pad`), codec selection, and the concat demuxer. When something goes wrong, the fastest path to a fix is reading the exact ffmpeg command that was executed. An abstraction layer between our code and the CLI makes that harder without adding meaningful value for the straightforward commands we run.

**Decision:** Use `subprocess.run` to invoke `ffmpeg` and `ffprobe` directly in `VideoComposer`. Log the full command so that any failure can be reproduced by pasting the command into a terminal. Keep `ffmpeg-python` as a declared dependency for now in case it proves useful for simpler, future utilities.

**Consequences:**

- Full control over every ffmpeg flag and input ordering; no surprises from an abstraction layer.
- Failed commands are trivially reproducible -- the logged command is the actual command.
- We take on the responsibility of escaping paths and building argument lists correctly (mitigated by using list-form `subprocess.run`, which avoids shell injection).
- If ffmpeg's CLI interface changes, we must update our argument lists manually rather than relying on a library to adapt.
- `ffmpeg-python` remains an unused runtime dependency until it is either adopted elsewhere or removed.
