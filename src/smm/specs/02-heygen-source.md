# Sub-spec 02 — HeyGen speaker source

**Status:** implemented 2026-05-04 — see `src/smm/heygen/client.py`. Tests at `tests/test_smm_heygen_*.py`. Sidecar-SRT field name (`subtitle_url`) verified against the live API on 2026-05-04 (memory `project_heygen_v3_srt_sidecar_verified.md`).

**Parent:** `00-architecture.md`
**Module:** `src/smm/heygen/`
**Replaces:** manual upload of `assets/full_sample.mp4` + matching SRT.

## Goal

Render the speaker MP4 and its SRT sidecar from a script + avatar/voice config. Output is consumed by the silence-trim → matter → compositor chain.

## Public API

```python
# src/smm/heygen/client.py

def render(
    script: str,
    avatar_id: str,
    voice_id: str,
    out_dir: Path,
    *,
    aspect_ratio: str = "9:16",
    resolution: str = "1080p",
    speed: float = 1.0,
) -> HeygenArtifacts:
    """Render a HeyGen avatar speaking the script.

    Writes <out_dir>/source.mp4 and <out_dir>/source.srt.

    speed: speech-rate multiplier (FB2, 2026-05-06). Injected into the v3
    create-payload as a top-level `speed` field only when != 1.0. HeyGen
    honors this on TTS-driven avatars; avatar_iv engines (pre-recorded
    playback) ignore it. Use TrimConfig.audio_speedup as the deterministic
    fallback for avatar_iv.

    Raises:
        HeygenAPIError: 4xx, or 5xx after retries.
        HeygenPollingTimeoutError: render did not complete within POLL_TIMEOUT_S.
        HeygenRenderFailedError: status=failed or completed-without-urls.
        HeygenDownloadError: video/srt download failed after one retry.
        HeygenError: ffprobe / API-key / unexpected payload (base; catch this for any of the above).
    """

@dataclass
class HeygenArtifacts:
    video_path: Path
    srt_path: Path
    duration_s: float
```

## API call shape

`POST /v3/videos`:
```json
{
  "type": "avatar",
  "avatar_id": "<look_id>",
  "voice_id": "<voice_id>",
  "script": "<full color-combos VO>",
  "output_format": "mp4",
  "resolution": "1080p",
  "aspect_ratio": "9:16",
  "caption": { "file_format": "srt" }
}
```

`GET /v3/videos/{video_id}` polled every 5s up to 5 min; expects `video_url` AND `subtitle_url`.

## Polling + download

- Initial state typically `processing`. Poll until `completed` or `failed`.
- On `failed`: raise `HeygenRenderError` with the API's error message.
- On `completed`: download both URLs to `out_dir/source.mp4` and `out_dir/source.srt`.
- Probe duration with `ffprobe` and return as part of the artifacts.

## Open questions

1. **Avatar selection.** Sophie / Lara / one of the Jen variants — user picks per project. Config-only decision; default avatar lives in `src/smm/heygen/defaults.py` (initially unset; first reel sets it) and can be overridden per call.
2. **Transparent-WebM path.** Roadmap notes this needs an `avatar_4`-engine retrain (see project memory `project_heygen_transparent_avatar.md`). When that lands, this module gains an `output_format: "webm_transparent"` branch and downstream RVM matting becomes optional. **Not in v1 scope.**

## Resolved questions

- **SRT sidecar availability** — VERIFIED 2026-05-04 via `scripts/probe_heygen_srt.py`. Posting `caption.file_format: "srt"` returns the sidecar URL under field `subtitle_url` (not `caption_url`). Existing parser at `src/smm/heygen/srt.py` consumes the format unchanged. ASR fallback is no longer needed for v1; reserved as a v2 contingency only if production reveals reliability issues.

## Tests

```
tests/test_heygen.py
  - test_render_happy_path                      # mocked httpx → expected artifacts
  - test_render_polling_timeout_raises
  - test_render_failed_status_raises
  - test_render_missing_subtitle_url_raises_or_fallback
  - test_render_writes_source_mp4_and_srt
```

Real-API test (`RUN_EXTERNAL=1`):
```
tests/integration/test_heygen_real.py
  - test_render_short_script                    # ~5s VO; verify mp4 + srt land
```

## Failure surface

| Failure | Behavior |
|---|---|
| API 4xx (bad avatar_id, malformed script) | Raise `HeygenAPIError` immediately with status + body |
| API 5xx | Three retries with backoff; then raise `HeygenAPIError` |
| Polling exceeds 5 min | Raise `HeygenPollingTimeoutError` (don't infinite-loop) |
| `subtitle_url` missing | Raise `HeygenRenderFailedError`. ASR fallback deferred to v2. |
| Download interrupted | Retry once; then raise `HeygenDownloadError` |

Run directory survives — partial downloads can be inspected and re-attempted manually.
