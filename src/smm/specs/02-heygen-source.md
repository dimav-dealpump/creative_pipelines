# Sub-spec 02 — HeyGen speaker source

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
    aspect_ratio: str = "9:16",
    resolution: str = "1080p",
) -> HeygenArtifacts:
    """Render a HeyGen avatar speaking the script.

    Writes <out_dir>/source.mp4 and <out_dir>/source.srt.

    Raises:
        HeygenRenderError: API rejection, polling timeout, download failure.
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

`GET /v3/videos/{video_id}` polled every 5s up to 5 min; expects `video_url` AND `caption_url`.

## Polling + download

- Initial state typically `processing`. Poll until `completed` or `failed`.
- On `failed`: raise `HeygenRenderError` with the API's error message.
- On `completed`: download both URLs to `out_dir/source.mp4` and `out_dir/source.srt`.
- Probe duration with `ffprobe` and return as part of the artifacts.

## Open questions

1. **SRT sidecar availability.** The doc roadmap notes the v3 API is documented for `caption.style: "default"` (burned-in) but sidecar SRT was implied not explicit. **Verification step before implementation:** make a test call with `caption.file_format: "srt"` and confirm `caption_url` is in the response. If not, fall back to running ASR on the rendered MP4 (whisper-large or similar) — adds ~30s per render.
2. **Avatar selection.** Sophie / Lara / one of the Jen variants — user picks per project. Config-only decision; default avatar lives in `src/smm/heygen/defaults.py` (initially unset; first reel sets it) and can be overridden per call.
3. **Transparent-WebM path.** Roadmap notes this needs an `avatar_4`-engine retrain (see project memory `project_heygen_transparent_avatar.md`). When that lands, this module gains an `output_format: "webm_transparent"` branch and downstream RVM matting becomes optional. **Not in v1 scope.**

## Tests

```
tests/test_heygen.py
  - test_render_happy_path                      # mocked httpx → expected artifacts
  - test_render_polling_timeout_raises
  - test_render_failed_status_raises
  - test_render_missing_caption_url_raises_or_fallback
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
| API 4xx (bad avatar_id, malformed script) | Raise immediately with status + body |
| API 5xx | Three retries with backoff; then raise |
| Polling exceeds 5 min | Raise (don't infinite-loop) |
| `caption_url` missing | Raise OR fall back to ASR (decision deferred to verification step) |
| Download interrupted | Retry once; then raise |

Run directory survives — partial downloads can be inspected and re-attempted manually.
