# LLM Provider Abstraction Design

## Goal

Replace the hard-coded OpenAI integration in `BriefProcessor` with a provider protocol that supports both Google Gemini and OpenAI, defaulting to Gemini (free tier: `gemini-2.5-flash`).

## Architecture

An `LLMProvider` protocol defines the contract: `call(system_prompt, user_prompt) -> (dict, float)`. Two implementations — `GeminiProvider` and `OpenAIProvider` — each encapsulate their SDK, cost calculation, and error handling. A factory function `create_llm_provider()` reads config to instantiate the right one. `BriefProcessor` accepts an optional `LLMProvider` via constructor injection; if none is provided, it creates one via the factory.

## Tech Stack

- `google-genai` SDK (v1.x) for Gemini
- Existing `openai` SDK for OpenAI
- `typing.Protocol` for the provider interface

---

## File Structure

### New Files

- **`src/pipeline/llm_provider.py`** — Protocol, two implementations, factory function

### Modified Files

- **`src/pipeline/brief_processor.py`** — Remove OpenAI imports, accept `LLMProvider`, delegate `_call_llm` to provider
- **`src/config.py`** — Add `gemini_api_key`, `llm_provider`, change `llm_model` default
- **`.env.example`** — Add `GEMINI_API_KEY`, `LLM_PROVIDER`, update `LLM_MODEL`
- **`pyproject.toml`** — Add `google-genai` dependency
- **`tests/test_brief_processor.py`** — Update mocks from OpenAI patching to mock `LLMProvider`
- **`tests/test_llm_provider.py`** — New tests for both providers and factory

---

## Detailed Design

### 1. LLMProvider Protocol (`src/pipeline/llm_provider.py`)

```python
from typing import Protocol

class LLMProvider(Protocol):
    def call(self, system_prompt: str, user_prompt: str) -> tuple[dict, float]:
        """Send system+user prompts to LLM, return parsed JSON dict and cost in USD."""
        ...
```

The interface is deliberately minimal — just what `BriefProcessor` needs. Both providers handle:
- Lazy client initialization
- JSON response parsing
- Cost calculation from token usage
- SDK error wrapping into `RuntimeError`

### 2. GeminiProvider

```python
class GeminiProvider:
    DEFAULT_MODEL = "gemini-2.5-flash"
    # Pricing per 1M tokens (under 200k context)
    INPUT_COST_PER_M = 0.30
    OUTPUT_COST_PER_M = 2.50

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or self.DEFAULT_MODEL
        self._api_key = api_key or settings.gemini_api_key
        self._client = None  # lazy init

    def _get_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def call(self, system_prompt: str, user_prompt: str) -> tuple[dict, float]:
        client = self._get_client()
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config={
                    "system_instruction": system_prompt,
                    "response_mime_type": "application/json",
                },
            )
        except Exception as e:
            raise RuntimeError(f"Gemini API error: {e}") from e

        content = response.text
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse Gemini response as JSON: {e}\nRaw: {content}")

        cost = 0.0
        if response.usage_metadata:
            cost = (
                response.usage_metadata.prompt_token_count * self.INPUT_COST_PER_M
                + response.usage_metadata.candidates_token_count * self.OUTPUT_COST_PER_M
            ) / 1_000_000
        return data, cost
```

Key details:
- Lazy import of `google.genai` inside `_get_client()` so OpenAI-only users don't need the package installed
- `system_instruction` passed via config (Gemini's way of handling system prompts)
- `response_mime_type: "application/json"` enforces JSON output
- SDK exceptions wrapped in `RuntimeError` (same pattern as OpenAI provider)

### 3. OpenAIProvider

Extracted from the current `BriefProcessor._call_llm()` and `_get_client()`:

```python
class OpenAIProvider:
    DEFAULT_MODEL = "gpt-4o-mini"
    INPUT_COST_PER_M = 0.15
    OUTPUT_COST_PER_M = 0.60

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or self.DEFAULT_MODEL
        self._api_key = api_key or settings.openai_api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def call(self, system_prompt: str, user_prompt: str) -> tuple[dict, float]:
        from openai import APIError
        try:
            response = self._get_client().chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
        except APIError as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e

        if not response.choices:
            raise ValueError("LLM returned empty choices list")

        content = response.choices[0].message.content
        data = json.loads(content)

        cost = 0.0
        if response.usage:
            cost = (
                response.usage.prompt_tokens * self.INPUT_COST_PER_M
                + response.usage.completion_tokens * self.OUTPUT_COST_PER_M
            ) / 1_000_000

        return data, cost
```

This is a direct extraction of existing code — no behavior change.

### 4. Factory Function

```python
def create_llm_provider(
    provider: str | None = None,
    model: str | None = None,
) -> LLMProvider:
    provider = provider or settings.llm_provider
    if provider == "gemini":
        return GeminiProvider(model=model or settings.llm_model or None)
    elif provider == "openai":
        return OpenAIProvider(model=model or settings.llm_model or None)
    else:
        raise ValueError(
            f"Unknown LLM provider '{provider}'. Valid: gemini, openai"
        )
```

When `settings.llm_model` is empty (the new default), each provider falls back to its own `DEFAULT_MODEL`.

### 5. BriefProcessor Changes

**Breaking change:** The constructor signature changes from `__init__(self, model: str | None = None)` to `__init__(self, provider: LLMProvider | None = None)`. The old `model` parameter is removed. Callers that passed `BriefProcessor(model="gpt-4o")` must now use `BriefProcessor(provider=OpenAIProvider(model="gpt-4o"))`. This is intentional — model selection now lives in the provider layer.

```python
# Remove: from openai import APIError, OpenAI
# Remove: from src.config import settings
# Add:
from src.pipeline.llm_provider import LLMProvider, create_llm_provider

class BriefProcessor:
    def __init__(self, provider: LLMProvider | None = None) -> None:
        self.provider = provider or create_llm_provider()

    def _call_llm(self, messages: list[dict]) -> tuple[dict, float]:
        # Extract system/user from messages list (single system + single user expected)
        system_prompt = ""
        user_prompt = ""
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            elif msg["role"] == "user":
                user_prompt = msg["content"]
        return self.provider.call(system_prompt, user_prompt)
```

The `_call_llm` method becomes a thin adapter that extracts system/user from the messages list and delegates. `_parse_response` and `process` are unchanged.

### 6. Config Changes

**`src/config.py`:**
```python
gemini_api_key: str = ""
llm_provider: str = "gemini"    # "gemini" or "openai"
llm_model: str = ""              # empty = provider default
```

**`.env.example`:**
```
GEMINI_API_KEY=your_gemini_api_key_here
LLM_PROVIDER=gemini
LLM_MODEL=
```

### 7. Dependency

**`pyproject.toml`:** Add `google-genai = "^1.0"` to `[tool.poetry.dependencies]`.

---

## Error Handling

Both providers:
- Wrap SDK-specific errors in `RuntimeError` with a descriptive message
- Wrap JSON parse failures in `ValueError` with raw content for debugging
- Return `cost = 0.0` when usage metadata is unavailable
- Validate API key is non-empty in `_get_client()` (fail fast with `ValueError`)

Provider-specific guards:
- **OpenAI:** Empty choices → `ValueError`. `None` content (refusal/filtering) → `ValueError`.
- **Gemini:** Empty candidates (content filtering) → `ValueError`. `TypeError`/`AttributeError` re-raised to avoid masking programming errors. Token count fields accessed via `getattr` with fallback for `None` values.

`BriefProcessor` doesn't change its error handling — it delegates to the provider.

---

## Testing Strategy

### `tests/test_llm_provider.py`

- **GeminiProvider**: Mock `genai.Client`, verify `generate_content` called with correct args, test JSON parsing, test cost calculation, test error wrapping
- **OpenAIProvider**: Same structure, verify `chat.completions.create` called correctly
- **Factory**: Test `"gemini"` → `GeminiProvider`, `"openai"` → `OpenAIProvider`, unknown → `ValueError`, model override, empty model → provider default

### `tests/test_brief_processor.py` updates

- Replace all `@patch("openai...")` mocks with a simple mock `LLMProvider` injected via constructor
- Simpler tests: `mock_provider.call.return_value = (data, 0.0)`
- Existing test coverage for `_parse_response` and `process` logic stays the same

---

## Migration Path

- Existing users with `OPENAI_API_KEY` set: add `LLM_PROVIDER=openai` to `.env`
- New users: set `GEMINI_API_KEY` and go (Gemini is the default)
- The `openai` package stays in `pyproject.toml` — it's still a supported provider
