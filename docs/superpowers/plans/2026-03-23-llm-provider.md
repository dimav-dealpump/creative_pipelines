# LLM Provider Abstraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace hard-coded OpenAI in BriefProcessor with a provider protocol supporting Gemini (default) and OpenAI.

**Architecture:** `LLMProvider` protocol with `GeminiProvider` and `OpenAIProvider` implementations, a `create_llm_provider()` factory, and constructor injection into `BriefProcessor`.

**Tech Stack:** `google-genai` SDK, `openai` SDK, `typing.Protocol`

**Spec:** `docs/superpowers/specs/2026-03-23-llm-provider-abstraction-design.md`

---

### Task 1: Config Changes

**Files:**
- Modify: `src/config.py`
- Modify: `.env.example`

- [ ] **Step 1: Update `src/config.py`**

Add `gemini_api_key` and `llm_provider` fields, change `llm_model` default to empty string:

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"  # Rachel
    openai_api_key: str = ""
    gemini_api_key: str = ""
    llm_provider: str = "gemini"  # "gemini" or "openai"
    llm_model: str = ""  # empty = use provider default
    database_url: str = "postgresql://localhost:5432/creative_pipeline"
    assets_dir: str = "./assets"
```

- [ ] **Step 2: Update `.env.example`**

```
ELEVENLABS_API_KEY=your_elevenlabs_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
LLM_PROVIDER=gemini
LLM_MODEL=
DATABASE_URL=postgresql://localhost:5432/creative_pipeline
ASSETS_DIR=./assets
```

- [ ] **Step 3: Add `google-genai` dependency**

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline
poetry add google-genai
```

If poetry is not available, manually add to `pyproject.toml` under `[tool.poetry.dependencies]`:

```toml
google-genai = "^1.0"
```

- [ ] **Step 4: Commit**

```bash
git add src/config.py .env.example pyproject.toml poetry.lock
git commit -m "feat: add Gemini config fields and google-genai dependency"
```

---

### Task 2: LLM Provider Protocol and OpenAIProvider

**Files:**
- Create: `src/pipeline/llm_provider.py`
- Create: `tests/test_llm_provider.py`

- [ ] **Step 1: Write failing tests for OpenAIProvider**

Create `tests/test_llm_provider.py`:

```python
"""Tests for LLM provider abstraction."""
import json
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.llm_provider import OpenAIProvider


class TestOpenAIProvider:
    def test_default_model(self):
        provider = OpenAIProvider(api_key="test-key")
        assert provider.model == "gpt-4o-mini"

    def test_custom_model(self):
        provider = OpenAIProvider(model="gpt-4o", api_key="test-key")
        assert provider.model == "gpt-4o"

    def test_lazy_client_init(self):
        """Client is not created until first call."""
        provider = OpenAIProvider(api_key="test-key")
        assert provider._client is None

    @patch("src.pipeline.llm_provider.OpenAI")
    def test_call_returns_parsed_json_and_cost(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({"key": "value"})
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50
        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAIProvider(api_key="test-key")
        data, cost = provider.call("system prompt", "user prompt")

        assert data == {"key": "value"}
        expected_cost = (100 * 0.15 + 50 * 0.60) / 1_000_000
        assert abs(cost - expected_cost) < 1e-9

    @patch("src.pipeline.llm_provider.OpenAI")
    def test_call_passes_correct_messages(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({"ok": True})
        mock_response.usage.prompt_tokens = 0
        mock_response.usage.completion_tokens = 0
        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAIProvider(api_key="test-key")
        provider.call("Be helpful", "Hello")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["messages"] == [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Hello"},
        ]
        assert call_kwargs["response_format"] == {"type": "json_object"}

    @patch("src.pipeline.llm_provider.OpenAI")
    def test_call_empty_choices_raises(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = []
        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAIProvider(api_key="test-key")
        with pytest.raises(ValueError, match="empty choices"):
            provider.call("sys", "user")

    @patch("src.pipeline.llm_provider.OpenAI")
    def test_call_api_error_wrapped(self, mock_openai_cls):
        from openai import APIError

        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.side_effect = APIError(
            message="rate limit", request=MagicMock(), body=None,
        )

        provider = OpenAIProvider(api_key="test-key")
        with pytest.raises(RuntimeError, match="OpenAI API error"):
            provider.call("sys", "user")

    @patch("src.pipeline.llm_provider.OpenAI")
    def test_call_no_usage_returns_zero_cost(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({"ok": True})
        mock_response.usage = None
        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAIProvider(api_key="test-key")
        _, cost = provider.call("sys", "user")
        assert cost == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_llm_provider.py -v`
Expected: FAIL (module not found)

- [ ] **Step 3: Implement LLMProvider protocol and OpenAIProvider**

Create `src/pipeline/llm_provider.py`:

```python
"""LLM provider abstraction: protocol + implementations for Gemini and OpenAI."""
from __future__ import annotations

import json
import logging
from typing import Protocol

from src.config import settings

logger = logging.getLogger(__name__)


class LLMProvider(Protocol):
    """Contract for LLM providers used by BriefProcessor."""

    def call(self, system_prompt: str, user_prompt: str) -> tuple[dict, float]:
        """Send prompts to LLM, return parsed JSON dict and cost in USD."""
        ...


class OpenAIProvider:
    """OpenAI LLM provider."""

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
            raise ValueError("LLM returned empty choices list (possibly content filtered)")

        content = response.choices[0].message.content
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Failed to parse OpenAI response as JSON: {e}\nRaw: {content}"
            )

        cost = 0.0
        if response.usage is not None:
            cost = (
                response.usage.prompt_tokens * self.INPUT_COST_PER_M
                + response.usage.completion_tokens * self.OUTPUT_COST_PER_M
            ) / 1_000_000

        return data, cost
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_llm_provider.py::TestOpenAIProvider -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/llm_provider.py tests/test_llm_provider.py
git commit -m "feat: add LLMProvider protocol and OpenAIProvider"
```

---

### Task 3: GeminiProvider

**Files:**
- Modify: `src/pipeline/llm_provider.py`
- Modify: `tests/test_llm_provider.py`

- [ ] **Step 1: Write failing tests for GeminiProvider**

Add to `tests/test_llm_provider.py`:

```python
from src.pipeline.llm_provider import GeminiProvider


class TestGeminiProvider:
    def test_default_model(self):
        provider = GeminiProvider(api_key="test-key")
        assert provider.model == "gemini-2.5-flash"

    def test_custom_model(self):
        provider = GeminiProvider(model="gemini-2.5-pro", api_key="test-key")
        assert provider.model == "gemini-2.5-pro"

    def test_lazy_client_init(self):
        provider = GeminiProvider(api_key="test-key")
        assert provider._client is None

    @patch("src.pipeline.llm_provider.genai")
    def test_call_returns_parsed_json_and_cost(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = json.dumps({"key": "value"})
        mock_response.usage_metadata.prompt_token_count = 100
        mock_response.usage_metadata.candidates_token_count = 50
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="test-key")
        data, cost = provider.call("system prompt", "user prompt")

        assert data == {"key": "value"}
        expected_cost = (100 * 0.30 + 50 * 2.50) / 1_000_000
        assert abs(cost - expected_cost) < 1e-9

    @patch("src.pipeline.llm_provider.genai")
    def test_call_passes_correct_config(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = json.dumps({"ok": True})
        mock_response.usage_metadata.prompt_token_count = 0
        mock_response.usage_metadata.candidates_token_count = 0
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="test-key")
        provider.call("Be helpful", "Hello")

        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-2.5-flash"
        assert call_kwargs["contents"] == "Hello"
        assert call_kwargs["config"]["system_instruction"] == "Be helpful"
        assert call_kwargs["config"]["response_mime_type"] == "application/json"

    @patch("src.pipeline.llm_provider.genai")
    def test_call_api_error_wrapped(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.side_effect = Exception("quota exceeded")

        provider = GeminiProvider(api_key="test-key")
        with pytest.raises(RuntimeError, match="Gemini API error"):
            provider.call("sys", "user")

    @patch("src.pipeline.llm_provider.genai")
    def test_call_invalid_json_raises(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = "not json"
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="test-key")
        with pytest.raises(ValueError, match="Failed to parse Gemini response"):
            provider.call("sys", "user")

    @patch("src.pipeline.llm_provider.genai")
    def test_call_no_usage_metadata_returns_zero_cost(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = json.dumps({"ok": True})
        mock_response.usage_metadata = None
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="test-key")
        _, cost = provider.call("sys", "user")
        assert cost == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_llm_provider.py::TestGeminiProvider -v`
Expected: FAIL (GeminiProvider not defined)

- [ ] **Step 3: Implement GeminiProvider**

Add to `src/pipeline/llm_provider.py` (after OpenAIProvider, before the factory):

```python
# Module-level lazy import placeholder
genai = None


def _ensure_genai():
    global genai
    if genai is None:
        from google import genai as _genai
        genai = _genai
    return genai


class GeminiProvider:
    """Google Gemini LLM provider."""

    DEFAULT_MODEL = "gemini-2.5-flash"
    # Pricing per 1M tokens (under 200k context)
    INPUT_COST_PER_M = 0.30
    OUTPUT_COST_PER_M = 2.50

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or self.DEFAULT_MODEL
        self._api_key = api_key or settings.gemini_api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            _ensure_genai()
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
            raise ValueError(
                f"Failed to parse Gemini response as JSON: {e}\nRaw: {content}"
            )

        cost = 0.0
        if response.usage_metadata is not None:
            cost = (
                response.usage_metadata.prompt_token_count * self.INPUT_COST_PER_M
                + response.usage_metadata.candidates_token_count * self.OUTPUT_COST_PER_M
            ) / 1_000_000

        return data, cost
```

Note: The module-level `genai = None` + `_ensure_genai()` pattern lets tests `@patch("src.pipeline.llm_provider.genai")` without importing `google.genai` at module load time.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_llm_provider.py -v`
Expected: All PASS (both TestOpenAIProvider and TestGeminiProvider)

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/llm_provider.py tests/test_llm_provider.py
git commit -m "feat: add GeminiProvider implementation"
```

---

### Task 4: Factory Function

**Files:**
- Modify: `src/pipeline/llm_provider.py`
- Modify: `tests/test_llm_provider.py`

- [ ] **Step 1: Write failing tests for factory**

Add to `tests/test_llm_provider.py`:

```python
from src.pipeline.llm_provider import create_llm_provider


class TestCreateLlmProvider:
    @patch("src.pipeline.llm_provider.settings")
    def test_gemini_default(self, mock_settings):
        mock_settings.llm_provider = "gemini"
        mock_settings.llm_model = ""
        mock_settings.gemini_api_key = "test-key"
        provider = create_llm_provider()
        assert isinstance(provider, GeminiProvider)
        assert provider.model == "gemini-2.5-flash"

    @patch("src.pipeline.llm_provider.settings")
    def test_openai_provider(self, mock_settings):
        mock_settings.llm_provider = "openai"
        mock_settings.llm_model = ""
        mock_settings.openai_api_key = "test-key"
        provider = create_llm_provider()
        assert isinstance(provider, OpenAIProvider)
        assert provider.model == "gpt-4o-mini"

    @patch("src.pipeline.llm_provider.settings")
    def test_explicit_provider_override(self, mock_settings):
        mock_settings.llm_provider = "gemini"
        mock_settings.openai_api_key = "test-key"
        provider = create_llm_provider(provider="openai")
        assert isinstance(provider, OpenAIProvider)

    @patch("src.pipeline.llm_provider.settings")
    def test_model_override(self, mock_settings):
        mock_settings.llm_provider = "gemini"
        mock_settings.llm_model = ""
        mock_settings.gemini_api_key = "test-key"
        provider = create_llm_provider(model="gemini-2.5-pro")
        assert isinstance(provider, GeminiProvider)
        assert provider.model == "gemini-2.5-pro"

    @patch("src.pipeline.llm_provider.settings")
    def test_settings_model_used(self, mock_settings):
        mock_settings.llm_provider = "openai"
        mock_settings.llm_model = "gpt-4o"
        mock_settings.openai_api_key = "test-key"
        provider = create_llm_provider()
        assert isinstance(provider, OpenAIProvider)
        assert provider.model == "gpt-4o"

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            create_llm_provider(provider="anthropic")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_llm_provider.py::TestCreateLlmProvider -v`
Expected: FAIL (create_llm_provider not defined)

- [ ] **Step 3: Implement factory function**

Add to the end of `src/pipeline/llm_provider.py`:

```python
def create_llm_provider(
    provider: str | None = None,
    model: str | None = None,
) -> LLMProvider:
    """Create an LLM provider based on config or explicit overrides."""
    provider_name = provider or settings.llm_provider
    if provider_name == "gemini":
        return GeminiProvider(model=model or settings.llm_model or None)
    elif provider_name == "openai":
        return OpenAIProvider(model=model or settings.llm_model or None)
    else:
        raise ValueError(
            f"Unknown LLM provider '{provider_name}'. Valid: gemini, openai"
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_llm_provider.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/llm_provider.py tests/test_llm_provider.py
git commit -m "feat: add create_llm_provider factory function"
```

---

### Task 5: Refactor BriefProcessor to Use LLMProvider

**Files:**
- Modify: `src/pipeline/brief_processor.py`
- Modify: `tests/test_brief_processor.py`

- [ ] **Step 1: Update BriefProcessor to accept LLMProvider**

In `src/pipeline/brief_processor.py`:

1. Remove these imports:
   ```python
   from openai import APIError, OpenAI
   from src.config import settings
   ```

2. Add this import:
   ```python
   from src.pipeline.llm_provider import LLMProvider, create_llm_provider
   ```

3. Replace the `__init__`, `_get_client`, and `_call_llm` methods:

   ```python
   class BriefProcessor:
       """Transforms a CreativeBrief into a ProcessedBrief via LLM."""

       SYSTEM_PROMPT = """..."""  # keep existing SYSTEM_PROMPT unchanged

       def __init__(self, provider: LLMProvider | None = None) -> None:
           self.provider = provider or create_llm_provider()

       def _call_llm(self, messages: list[dict]) -> tuple[dict, float]:
           """Call LLM via provider and return parsed JSON response with cost."""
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

   Remove the `_get_client` method entirely.

4. The `process` and `_parse_response` methods stay exactly the same.

- [ ] **Step 2: Update tests to use mock provider**

In `tests/test_brief_processor.py`:

1. Remove the `_mock_openai` helper function.

2. Add a mock provider helper:

   ```python
   from unittest.mock import MagicMock

   def _make_mock_provider(response_dict, cost=0.0):
       """Create a mock LLMProvider returning the given response."""
       provider = MagicMock()
       provider.call.return_value = (response_dict, cost)
       return provider
   ```

3. Replace `TestCallLlm` class with:

   ```python
   class TestCallLlm:
       def test_call_llm_returns_parsed_json(self):
           provider = _make_mock_provider({"key": "value"})
           processor = BriefProcessor(provider=provider)
           data, cost = processor._call_llm([
               {"role": "system", "content": "sys"},
               {"role": "user", "content": "test"},
           ])
           assert data == {"key": "value"}
           assert isinstance(cost, float)

       def test_call_llm_extracts_system_and_user(self):
           provider = _make_mock_provider({"ok": True})
           processor = BriefProcessor(provider=provider)
           processor._call_llm([
               {"role": "system", "content": "Be helpful"},
               {"role": "user", "content": "Hello"},
           ])
           provider.call.assert_called_once_with("Be helpful", "Hello")

       def test_call_llm_propagates_cost(self):
           provider = _make_mock_provider({"ok": True}, cost=0.00123)
           processor = BriefProcessor(provider=provider)
           _, cost = processor._call_llm([
               {"role": "system", "content": "sys"},
               {"role": "user", "content": "test"},
           ])
           assert abs(cost - 0.00123) < 1e-9
   ```

4. Replace `TestCallLlmReturnsTuple` with:

   ```python
   class TestCallLlmReturnsTuple:
       def test_call_llm_returns_tuple(self):
           provider = _make_mock_provider({"key": "value"}, cost=0.001)
           processor = BriefProcessor(provider=provider)
           result = processor._call_llm([
               {"role": "system", "content": "sys"},
               {"role": "user", "content": "test"},
           ])
           assert isinstance(result, tuple)
           assert len(result) == 2

       def test_call_llm_cost_from_provider(self):
           provider = _make_mock_provider({"key": "value"}, cost=0.75)
           processor = BriefProcessor(provider=provider)
           data, cost = processor._call_llm([
               {"role": "system", "content": "sys"},
               {"role": "user", "content": "test"},
           ])
           assert abs(cost - 0.75) < 1e-9
           assert data == {"key": "value"}

       def test_call_llm_zero_cost(self):
           provider = _make_mock_provider({"key": "value"}, cost=0.0)
           processor = BriefProcessor(provider=provider)
           _, cost = processor._call_llm([
               {"role": "system", "content": "sys"},
               {"role": "user", "content": "test"},
           ])
           assert cost == 0.0
   ```

5. Update `TestProcess` — replace all `@patch("src.pipeline.brief_processor.OpenAI")` with mock provider injection:

   ```python
   class TestProcess:
       def test_happy_path(self):
           provider = _make_mock_provider(MOCK_LLM_RESPONSE)
           processor = BriefProcessor(provider=provider)
           result = processor.process(_make_brief())

           assert result.full_script == MOCK_LLM_RESPONSE["full_script"]
           assert len(result.segments) == 3
           assert result.estimated_duration == 30.0

       def test_segment_types_present(self):
           provider = _make_mock_provider(MOCK_LLM_RESPONSE)
           processor = BriefProcessor(provider=provider)
           result = processor.process(_make_brief())

           types = [s.segment_type for s in result.segments]
           assert "hook" in types
           assert "body" in types
           assert "cta" in types

       def test_visual_search_queries_nonempty(self):
           provider = _make_mock_provider(MOCK_LLM_RESPONSE)
           processor = BriefProcessor(provider=provider)
           result = processor.process(_make_brief())

           for segment in result.segments:
               assert len(segment.visual_search_queries) >= 1

       def test_style_config_propagation(self):
           ref = Path("/ref/style.mp4")
           brief = _make_brief(
               style_consistency=0.8,
               style_anchor_mode="reference_clip",
               style_reference_path=ref,
           )
           provider = _make_mock_provider(MOCK_LLM_RESPONSE)
           processor = BriefProcessor(provider=provider)
           result = processor.process(brief)

           assert result.style_config.consistency == 0.8
           assert result.style_config.anchor_mode == "reference_clip"
           assert result.style_config.reference_path == ref

       def test_platform_specs_tiktok(self):
           provider = _make_mock_provider(MOCK_LLM_RESPONSE)
           processor = BriefProcessor(provider=provider)
           result = processor.process(_make_brief(platform="tiktok"))
           assert result.platform_specs.safe_zone_pct == 0.85

       def test_invalid_segment_type_raises(self):
           bad_response = {
               "full_script": "test",
               "segments": [{
                   "segment_text": "test",
                   "segment_type": "intro",
                   "target_duration": 5.0,
                   "visual_search_queries": ["test"],
                   "visual_style_hint": "test",
               }],
           }
           provider = _make_mock_provider(bad_response)
           processor = BriefProcessor(provider=provider)
           with pytest.raises(ValueError, match="Invalid segment_type"):
               processor.process(_make_brief())

       def test_empty_queries_raises(self):
           bad_response = {
               "full_script": "test",
               "segments": [{
                   "segment_text": "test",
                   "segment_type": "hook",
                   "target_duration": 5.0,
                   "visual_search_queries": [],
                   "visual_style_hint": "test",
               }],
           }
           provider = _make_mock_provider(bad_response)
           processor = BriefProcessor(provider=provider)
           with pytest.raises(ValueError, match="visual_search_queries"):
               processor.process(_make_brief())

       def test_missing_fields_raises(self):
           provider = _make_mock_provider({"full_script": "test"})
           processor = BriefProcessor(provider=provider)
           with pytest.raises(ValueError, match="Missing required field"):
               processor.process(_make_brief())

       def test_duration_drift_warns(self, caplog):
           drifted = {
               "full_script": "test",
               "segments": [
                   {
                       "segment_text": "hook",
                       "segment_type": "hook",
                       "target_duration": 20.0,
                       "visual_search_queries": ["test visual"],
                       "visual_style_hint": "test",
                   },
                   {
                       "segment_text": "cta",
                       "segment_type": "cta",
                       "target_duration": 20.0,
                       "visual_search_queries": ["test visual"],
                       "visual_style_hint": "test",
                   },
               ],
           }
           provider = _make_mock_provider(drifted)
           processor = BriefProcessor(provider=provider)
           with caplog.at_level(logging.WARNING):
               result = processor.process(_make_brief(duration_target=30))

           assert "duration" in caplog.text.lower()
           assert result.estimated_duration == 40.0

       def test_missing_style_hint_warns(self, caplog):
           response = {
               "full_script": "test",
               "segments": [{
                   "segment_text": "test",
                   "segment_type": "hook",
                   "target_duration": 30.0,
                   "visual_search_queries": ["close-up shot", "wide angle"],
               }],
           }
           provider = _make_mock_provider(response)
           processor = BriefProcessor(provider=provider)
           with caplog.at_level(logging.WARNING):
               result = processor.process(_make_brief())

           assert "visual_style_hint" in caplog.text
           assert result.segments[0].visual_style_hint == ""
   ```

6. Update `TestProcessPopulatesProcessingCost` — these already mock `_call_llm` directly, so no change needed.

7. Remove tests that are no longer relevant:
   - `test_call_llm_invalid_json_raises` — JSON parsing now in provider, tested in `test_llm_provider.py`
   - `test_call_llm_empty_choices_raises` — OpenAI-specific, tested in `test_llm_provider.py`
   - `test_call_llm_api_error_wrapped` — provider-specific, tested in `test_llm_provider.py`
   - `test_lazy_client_init` — provider-specific, tested in `test_llm_provider.py`
   - `test_call_llm_uses_configured_model` — model config now in provider, tested in `test_llm_provider.py`

- [ ] **Step 3: Run all tests**

Run: `pytest tests/test_brief_processor.py tests/test_llm_provider.py tests/test_stage2.py -v`
Expected: All PASS

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor.py
git commit -m "refactor: use LLMProvider in BriefProcessor instead of direct OpenAI"
```

---

### Task 6: Verify Full Test Suite

**Files:** None (verification only)

- [ ] **Step 1: Run full test suite**

Run: `pytest tests/ -v`
Expected: All tests PASS (should be ~136+ tests)

- [ ] **Step 2: Verify no remaining OpenAI imports in brief_processor.py**

Run: `grep -n "openai\|OpenAI" src/pipeline/brief_processor.py`
Expected: No matches

- [ ] **Step 3: Commit (if any fixes needed)**

Only if fixes were needed in steps 1-2.
