"""GeminiClient unit tests. The google-genai SDK is replaced by a fake: no network, no real key."""

import logging
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors
from pydantic import BaseModel

from app.core.config import LLMProvider, settings
from app.llm import client as llm_module
from app.llm.client import (
    GeminiClient,
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    get_llm_client,
)

KEY = "AIza-SENTINEL-KEY-0123456789"


class Out(BaseModel):
    answer: str


class FakeSDK:
    """Mimics client.models.generate_content; plays back `script` (exceptions are raised)."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._call)

    def _call(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


def ok(answer="fine"):
    return SimpleNamespace(parsed=Out(answer=answer), text=f'{{"answer": "{answer}"}}')


def api_error(code, message="boom", status="X"):
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"code": code, "message": message, "status": status}})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)


def make(sdk, **kw):
    return GeminiClient(api_key=KEY, model="test-model", client=sdk, **kw)


def test_successful_call_sends_system_prompt_model_prompt_and_schema():
    sdk = FakeSDK(ok("hello"))
    out = make(sdk).generate_structured("SYSTEM RULES", "the prompt", Out)
    assert out == Out(answer="hello")
    (call,) = sdk.calls
    assert call["model"] == "test-model" and call["contents"] == "the prompt"
    cfg = call["config"]
    assert cfg.system_instruction == "SYSTEM RULES"
    assert cfg.response_mime_type == "application/json" and cfg.response_schema is Out
    assert cfg.temperature == settings.llm_temperature


def test_falls_back_to_raw_json_text_when_sdk_did_not_parse():
    sdk = FakeSDK(SimpleNamespace(parsed=None, text='{"answer": "from text"}'))
    assert make(sdk).generate_structured("s", "p", Out).answer == "from text"


@pytest.mark.parametrize("text", ["not json", '{"wrong": 1}', ""])
def test_unusable_model_output_is_a_provider_error(text):
    sdk = FakeSDK(SimpleNamespace(parsed=None, text=text))
    with pytest.raises(LLMProviderError, match="required format"):
        make(sdk).generate_structured("s", "p", Out)


# --- API key loading --------------------------------------------------------
def test_key_and_model_loaded_from_settings(monkeypatch):
    from pydantic import SecretStr

    monkeypatch.setattr(settings, "gemini_api_key", SecretStr(KEY))
    monkeypatch.setattr(settings, "llm_model", "configured-model")
    c = GeminiClient()
    assert c._api_key == KEY and c.model == "configured-model"


def test_missing_key_is_a_clear_configuration_error(monkeypatch):
    from pydantic import SecretStr

    monkeypatch.setattr(settings, "gemini_api_key", SecretStr(""))
    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY is not set"):
        GeminiClient()


def test_unimplemented_provider_is_a_configuration_error(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", LLMProvider.OPENAI)
    with pytest.raises(LLMConfigurationError, match="not implemented"):
        get_llm_client()


def test_key_is_a_secret_in_settings_repr():
    assert "AIza" not in repr(settings) and "AIza" not in str(settings.model_dump())


# --- failure translation ----------------------------------------------------
@pytest.mark.parametrize(
    "exc, expected, text",
    [
        (api_error(401, "unauthorized"), LLMConfigurationError, "rejected the API key"),
        (api_error(403, "permission denied"), LLMConfigurationError, "rejected the API key"),
        (api_error(400, "API key not valid. Please pass a valid API key."), LLMConfigurationError, "rejected the API key"),
        (api_error(404, "model gone"), LLMConfigurationError, "test-model"),
        (api_error(429, "quota exceeded", "RESOURCE_EXHAUSTED"), LLMRateLimitError, "rate limit or quota"),
        (api_error(504, "deadline", "DEADLINE_EXCEEDED"), LLMTimeoutError, "timed out"),
        (httpx.ReadTimeout("slow"), LLMTimeoutError, "did not respond"),
        (api_error(503, "high demand"), LLMProviderError, "overloaded"),
        (api_error(500, "internal"), LLMProviderError, "HTTP 500"),
        (api_error(400, "bad request"), LLMProviderError, "HTTP 400"),
        (RuntimeError("weird"), LLMProviderError, "Unexpected"),
    ],
)
def test_provider_failures_are_translated(exc, expected, text):
    with pytest.raises(expected, match=text):
        make(FakeSDK(exc), max_retries=0).generate_structured("s", "p", Out)


def test_transient_errors_are_retried_then_succeed():
    sdk = FakeSDK(api_error(503, "overloaded"), ok("recovered"))
    assert make(sdk, max_retries=1).generate_structured("s", "p", Out).answer == "recovered"
    assert len(sdk.calls) == 2


def test_timeouts_are_retried_once_then_reported():
    sdk = FakeSDK(api_error(504, "deadline"))
    with pytest.raises(LLMTimeoutError):
        make(sdk, max_retries=1).generate_structured("s", "p", Out)
    assert len(sdk.calls) == 2


def test_retries_can_be_disabled():
    sdk = FakeSDK(api_error(503, "overloaded"), ok())
    with pytest.raises(LLMProviderError):
        make(sdk, max_retries=0).generate_structured("s", "p", Out)
    assert len(sdk.calls) == 1


@pytest.mark.parametrize("code", [401, 429])
def test_auth_and_quota_errors_are_never_retried(code):
    sdk = FakeSDK(api_error(code, "no"), ok())
    with pytest.raises((LLMConfigurationError, LLMRateLimitError)):
        make(sdk, max_retries=3).generate_structured("s", "p", Out)
    assert len(sdk.calls) == 1


def test_api_key_never_appears_in_errors_or_logs(caplog):
    leaky = api_error(400, f"API key not valid: {KEY}")
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMConfigurationError) as info:
            make(FakeSDK(leaky), max_retries=0).generate_structured("s", "p", Out)
    assert KEY not in str(info.value)
    assert KEY not in caplog.text
    assert info.value.__cause__ is None and info.value.__suppress_context__  # SDK text not chained
