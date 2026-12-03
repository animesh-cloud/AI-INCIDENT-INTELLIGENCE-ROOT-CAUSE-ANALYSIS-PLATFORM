import pytest
from pydantic import ValidationError

from app.core.config import LLMProvider, Settings


def make(**overrides) -> Settings:
    # _env_file=None: ignore backend/.env so tests don't depend on local config
    return Settings(_env_file=None, **overrides)


def test_defaults_have_no_llm_key():
    s = make()
    assert s.llm_provider is LLMProvider.GEMINI
    assert s.llm_configured is False


def test_llm_key_follows_selected_provider():
    s = make(llm_provider="openai", openai_api_key="abc", gemini_api_key="")
    assert s.llm_api_key == "abc"
    assert s.llm_configured is True


def test_database_url_encodes_special_characters():
    s = make(postgres_user="u", postgres_password="p@ss/word")
    assert "p%40ss%2Fword" in s.database_url
    assert s.database_url.startswith("postgresql+psycopg://u:")


def test_invalid_port_is_rejected():
    with pytest.raises(ValidationError):
        make(postgres_port="abc")


def test_unknown_provider_is_rejected():
    with pytest.raises(ValidationError):
        make(llm_provider="gemni")


def test_secrets_are_masked_in_repr():
    s = make(postgres_password="topsecret")
    assert "topsecret" not in repr(s)
