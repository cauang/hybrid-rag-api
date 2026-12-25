from pathlib import Path

import pytest
from pydantic import ValidationError

from src.core.config import Settings


def test_choices_are_normalized(make_settings):
    settings = make_settings(llm_provider=" Ollama ", log_level="DEBUG")
    assert (settings.llm_provider, settings.log_level) == ("ollama", "debug")


@pytest.mark.parametrize(
    "overrides",
    [
        {"llm_provider": "olama"},
        {"embedding_provider": "openai"},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"memory_max_turns": -1},
    ],
)
def test_invalid_settings_fail_at_startup(make_settings, overrides):
    with pytest.raises(ValidationError):
        make_settings(**overrides)


@pytest.mark.parametrize("base_url", ["https://api.openai.com/v1", "https://eu.api.openai.com/v1"])
def test_openai_without_a_key_fails_at_startup(make_settings, base_url):
    with pytest.raises(ValidationError, match="OPENAI_API_KEY"):
        make_settings(llm_provider="openai", openai_base_url=base_url, openai_api_key=" ")


@pytest.mark.parametrize(
    "overrides",
    [
        {"llm_provider": "openai", "openai_api_key": "test-key"},
        {"llm_provider": "openai", "openai_base_url": "http://localhost:8080/v1"},
        {"llm_provider": "openai", "openai_base_url": "https://openai.com.example/v1"},
        {"llm_provider": "extractive"},
    ],
)
def test_the_key_is_optional_for_other_servers_and_providers(make_settings, overrides):
    assert make_settings(**overrides).llm_provider == overrides["llm_provider"]


def test_startup_errors_do_not_print_secrets(make_settings):
    with pytest.raises(ValidationError) as error:
        make_settings(ingest_api_key="s3cret", chunk_size=1, chunk_overlap=2)
    assert "s3cret" not in str(error.value)


def test_env_example_documents_the_defaults(make_settings):
    example = Settings(_env_file=Path(__file__).resolve().parent.parent / ".env.example")
    assert example == make_settings(docs_dir=example.docs_dir)


def test_cors_origins_are_split(make_settings):
    settings = make_settings(cors_allowed_origins="http://a.test, http://b.test,")
    assert settings.cors_origins_list == ["http://a.test", "http://b.test"]
