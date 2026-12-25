import pytest
from pydantic import ValidationError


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


def test_cors_origins_are_split(make_settings):
    settings = make_settings(cors_allowed_origins="http://a.test, http://b.test,")
    assert settings.cors_origins_list == ["http://a.test", "http://b.test"]
