from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.core.config import Settings
from src.main import create_app

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


@pytest.fixture
def make_settings() -> Callable[..., Settings]:
    """Build settings that ignore the developer's .env file."""

    def _make(**overrides: object) -> Settings:
        return Settings(_env_file=None, **{"docs_dir": str(SAMPLE_DOCS), **overrides})

    return _make


@pytest.fixture
def client(make_settings: Callable[..., Settings]) -> Iterator[TestClient]:
    with TestClient(create_app(make_settings())) as test_client:
        yield test_client
