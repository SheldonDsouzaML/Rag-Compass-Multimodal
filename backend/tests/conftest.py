from pathlib import Path

import pytest

from rag_compass.config import Settings
from rag_compass.embeddings import FakeEmbedder
from rag_compass.generation import EvidenceOnlyGenerator
from rag_compass.main import create_app
from rag_compass.storage import SQLiteStore


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        database_path=tmp_path / "data" / "test.sqlite3",
        chunk_size=20,
        chunk_overlap=3,
    )


@pytest.fixture
def app(test_settings):
    store = SQLiteStore(test_settings.database_path)
    return create_app(
        settings=test_settings,
        store=store,
        embedder=FakeEmbedder(),
        generator=EvidenceOnlyGenerator(),
    )
