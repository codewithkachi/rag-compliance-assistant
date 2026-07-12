import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragc.ingest import ingest  # noqa: E402
from ragc.pipeline import RagPipeline  # noqa: E402
from ragc.retrieval import HybridRetriever  # noqa: E402


@pytest.fixture(scope="session")
def store(tmp_path_factory):
    index = tmp_path_factory.mktemp("index") / "chunks.db"
    return ingest(index_file=index)


@pytest.fixture(scope="session")
def pipeline(store):
    return RagPipeline(HybridRetriever(store))
