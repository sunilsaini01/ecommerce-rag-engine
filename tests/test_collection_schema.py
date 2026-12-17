"""Collection schema, BM25 encoding, and the explicit IDF migration."""

import sys
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from config.settings import settings
from src.backend.main import app
from src.backend.services.errors import DependencyUnavailable
from src.backend.services.search import ProductSearchService
from src.ingestion import ingest, pipeline
from src.ingestion.collection import (
    IncompatibleCollectionError,
    dense_vectors_config,
    schema_problems,
    sparse_vectors_config,
)
from src.ingestion.embedder import ProductEmbedder
from tests.helpers import collection_info, sample_target

NO_IDF = {"sparse": models.SparseVectorParams()}


@pytest.fixture
def qdrant():
    client = QdrantClient(location=":memory:")
    yield client
    client.close()


def create_legacy_collection(client):
    client.create_collection(
        settings.COLLECTION_NAME, vectors_config=dense_vectors_config(), sparse_vectors_config=NO_IDF,
    )
    client.upsert(settings.COLLECTION_NAME, [models.PointStruct(
        id=1, payload={"id": "1"},
        vector={"dense": [1.0] * 384, "sparse": models.SparseVector(indices=[1], values=[1.0])},
    )])


def test_expected_schema_is_compatible():
    assert schema_problems(collection_info()) == []


@pytest.mark.parametrize("info,expected", [
    (collection_info(sparse_vectors=NO_IDF), "IDF"),
    (collection_info(sparse_vectors={"bm25": sparse_vectors_config()["sparse"]}), "missing named sparse vector"),
    (collection_info(vectors={"dense": models.VectorParams(size=768, distance=models.Distance.COSINE)}), "768"),
    (collection_info(vectors={"dense": models.VectorParams(size=384, distance=models.Distance.DOT)}), "distance"),
    (collection_info(vectors=models.VectorParams(size=384, distance=models.Distance.COSINE)), "missing named dense"),
])
def test_each_incompatibility_is_reported(info, expected):
    problems = schema_problems(info)
    assert len(problems) == 1 and expected in problems[0]


def test_new_collection_has_idf_and_is_reusable(qdrant):
    for _ in range(2):
        pipeline.prepare_collection(qdrant, sample_target(), rebuild=False)
    assert schema_problems(qdrant.get_collection(settings.COLLECTION_NAME)) == []


def test_incompatible_collection_is_rejected_without_changes(qdrant):
    create_legacy_collection(qdrant)
    with pytest.raises(IncompatibleCollectionError, match="--enable-idf"):
        pipeline.prepare_collection(qdrant, sample_target(), rebuild=False)
    assert qdrant.count(settings.COLLECTION_NAME).count == 1
    assert qdrant.get_collection(settings.COLLECTION_NAME).config.params.sparse_vectors["sparse"].modifier is None


def test_enable_idf_refuses_other_incompatibilities():
    client = MagicMock()
    client.get_collection.return_value = collection_info(
        vectors={"dense": models.VectorParams(size=768, distance=models.Distance.COSINE)}, sparse_vectors=NO_IDF,
    )
    with pytest.raises(IncompatibleCollectionError, match="768"):
        ingest.enable_idf(client)
    client.update_collection.assert_not_called()


def test_enable_idf_cli_only_updates_the_schema(monkeypatch):
    client = MagicMock()
    client.get_collection.side_effect = [collection_info(sparse_vectors=NO_IDF), collection_info()]
    monkeypatch.setattr(ingest, "get_client", lambda: client)
    monkeypatch.setattr(ingest, "ProductEmbedder", MagicMock(side_effect=AssertionError("must not ingest")))
    monkeypatch.setattr(sys, "argv", ["ingest", "--enable-idf"])
    ingest.main()
    config = client.update_collection.call_args.kwargs["sparse_vectors_config"]["sparse"]
    assert config.modifier == models.Modifier.IDF
    client.delete_collection.assert_not_called()
    client.upsert.assert_not_called()


async def test_search_refuses_index_without_idf():
    service = ProductSearchService.__new__(ProductSearchService)
    service.client = AsyncMock()
    service.client.get_collection.return_value = collection_info(sparse_vectors=NO_IDF)
    with pytest.raises(DependencyUnavailable) as exc:
        await service.search("widget")
    assert isinstance(exc.value.__cause__, IncompatibleCollectionError)
    service.client.query_points.assert_not_called()


def test_ready_reports_incompatible_schema(monkeypatch):
    for name in ("search_service", "cache_service", "llm_service"):
        monkeypatch.setattr(app.state, name, AsyncMock(), raising=False)
    app.state.search_service.client.get_collection.return_value = collection_info(sparse_vectors=NO_IDF)
    response = TestClient(app).get("/ready")
    assert response.status_code == 503
    assert response.json()["checks"]["qdrant_catalog"] == "incompatible_schema"


def test_queries_and_documents_use_their_own_bm25_encoding():
    embedder = ProductEmbedder.__new__(ProductEmbedder)
    vector = MagicMock(indices=np.array([7, 9]), values=np.array([1, 1], dtype=np.int32))
    embedder.sparse_model = MagicMock()
    embedder.sparse_model.query_embed.return_value = iter([vector])
    assert embedder.embed_sparse_query("wireless wireless charger") == {
        "indices": [7, 9], "values": [1.0, 1.0], "nnz": 2,
    }
    embedder.sparse_model.embed.assert_not_called()

    embedder.dense_model = MagicMock()
    embedder.dense_model.embed.return_value = iter([])
    embedder.sparse_model.embed.return_value = iter([vector])
    embedder.embed_text_chunks(["a document"])
    embedder.sparse_model.embed.assert_called_once_with(["a document"])
