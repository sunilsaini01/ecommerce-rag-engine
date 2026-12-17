"""Retrieval-layer unit tests. These test pure logic (RRF fusion) without a
live Qdrant instance — ProductSearchService.__init__ makes a real
AsyncQdrantClient/ProductEmbedder, which is too heavy for a unit test, so
we exercise `_rrf_fusion` directly via a bare instance whose __init__ is
bypassed."""

import uuid
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from config.settings import settings
from src.backend.models.api_schemas import SearchQueryRequest
from src.backend.services.search import CANDIDATE_DEPTH, RRF_K, ProductSearchService, rank_fused
from src.ingestion import ingest, pipeline
from src.ingestion.collection import IncompatibleCollectionError, dense_vectors_config
from tests.helpers import sample_target


def _make_service() -> ProductSearchService:
    return ProductSearchService.__new__(ProductSearchService)


def _hit(doc_id, payload=None) -> dict:
    return {"id": doc_id, "score": 1.0, "payload": payload or {"title": f"Product {doc_id}"}}


class TestRRFFusion:
    def test_single_method_ranking_preserved(self):
        service = _make_service()
        dense_hits = [_hit("a"), _hit("b"), _hit("c")]
        result = service._rrf_fusion(dense_hits, [], limit=5)
        ids = [r["id"] for r in result]
        assert ids == ["a", "b", "c"]

    def test_agreement_across_both_methods_boosts_rank(self):
        """A doc found by BOTH dense and sparse retrieval should outrank a
        doc found by only one, even if the single-method doc ranked #1
        there — this is the entire point of RRF fusion."""
        service = _make_service()
        dense_hits = [_hit("only_dense"), _hit("both")]
        sparse_hits = [_hit("both"), _hit("only_sparse")]
        result = service._rrf_fusion(dense_hits, sparse_hits, limit=5)
        assert result[0]["id"] == "both"

    def test_empty_inputs_returns_empty(self):
        service = _make_service()
        assert service._rrf_fusion([], [], limit=5) == []

    def test_limit_is_respected(self):
        service = _make_service()
        dense_hits = [_hit(str(i)) for i in range(10)]
        result = service._rrf_fusion(dense_hits, [], limit=3)
        assert len(result) == 3

    def test_duplicate_across_methods_not_double_counted_in_output(self):
        """A doc appearing in both hit lists must appear exactly once in
        the fused output, not twice."""
        service = _make_service()
        dense_hits = [_hit("x")]
        sparse_hits = [_hit("x")]
        result = service._rrf_fusion(dense_hits, sparse_hits, limit=5)
        assert len(result) == 1
        assert result[0]["id"] == "x"

    def test_score_matches_rrf_formula(self):
        service = _make_service()
        dense_hits = [_hit("a")]  # rank 0
        result = service._rrf_fusion(dense_hits, [], limit=5)
        expected_score = 1.0 / (RRF_K + 1)
        assert abs(result[0]["score"] - expected_score) < 1e-9


DENSE_QUERY = [1.0, 0.0]
SPARSE_QUERY = {"indices": [1], "values": [1.0]}


def build_controlled_collection(client, name, dense_order, sparse_order):
    """Scores are constructed so each method returns exactly the given order;
    an ID missing from sparse_order has no matching term and isn't returned."""
    client.create_collection(
        name,
        vectors_config={"dense": models.VectorParams(size=2, distance=models.Distance.DOT)},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    points = []
    for position, pid in enumerate(dense_order):
        sparse = (
            models.SparseVector(indices=[1], values=[100.0 - sparse_order.index(pid)])
            if pid in sparse_order else models.SparseVector(indices=[2], values=[1.0])
        )
        points.append(models.PointStruct(
            id=pid, payload={"id": str(pid), "title": f"Product {pid}"},
            vector={"dense": [100.0 - position, 0.0], "sparse": sparse},
        ))
    client.upsert(name, points, wait=True)


def make_search_service(sync_client):
    service = _make_service()
    service._verified = {settings.COLLECTION_NAME}
    service.client = AsyncMock()
    service.client.query_points.side_effect = lambda **kwargs: sync_client.query_points(**kwargs)
    return service


# (dense order, sparse order)
CONTROLLED_RANKINGS = [
    pytest.param([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], id="agreement"),
    pytest.param([1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1], id="reversed-all-pairs-tie"),
    pytest.param([1, 2, 3, 4], [4], id="missing-from-sparse"),
    pytest.param([1, 2, 3], [], id="sparse-empty"),
    # Beyond the candidate depth, so methods return different candidates.
    pytest.param(list(range(1, 51)), list(range(50, 0, -1)), id="deeper-than-candidates"),
    # Agreement at rank 5 beats a single rank 1 with k=60, but not with
    # Qdrant's default k=2.
    pytest.param(list(range(1, 31)), [30, 29, 28, 27, 5], id="smoothing-sensitive"),
]


async def assert_native_equals_fallback(client, name, monkeypatch, dense_order, sparse_order):
    monkeypatch.setattr(settings, "COLLECTION_NAME", name)
    build_controlled_collection(client, name, dense_order, sparse_order)
    service = make_search_service(client)
    for limit in (1, 3, 5, 20):
        native = await service._native_fusion_search(DENSE_QUERY, SPARSE_QUERY, limit)
        fallback = await service._fallback_fusion_search(DENSE_QUERY, SPARSE_QUERY, limit)
        assert [r["id"] for r in native] == [r["id"] for r in fallback]
        assert [r["score"] for r in native] == pytest.approx([r["score"] for r in fallback], abs=1e-6)
        ids = [r["id"] for r in native]
        assert len(ids) == len(set(ids)) == min(limit, len(set(dense_order[:20]) | set(sparse_order[:20])))


class TestNativeFallbackEquivalence:
    @pytest.mark.parametrize("dense_order,sparse_order", CONTROLLED_RANKINGS)
    async def test_same_ids_order_and_scores(self, monkeypatch, dense_order, sparse_order):
        client = QdrantClient(location=":memory:")
        try:
            await assert_native_equals_fallback(client, "controlled", monkeypatch, dense_order, sparse_order)
        finally:
            client.close()

    def test_smoothing_is_k60_with_one_based_ranks(self):
        """`both` is 5th in each method: 2/65 > 1/61. With Qdrant's default
        k=2 it would lose: 2/6 < 1/2."""
        dense = [_hit(x) for x in ("d1", "d2", "d3", "d4", "both")]
        sparse = [_hit(x) for x in ("s1", "s2", "s3", "s4", "both")]
        result = _make_service()._rrf_fusion(dense, sparse, limit=1)
        assert result[0]["id"] == "both"
        assert result[0]["score"] == pytest.approx(2 / 65)

    def test_candidate_depth_covers_the_largest_api_limit(self):
        SearchQueryRequest(q="x", limit=CANDIDATE_DEPTH)

        with pytest.raises(ValidationError):
            SearchQueryRequest(q="x", limit=CANDIDATE_DEPTH + 1)

    def test_ties_break_by_product_id_regardless_of_input_order(self):
        tied = [{"id": i, "score": 0.5} for i in ("c", "a", "b")]
        assert [r["id"] for r in rank_fused([*tied, {"id": "z", "score": 0.9}], 3)] == ["z", "a", "b"]
        assert [r["id"] for r in rank_fused(tied[::-1], 2)] == ["a", "b"]


@pytest.mark.integration
class TestRealQdrant:
    """Needs a running Qdrant (QDRANT_HOST/QDRANT_PORT/QDRANT_GRPC_PORT). Uses
    uniquely named temporary collections and never touches COLLECTION_NAME."""

    @pytest.fixture
    def collection(self):
        client = QdrantClient(
            host=settings.QDRANT_HOST, port=settings.QDRANT_PORT,
            grpc_port=settings.QDRANT_GRPC_PORT, prefer_grpc=True,
        )
        try:
            client.get_collections()
        except Exception as exc:
            client.close()
            pytest.skip(f"Qdrant is not reachable: {type(exc).__name__}")
        name = f"test_phase1_{uuid.uuid4().hex}"
        yield client, name
        client.delete_collection(name)
        client.close()

    @pytest.mark.parametrize("dense_order,sparse_order", CONTROLLED_RANKINGS)
    async def test_native_equals_fallback(self, collection, monkeypatch, dense_order, sparse_order):
        client, name = collection
        await assert_native_equals_fallback(client, name, monkeypatch, dense_order, sparse_order)

    async def test_tied_results_are_repeatable(self, collection, monkeypatch):
        client, name = collection
        monkeypatch.setattr(settings, "COLLECTION_NAME", name)
        build_controlled_collection(client, name, [1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1])
        service = make_search_service(client)
        orders = {
            tuple(r["id"] for r in await service._native_fusion_search(DENSE_QUERY, SPARSE_QUERY, 3))
            for _ in range(30)
        }
        assert len(orders) == 1

    def test_enable_idf_migrates_in_place(self, collection, monkeypatch):
        client, name = collection
        monkeypatch.setattr(settings, "COLLECTION_NAME", name)
        client.create_collection(
            name, vectors_config=dense_vectors_config(),
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )
        # Term 1 is in every document, term 2 only in document 2.
        client.upsert(name, [
            models.PointStruct(id=i, payload={"id": str(i)}, vector={
                "dense": [1.0] * 384, "sparse": models.SparseVector(indices=indices, values=values),
            }) for i, indices, values in ((1, [1], [1.5]), (2, [2], [1.0]), (3, [1], [1.0]), (4, [1], [1.0]))
        ], wait=True)
        with pytest.raises(IncompatibleCollectionError):
            pipeline.prepare_collection(client, sample_target(name), rebuild=False)

        def top():
            query = models.SparseVector(indices=[1, 2], values=[1.0, 1.0])
            return client.query_points(name, query=query, using="sparse", limit=1).points[0].id

        assert top() == 1
        ingest.enable_idf(client)
        pipeline.prepare_collection(client, sample_target(name), rebuild=False)
        assert top() == 2  # the rare term now dominates
        assert client.count(name).count == 4
