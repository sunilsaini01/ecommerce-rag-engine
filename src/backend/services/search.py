import asyncio
from loguru import logger
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    SparseVector,
    Prefetch,
    Rrf,
    RrfQuery,
    Filter,
    FieldCondition,
    MatchValue,
    Range,
)

from config.settings import settings
from src.backend.models.api_schemas import ProductFilters
from src.backend.services.catalogs import CATALOGS
from src.backend.services.errors import CatalogNotLoaded, DependencyUnavailable
from src.ingestion.collection import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME, IncompatibleCollectionError, require_compatible
from src.ingestion.embedder import DENSE_MODEL_NAME, SPARSE_MODEL_NAME, ProductEmbedder
from src.ingestion.text import brand_key
from src.backend.observability.tracing import traceable

# Reciprocal Rank Fusion: score = sum over methods of 1 / (RRF_K + rank),
# with rank starting at 1.
RRF_K = 60
# Qdrant computes 1 / (k + position) with position starting at 0, and defaults
# to k=2, so its `k` must be one higher to produce the same scores.
QDRANT_RRF_K = RRF_K + 1
# Hits taken from each method before fusion. Must be >= the API's maximum
# limit (20), and identical on the native and fallback paths.
CANDIDATE_DEPTH = 20


def retrieval_config() -> dict:
    """Code-level settings that change which products are retrieved. Part of
    the answer-cache identity (see cache.py)."""
    return {
        "dense_model": DENSE_MODEL_NAME,
        "sparse_model": SPARSE_MODEL_NAME,
        "sparse_query_encoding": "bm25-query-idf",
        "rrf_k": RRF_K,
        "candidate_depth": CANDIDATE_DEPTH,
    }


def rank_fused(results: list[dict], limit: int) -> list[dict]:
    """Order by score, breaking ties by product ID as a string.

    Ties are common in RRF (rank i in dense only equals rank i in sparse
    only) and Qdrant returns tied points in an order that varies between
    identical requests, so both paths apply this same rule."""
    return sorted(results, key=lambda r: (-r["score"], str(r["id"])))[:limit]


def build_product_filter(filters: ProductFilters | None) -> Filter | None:
    if filters is None:
        return None
    conditions = []
    if filters.min_price is not None or filters.max_price is not None:
        conditions.append(FieldCondition(key="price", range=Range(gte=filters.min_price, lte=filters.max_price)))
    for key, value in (("stock", filters.min_stock), ("rating", filters.min_rating)):
        if value is not None:
            conditions.append(FieldCondition(key=key, range=Range(gte=value)))
    if filters.category is not None:
        conditions.append(FieldCondition(key="category", match=MatchValue(value=filters.category)))
    if filters.brand is not None:
        # brand_key ignores case; catalogs without it match the exact name.
        conditions.append(Filter(should=[
            FieldCondition(key="brand", match=MatchValue(value=filters.brand)),
            FieldCondition(key="brand_key", match=MatchValue(value=brand_key(filters.brand))),
        ]))
    return Filter(must=conditions) if conditions else None


class ProductSearchService:
    _verified: frozenset[str] = frozenset()

    def __init__(self) -> None:
        self.client = AsyncQdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
            grpc_port=settings.QDRANT_GRPC_PORT,
            prefer_grpc=True,
            timeout=settings.QDRANT_TIMEOUT_SECONDS,
        )
        self.embedder = ProductEmbedder()

    async def close(self) -> None:
        await self.client.close()

    async def available_catalogs(self) -> list[dict]:
        """Catalogs whose collection exists, with the one served by default."""
        try:
            response = await asyncio.wait_for(self.client.get_collections(), settings.SEARCH_TIMEOUT_SECONDS)
        except Exception as exc:
            raise DependencyUnavailable("Product search service") from exc
        loaded = {collection.name for collection in response.collections}
        return [
            {"name": name, "is_default": collection == settings.COLLECTION_NAME}
            for name, collection in CATALOGS.items() if collection in loaded
        ]

    async def _verify_schema(self, collection: str | None = None) -> None:
        """Checked once per process and collection before its first query: an
        index without the IDF modifier answers normally but ranks incorrectly."""
        collection = collection or settings.COLLECTION_NAME
        if collection in self._verified:
            return
        try:
            info = await self.client.get_collection(collection)
        except Exception as exc:
            if not await self.client.collection_exists(collection):
                raise CatalogNotLoaded from exc
            raise
        require_compatible(collection, info)
        marker = (getattr(info.config, "metadata", None) or {}).get("ingestion")
        if isinstance(marker, dict) and (marker.get("scope") != "full" or marker.get("status") != "complete"):
            logger.warning(
                f"Collection '{collection}' does not hold a complete catalog "
                f"(dataset={marker.get('dataset')}, scope={marker.get('scope')}, status={marker.get('status')})."
            )
        self._verified = self._verified | {collection}

    # ── Vector Generation ─────────────────────────────────
    @traceable(name="query_embedding", run_type="chain")
    async def _vectorize_query(
        self, query: str
    ) -> tuple[list[float], dict]:
        dense_result, sparse_result = await asyncio.gather(
            asyncio.to_thread(self.embedder.embed_dense_query, query),
            asyncio.to_thread(self.embedder.embed_sparse_query, query),
        )
        return dense_result["vector"], {
            "indices": sparse_result["indices"],
            "values": sparse_result["values"],
        }

    # ── RRF Python Fallback ───────────────────────────────
    @traceable(name="rrf_fusion", run_type="tool")
    def _rrf_fusion(
        self,
        dense_hits: list[dict],
        sparse_hits: list[dict],
        limit: int,
    ) -> list[dict]:
        scores: dict[str | int, float] = {}
        payloads: dict[str | int, dict] = {}

        for rank, hit in enumerate(dense_hits):
            doc_id = hit["id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            payloads[doc_id] = hit["payload"]

        for rank, hit in enumerate(sparse_hits):
            doc_id = hit["id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            if doc_id not in payloads:
                payloads[doc_id] = hit["payload"]

        return rank_fused(
            [{"id": doc_id, "score": score, **payloads[doc_id]} for doc_id, score in scores.items()],
            limit,
        )

    # ── Native Qdrant RRF (single round trip, default fast path) ──
    @traceable(name="native_rrf_fusion", run_type="retriever")
    async def _native_fusion_search(
        self,
        dense_vector: list[float],
        sparse_vector: dict,
        limit: int,
        query_filter: Filter | None = None,
        collection: str | None = None,
    ) -> list[dict]:
        prefetch = [
            Prefetch(
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                limit=CANDIDATE_DEPTH,
                filter=query_filter,
            ),
            Prefetch(
                query=SparseVector(
                    indices=sparse_vector["indices"],
                    values=sparse_vector["values"],
                ),
                using=SPARSE_VECTOR_NAME,
                limit=CANDIDATE_DEPTH,
                filter=query_filter,
            ),
        ]

        results = await self.client.query_points(
            collection_name=collection or settings.COLLECTION_NAME,
            prefetch=prefetch,
            query=RrfQuery(rrf=Rrf(k=QDRANT_RRF_K)),
            # Fetch every fused candidate so that a tie at the cut-off is
            # resolved by rank_fused, not by Qdrant's unspecified tie order.
            limit=len(prefetch) * CANDIDATE_DEPTH,
            with_payload=True,
            query_filter=query_filter,
        )

        return rank_fused(
            [{"id": hit.id, "score": hit.score, **hit.payload} for hit in results.points],
            limit,
        )

    # ── Dense-only query (fallback path building block) ──────
    @traceable(name="dense_retrieval", run_type="retriever")
    async def _dense_query(
        self, dense_vector: list[float], limit: int, query_filter: Filter | None = None, collection: str | None = None,
    ) -> list[dict]:
        response = await self.client.query_points(
            collection_name=collection or settings.COLLECTION_NAME,
            query=dense_vector,
            using=DENSE_VECTOR_NAME,
            limit=limit,
            with_payload=True,
            query_filter=query_filter,
        )
        return [{"id": p.id, "score": p.score, "payload": p.payload} for p in response.points]

    # ── Sparse-only query (fallback path building block) ─────
    @traceable(name="sparse_retrieval", run_type="retriever")
    async def _sparse_query(
        self, sparse_vector: dict, limit: int, query_filter: Filter | None = None, collection: str | None = None,
    ) -> list[dict]:
        response = await self.client.query_points(
            collection_name=collection or settings.COLLECTION_NAME,
            query=SparseVector(
                indices=sparse_vector["indices"],
                values=sparse_vector["values"],
            ),
            using=SPARSE_VECTOR_NAME,
            limit=limit,
            with_payload=True,
            query_filter=query_filter,
        )
        return [{"id": p.id, "score": p.score, "payload": p.payload} for p in response.points]

    # ── Fallback: parallel dense + sparse, fused in Python ────
    # Only reached when the native single-round-trip fusion query fails
    # (e.g. older Qdrant version, config mismatch). As a side effect this
    # path is the one that gives full per-method attribution in traces —
    # the native path can't, since Qdrant's fused response doesn't expose
    # which prefetch branch contributed each hit.
    async def _fallback_fusion_search(
        self,
        dense_vector: list[float],
        sparse_vector: dict,
        limit: int,
        query_filter: Filter | None = None,
        collection: str | None = None,
    ) -> list[dict]:
        dense_hits, sparse_hits = await asyncio.gather(
            self._dense_query(dense_vector, CANDIDATE_DEPTH, query_filter, collection),
            self._sparse_query(sparse_vector, CANDIDATE_DEPTH, query_filter, collection),
        )
        return self._rrf_fusion(dense_hits, sparse_hits, limit)

    # ── Public Entry Point ────────────────────────────────
    @traceable(name="hybrid_retrieval", run_type="retriever")
    async def search(
        self, query: str, limit: int = 5, filters: ProductFilters | None = None, collection: str | None = None,
    ) -> list[dict]:
        try:
            return await asyncio.wait_for(
                self._search(query, limit, filters, collection), settings.SEARCH_TIMEOUT_SECONDS,
            )
        except IncompatibleCollectionError as exc:
            logger.error(str(exc))
            raise DependencyUnavailable("Product search service") from exc
        except CatalogNotLoaded:
            raise
        except Exception as exc:
            logger.warning("Product retrieval is unavailable.")
            raise DependencyUnavailable("Product search service") from exc

    async def _search(
        self, query: str, limit: int, filters: ProductFilters | None, collection: str | None,
    ) -> list[dict]:
        await self._verify_schema(collection)
        dense_vector, sparse_vector = await self._vectorize_query(query)
        query_filter = build_product_filter(filters)

        try:
            results = await self._native_fusion_search(
                dense_vector, sparse_vector, limit, query_filter, collection
            )
            logger.info(f"Native RRF fusion used for query: '{query}'")
        except Exception as e:
            logger.warning(f"Native fusion failed ({e}), falling back to Python RRF.")
            results = await self._fallback_fusion_search(
                dense_vector, sparse_vector, limit, query_filter, collection
            )

        return results
