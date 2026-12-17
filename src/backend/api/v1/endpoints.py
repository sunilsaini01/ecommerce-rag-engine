import time
from fastapi import APIRouter, Depends, Request
from loguru import logger

from src.backend.models.api_schemas import (
    SearchQueryRequest,
    ProductSearchResult,
    SearchResponseEnvelope,
    RetrievedProduct,
    TimingBreakdown,
    AskResponseEnvelope,
    ProductDetails,
    CatalogsResponse,
)
from src.backend.services.search import ProductSearchService
from src.backend.services.cache import CacheService
from src.backend.services.catalogs import collection_for
from src.backend.services.llm import LLMService, NO_MATCH_MESSAGE
from src.backend.services.price_query import add_price_limits
from src.backend.services.rag_pipeline import run_rag_pipeline
from src.backend.api.security import verify_api_key, enforce_rate_limit
from src.backend.observability.tracing import langsmith_extra
from src.backend.services.errors import DependencyUnavailable

router = APIRouter()


# ── Dependency Injection ──────────────────────────────────
def get_search_service(request: Request) -> ProductSearchService:
    return request.app.state.search_service


def get_cache_service(request: Request) -> CacheService:
    return request.app.state.cache_service


def get_llm_service(request: Request) -> LLMService:
    return request.app.state.llm_service


# ── /catalogs Endpoint ────────────────────────────────────
@router.get("/catalogs", response_model=CatalogsResponse, dependencies=[Depends(verify_api_key)])
async def list_catalogs(service: ProductSearchService = Depends(get_search_service)) -> CatalogsResponse:
    return CatalogsResponse(catalogs=await service.available_catalogs())


# ── /search Endpoint ──────────────────────────────────────
@router.post(
    "/search",
    response_model=SearchResponseEnvelope,
    dependencies=[Depends(verify_api_key)],
)
async def search_products(
    request: SearchQueryRequest,
    service: ProductSearchService = Depends(get_search_service),
) -> SearchResponseEnvelope:
    start = time.perf_counter()
    collection = collection_for(request.catalog)
    filters = add_price_limits(request.q, request.filters, collection)

    raw_results = await service.search(
        query=request.q,
        limit=request.limit,
        filters=filters,
        collection=collection,
        langsmith_extra=langsmith_extra(
            tags=["endpoint:search"],
            endpoint="/api/v1/search",
            top_k=request.limit,
        ),
    )

    latency_ms = (time.perf_counter() - start) * 1000

    results = [
        ProductSearchResult(
            id=r["id"],
            title=r.get("title", ""),
            description=r.get("description", ""),
            price=r.get("price", 0.0),
            category=r.get("category", ""),
            score=r["score"],
            **ProductDetails.model_validate(r).model_dump(),
        )
        for r in raw_results
    ]

    return SearchResponseEnvelope(
        results=results,
        latency_ms=round(latency_ms, 2),
        applied_filters=filters,
    )


# ── /ask Endpoint ─────────────────────────────────────────
@router.post(
    "/ask",
    response_model=AskResponseEnvelope,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
async def ask_products(
    request: SearchQueryRequest,
    http_request: Request,
    search_service: ProductSearchService = Depends(get_search_service),
    cache_service: CacheService = Depends(get_cache_service),
    llm_service: LLMService = Depends(get_llm_service),
) -> AskResponseEnvelope:
    collection = collection_for(request.catalog)
    filters = add_price_limits(request.q, request.filters, collection)
    result = await run_rag_pipeline(
        query=request.q,
        limit=request.limit,
        search_service=search_service,
        cache_service=cache_service,
        llm_service=llm_service,
        filters=filters,
        collection=collection,
        langsmith_extra=langsmith_extra(
            tags=["endpoint:ask"],
            endpoint="/api/v1/ask",
            top_k=request.limit,
        ),
    )

    if result["source"] == "llm_error":
        raise DependencyUnavailable("Answer generation service")

    return AskResponseEnvelope(
        answer=result["answer"],
        source=result["source"],
        retrieved_products=[RetrievedProduct(**p) for p in result["retrieved_products"]],
        timing=TimingBreakdown(**result["timing"]),
        applied_filters=filters,
    )
