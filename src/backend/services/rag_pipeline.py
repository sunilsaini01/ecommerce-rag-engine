"""Orchestrates the full /ask request: cache -> hybrid retrieval -> context
-> LLM generation -> cache write. Pulled out of the endpoint handler so it
can be a single `@traceable` root span ("rag_pipeline") with the endpoint,
model, cache-hit, and catalog metadata attached at the call site via
`langsmith_extra` — the shape described in README's LangSmith trace tree.

The endpoint (`src/backend/api/v1/endpoints.py`) stays a thin HTTP adapter:
it builds the response envelope from what this function returns.
"""

import time

from loguru import logger

from src.backend.services.search import ProductSearchService
from src.backend.services.cache import CacheService, encode_cached_response
from src.backend.services.llm import GenerationResult, LLMService, NO_MATCH_MESSAGE
from src.backend.services.context_builder import build_context, disclose_synthetic_prices
from src.backend.models.api_schemas import ProductDetails, ProductFilters
from src.backend.observability.tracing import traceable, only_fields


@traceable(
    name="rag_pipeline",
    run_type="chain",
    # search_service/cache_service/llm_service are live objects (one holds
    # the Groq client, which holds the real API key) — never let them near
    # the trace serializer. See tracing.only_fields.
    process_inputs=only_fields("query", "limit", "filters", "collection"),
)
async def run_rag_pipeline(
    query: str,
    limit: int,
    search_service: ProductSearchService,
    cache_service: CacheService,
    llm_service: LLMService,
    filters: ProductFilters | None = None,
    collection: str | None = None,
) -> dict:
    total_start = time.perf_counter()

    # Step 1: Cache check
    cache_start = time.perf_counter()
    options = {"filters": filters, "collection": collection}
    options = {name: value for name, value in options.items() if value is not None}
    cache_result = await cache_service.lookup(query, limit=limit, **options)
    cache_ms = (time.perf_counter() - cache_start) * 1000

    if cache_result["cache_hit"]:
        logger.info(f"[CACHE HIT] query='{query}'")
        total_ms = (time.perf_counter() - total_start) * 1000
        # lookup() only reports a hit for a complete, current-format entry.
        # Timings always describe this request, never the one that filled
        # the cache.
        return {
            "answer": cache_result["answer"],
            "source": "cache",
            "retrieved_products": cache_result["retrieved_products"],
            "timing": {
                "cache_lookup_ms": round(cache_ms, 2),
                "search_ms": 0.0,
                "llm_ms": 0.0,
                "total_ms": round(total_ms, 2),
            },
        }

    # Step 2: Hybrid search
    logger.info(f"[CACHE MISS] query='{query}' — running hybrid search.")
    search_start = time.perf_counter()
    raw_results = await search_service.search(query=query, limit=limit, **options)
    search_ms = (time.perf_counter() - search_start) * 1000

    if not raw_results:
        total_ms = (time.perf_counter() - total_start) * 1000
        return {
            "answer": NO_MATCH_MESSAGE,
            "source": "no_results",
            "retrieved_products": [],
            "timing": {
                "cache_lookup_ms": round(cache_ms, 2),
                "search_ms": round(search_ms, 2),
                "llm_ms": 0.0,
                "total_ms": round(total_ms, 2),
            },
        }

    # Step 3: Build context blob
    context_result = build_context(raw_results)
    context = context_result["context"]

    # Step 4: LLM generation
    llm_start = time.perf_counter()
    answer, generation_ok, complete = GenerationResult(
        *await llm_service.generate_answer(query=query, context=context)
    )
    llm_ms = (time.perf_counter() - llm_start) * 1000
    if generation_ok:
        answer = disclose_synthetic_prices(answer, raw_results)

    retrieved_products = [
        {
            "id": r["id"],
            "title": r.get("title", ""),
            "category": r.get("category", ""),
            "price": r.get("price", 0.0),
            "rrf_score": round(r["score"], 6),
            **ProductDetails.model_validate(r).model_dump(),
        }
        for r in raw_results
    ]

    # Step 5: Cache write — only complete answers, never a failure message or
    # a truncated generation. The model's own "no match" reply is a complete
    # answer to this query and context, so it is cached.
    # Caches the full envelope (answer + retrieved_products), not just the
    # answer text, so a cache hit can still report which products backed the
    # answer — needed both for the frontend diagnostics sidebar and for
    # evaluation runs (a cache hit must not silently zero out retrieval
    # metrics just because search was skipped).
    if generation_ok and complete:
        cache_payload = encode_cached_response(answer, retrieved_products)
        await cache_service.set(cache_result["cache_key"], cache_payload)
        logger.info(f"[CACHE SET] key={cache_result['cache_key']}")

    total_ms = (time.perf_counter() - total_start) * 1000

    return {
        "answer": answer,
        "source": "llm" if generation_ok else "llm_error",
        "retrieved_products": retrieved_products,
        "timing": {
            "cache_lookup_ms": round(cache_ms, 2),
            "search_ms": round(search_ms, 2),
            "llm_ms": round(llm_ms, 2),
            "total_ms": round(total_ms, 2),
        },
    }
