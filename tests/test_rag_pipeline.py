"""Tests for run_rag_pipeline's cache-hit/miss/no-results branches — in
particular, that a cache HIT still returns the original retrieved_products
(a real bug found during this evolution: caching only the answer text made
retrieval metrics silently collapse to zero on any cache-warm evaluation
run — see src/backend/services/rag_pipeline.py)."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from fakeredis import aioredis as fake_aioredis

from src.backend.services.cache import CacheService
from src.backend.services.context_builder import SYNTHETIC_PRICE_ANSWER_NOTE
from src.backend.services.llm import NO_MATCH_MESSAGE
from src.backend.services.rag_pipeline import run_rag_pipeline


def _mock_services(cache_hit: bool, cached_payload: dict | None = None, search_results=None, llm_result=("An answer.", True)):
    search_service = AsyncMock()
    search_service.search.return_value = search_results if search_results is not None else [
        {"id": "1", "title": "Widget", "category": "Electronics", "price": 9.99, "score": 0.9}
    ]

    cache_service = AsyncMock()
    cache_service.lookup.return_value = {
        "cache_key": "rag:cache:v:v:v:hash",
        "cache_hit": cache_hit,
        "answer": cached_payload["answer"] if cache_hit else None,
        "retrieved_products": cached_payload["retrieved_products"] if cache_hit else [],
    }

    llm_service = AsyncMock()
    llm_service.generate_answer.return_value = llm_result

    return search_service, cache_service, llm_service


@pytest.fixture
async def real_cache():
    service = CacheService.__new__(CacheService)
    service.client = fake_aioredis.FakeRedis(decode_responses=True)
    yield service
    await service.close()


@pytest.mark.asyncio
class TestRagPipeline:
    @pytest.mark.parametrize("limits", [(3, 10), (10, 3)])
    async def test_different_limits_cache_separate_answers_and_products(self, limits):
        cache_service = CacheService.__new__(CacheService)
        cache_service.client = fake_aioredis.FakeRedis(decode_responses=True)
        search_service = AsyncMock()
        llm_service = AsyncMock()

        async def search(query, limit):
            return [
                {"id": str(i), "title": f"Widget {i}", "price": 9.99, "score": 0.9}
                for i in range(limit)
            ]

        search_service.search.side_effect = search
        llm_service.generate_answer.side_effect = [
            (f"Answer for {limit} products", True) for limit in limits
        ]
        try:
            for limit in limits:
                result = await run_rag_pipeline("widget", limit, search_service, cache_service, llm_service)
                assert result["source"] == "llm"
                assert len(result["retrieved_products"]) == limit
                assert result["answer"] == f"Answer for {limit} products"

            for limit in limits:
                result = await run_rag_pipeline("widget", limit, search_service, cache_service, llm_service)
                assert result["source"] == "cache"
                assert len(result["retrieved_products"]) == limit
                assert result["answer"] == f"Answer for {limit} products"

            assert search_service.search.await_count == 2
            assert llm_service.generate_answer.await_count == 2
        finally:
            await cache_service.close()

    async def test_cache_hit_returns_original_retrieved_products(self):
        cached_payload = {
            "answer": "The Widget costs $9.99.",
            "retrieved_products": [{"id": "1", "title": "Widget", "category": "Electronics", "price": 9.99, "rrf_score": 0.9}],
        }
        search_service, cache_service, llm_service = _mock_services(cache_hit=True, cached_payload=cached_payload)

        result = await run_rag_pipeline("widget", 5, search_service, cache_service, llm_service)

        assert result["source"] == "cache"
        assert result["answer"] == "The Widget costs $9.99."
        assert result["retrieved_products"] == cached_payload["retrieved_products"]
        search_service.search.assert_not_called()
        llm_service.generate_answer.assert_not_called()

    @pytest.mark.parametrize("legacy", ["a plain legacy answer", '{"answer": "old", "retrieved_products": []}'])
    async def test_legacy_entry_is_regenerated_and_overwritten(self, real_cache, legacy):
        search_service, _, llm_service = _mock_services(cache_hit=False)
        key = real_cache._generate_key("rag:cache", "widget", 5)
        await real_cache.set(key, legacy)

        first = await run_rag_pipeline("widget", 5, search_service, real_cache, llm_service)
        second = await run_rag_pipeline("widget", 5, search_service, real_cache, llm_service)

        assert (first["source"], first["answer"]) == ("llm", "An answer.")
        assert (second["source"], second["answer"]) == ("cache", "An answer.")
        assert [p["id"] for p in second["retrieved_products"]] == ["1"]

    async def test_cache_hit_reports_its_own_timing_and_no_llm_usage(self, real_cache):
        search_service, _, llm_service = _mock_services(cache_hit=False)

        async def slow_answer(**kwargs):
            await asyncio.sleep(0.2)
            return "An answer.", True

        llm_service.generate_answer.side_effect = slow_answer
        miss = await run_rag_pipeline("widget", 5, search_service, real_cache, llm_service)
        hit = await run_rag_pipeline("widget", 5, search_service, real_cache, llm_service)

        assert miss["source"] == "llm" and miss["timing"]["llm_ms"] >= 150
        assert hit["source"] == "cache"
        assert hit["timing"]["llm_ms"] == hit["timing"]["search_ms"] == 0.0
        assert 0 < hit["timing"]["total_ms"] < miss["timing"]["llm_ms"]
        assert hit["retrieved_products"] == miss["retrieved_products"]
        llm_service.generate_answer.assert_awaited_once()
        stored = json.loads(await real_cache.get(real_cache._generate_key("rag:cache", "widget", 5)))
        assert set(stored) == {"schema_version", "answer", "retrieved_products"}  # no usage, no timings

    async def test_truncated_generation_is_returned_but_not_cached(self, real_cache):
        search_service, _, llm_service = _mock_services(cache_hit=False, llm_result=("The Widget co", True, False))
        for _ in range(2):
            result = await run_rag_pipeline("widget", 5, search_service, real_cache, llm_service)
            assert (result["source"], result["answer"]) == ("llm", "The Widget co")
        assert llm_service.generate_answer.await_count == 2

    async def test_cache_miss_runs_full_pipeline_and_writes_envelope(self):
        search_service, cache_service, llm_service = _mock_services(cache_hit=False)

        result = await run_rag_pipeline("widget", 5, search_service, cache_service, llm_service)

        assert result["source"] == "llm"
        assert result["retrieved_products"][0]["id"] == "1"
        search_service.search.assert_called_once()
        llm_service.generate_answer.assert_called_once()
        cache_service.set.assert_called_once()
        written_key, written_value = cache_service.set.call_args[0]
        payload = json.loads(written_value)
        assert payload["answer"] == "An answer."
        assert payload["retrieved_products"][0]["id"] == "1"

    async def test_no_search_results_returns_no_results_without_calling_llm(self):
        search_service, cache_service, llm_service = _mock_services(cache_hit=False, search_results=[])

        result = await run_rag_pipeline("nonexistent product", 5, search_service, cache_service, llm_service)

        assert result["source"] == "no_results"
        llm_service.generate_answer.assert_not_called()
        cache_service.set.assert_not_called()

    async def test_failed_generation_not_cached(self):
        search_service, cache_service, llm_service = _mock_services(
            cache_hit=False, llm_result=("I was unable to process your request at this time. Please try again later.", False)
        )

        result = await run_rag_pipeline("widget", 5, search_service, cache_service, llm_service)

        assert result["source"] == "llm_error"
        cache_service.set.assert_not_called()

    @pytest.mark.parametrize("answer,synthetic,disclosed", [
        ("The lamp costs $956.99.", True, True),
        ("The lamp costs 956.99 dollars.", True, True),
        ("The lamp costs about 957 dollars.", True, True),
        ("It is priced at 957.", True, True),
        (NO_MATCH_MESSAGE, True, False),
        ("The lamp is 35 inches tall.", True, False),
        ("The lamp is made of brass.", True, False),
        ("The lamp costs $956.99.", False, False),
    ])
    async def test_generated_prices_are_disclosed_in_the_answer(self, real_cache, answer, synthetic, disclosed):
        product = {"id": "1", "title": "Lamp", "price": 956.99, "score": 0.9, "price_is_synthetic": synthetic}
        search_service, _, llm_service = _mock_services(
            cache_hit=False, search_results=[product], llm_result=(answer, True),
        )
        expected = f"{answer}\n\n{SYNTHETIC_PRICE_ANSWER_NOTE}" if disclosed else answer
        for source in ("llm", "cache"):
            result = await run_rag_pipeline("lamp", 5, search_service, real_cache, llm_service)
            assert (result["source"], result["answer"]) == (source, expected)
            assert result["retrieved_products"][0]["price_is_synthetic"] is synthetic
