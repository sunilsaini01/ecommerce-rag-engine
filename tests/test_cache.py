import json

import pytest
from fakeredis import aioredis as fake_aioredis

from src.backend.services.cache import CacheService, encode_cached_response

PRODUCT = {"id": "1", "title": "Widget", "category": "Electronics", "price": 9.99, "rrf_score": 0.03}


def _make_cache_service() -> CacheService:
    service = CacheService.__new__(CacheService)
    service.client = fake_aioredis.FakeRedis(decode_responses=True)
    return service


class TestCacheKeyVersioning:
    def test_key_changes_with_catalog_version(self, monkeypatch):
        from config.settings import settings

        service = _make_cache_service()
        monkeypatch.setattr(settings, "CATALOG_VERSION", "v1")
        key_v1 = service._generate_key("rag:cache", "hiking boots")
        monkeypatch.setattr(settings, "CATALOG_VERSION", "v2")
        key_v2 = service._generate_key("rag:cache", "hiking boots")
        assert key_v1 != key_v2

    def test_key_changes_with_prompt_version(self, monkeypatch):
        from config.settings import settings

        service = _make_cache_service()
        monkeypatch.setattr(settings, "PROMPT_VERSION", "p1")
        key_p1 = service._generate_key("rag:cache", "hiking boots")
        monkeypatch.setattr(settings, "PROMPT_VERSION", "p2")
        key_p2 = service._generate_key("rag:cache", "hiking boots")
        assert key_p1 != key_p2

    def test_query_normalization(self):
        service = _make_cache_service()
        assert service._generate_key("rag:cache", "Hiking Boots") == service._generate_key("rag:cache", "  hiking boots  ")

    @pytest.mark.parametrize("first,second", [
        ("charger under $25", "charger under $250"),
        ("charger under $25", "charger under 25"),
        ("boots rated -30", "boots rated 30"),
        ("2 tb ssd", "2tb ssd"),
        ("bag for laptop", "laptop for bag"),
        ("charger?", "charger"),
    ])
    def test_different_requests_are_not_merged(self, first, second):
        service = _make_cache_service()
        assert service._generate_key("rag:cache", first) != service._generate_key("rag:cache", second)

    @pytest.mark.parametrize("target,value", [
        ("config.settings.settings.CATALOG_VERSION", "changed"),
        ("config.settings.settings.COLLECTION_NAME", "changed"),
        ("config.settings.settings.PROMPT_VERSION", "changed"),
        ("config.settings.settings.MODEL_VERSION", "changed"),
        ("src.backend.services.llm.SYSTEM_PROMPT", "changed"),
        ("src.backend.services.llm.USER_PROMPT_TEMPLATE", "changed"),
        ("src.backend.services.llm.TEMPERATURE", 0.9),
        ("src.backend.services.llm.MAX_TOKENS", 1),
        ("src.backend.services.cache.CONTEXT_FORMAT_VERSION", "changed"),
        ("src.backend.services.search.RRF_K", 1),
        ("src.backend.services.search.CANDIDATE_DEPTH", 50),
    ])
    async def test_configuration_change_invalidates_cached_answer(self, monkeypatch, target, value):
        service = _make_cache_service()
        key = (await service.lookup("query"))["cache_key"]
        await service.set(key, encode_cached_response("answer", [PRODUCT]))
        assert (await service.lookup("query"))["cache_hit"] is True
        monkeypatch.setattr(target, value)
        assert (await service.lookup("query"))["cache_hit"] is False

    def test_key_changes_with_limit(self):
        service = _make_cache_service()
        assert service._generate_key("rag:cache", "hiking boots", 3) != service._generate_key("rag:cache", "hiking boots", 10)
        assert service._generate_key("rag:cache", "hiking boots") == service._generate_key("rag:cache", "hiking boots", 5)


@pytest.mark.asyncio
class TestCacheGetSet:
    async def test_old_key_without_limit_is_not_reused(self):
        service = _make_cache_service()
        key = service._generate_key("rag:cache", "test query", 5)
        old_key = key.replace(":limit:5:", ":")
        await service.set(old_key, encode_cached_response("old answer", [PRODUCT]))
        result = await service.lookup("test query", limit=5)
        assert result["cache_hit"] is False
        assert result["cache_key"] != old_key

    async def test_miss_then_hit(self):
        service = _make_cache_service()
        key = service._generate_key("rag:cache", "test query")
        assert await service.get(key) is None
        await service.set(key, json.dumps({"answer": "hello", "retrieved_products": []}))
        cached = await service.get(key)
        assert json.loads(cached)["answer"] == "hello"

    async def test_lookup_reports_hit_and_miss(self):
        service = _make_cache_service()
        result = await service.lookup("new query")
        assert result["cache_hit"] is False

        await service.set(result["cache_key"], encode_cached_response("cached answer", [PRODUCT]))
        result2 = await service.lookup("new query")
        assert result2["cache_hit"] is True
        assert result2["answer"] == "cached answer"
        assert result2["retrieved_products"][0]["id"] == "1"

    @pytest.mark.parametrize("value", [
        "a plain legacy answer",
        json.dumps({"answer": "unversioned envelope", "retrieved_products": [PRODUCT]}),
        json.dumps({"schema_version": 1, "answer": "older version", "retrieved_products": [PRODUCT]}),
        json.dumps({"schema_version": 2, "answer": "products lost", "retrieved_products": []}),
        json.dumps({"schema_version": 2, "answer": "", "retrieved_products": [PRODUCT]}),
        json.dumps({"schema_version": 2, "answer": "bad product", "retrieved_products": [{"id": "1"}]}),
        "null", "[]", "",
    ])
    async def test_incompatible_entry_is_a_miss(self, value):
        service = _make_cache_service()
        key = service._generate_key("rag:cache", "query")
        await service.set(key, value)
        result = await service.lookup("query")
        assert result["cache_hit"] is False
        assert result["answer"] is None and result["retrieved_products"] == []
        assert result["cache_key"] == key  # so the fresh answer overwrites it

    async def test_ttl_expiry(self):
        service = _make_cache_service()
        key = service._generate_key("rag:cache", "ttl query")
        await service.set(key, "value", ttl_seconds=1)
        assert await service.get(key) == "value"
        await service.client.pexpire(key, 1)  # force near-immediate expiry
        import asyncio
        await asyncio.sleep(0.05)
        assert await service.get(key) is None

    async def test_invalidate(self):
        service = _make_cache_service()
        key = service._generate_key("rag:cache", "to invalidate")
        await service.set(key, "value")
        await service.invalidate(key)
        assert await service.get(key) is None
