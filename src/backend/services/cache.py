import hashlib
import json
import asyncio
from typing import Literal

from loguru import logger
from pydantic import BaseModel, Field, ValidationError
import redis.asyncio as aioredis
from redis.exceptions import RedisError

from config.settings import settings
from src.backend.models.api_schemas import ProductFilters, RetrievedProduct
from src.backend.observability.tracing import traceable
from src.backend.services.context_builder import CONTEXT_FORMAT_VERSION, SYNTHETIC_PRICE_ANSWER_NOTE
from src.backend.services.llm import generation_config
from src.backend.services.search import retrieval_config

CACHE_SCHEMA_VERSION = 2


class CachedResponse(BaseModel):
    """Stored value. Deliberately has no timings or token usage: those belong
    to the request that generated the answer, not to a later cache hit."""

    schema_version: Literal[2]
    answer: str = Field(min_length=1)
    retrieved_products: list[RetrievedProduct] = Field(min_length=1)


def encode_cached_response(answer: str, retrieved_products: list[dict]) -> str:
    return json.dumps({
        "schema_version": CACHE_SCHEMA_VERSION,
        "answer": answer,
        "retrieved_products": retrieved_products,
    })


def config_fingerprint(collection: str | None = None) -> str:
    """Digest of everything besides the request itself that can change an
    answer: the operator-set versions, the collection, and the prompt,
    generation and retrieval settings defined in code."""
    identity = {
        "catalog_version": settings.CATALOG_VERSION,
        "collection": collection or settings.COLLECTION_NAME,
        "prompt_version": settings.PROMPT_VERSION,
        "model": settings.MODEL_VERSION,
        "context_format": CONTEXT_FORMAT_VERSION,
        "synthetic_price_note": SYNTHETIC_PRICE_ANSWER_NOTE,
        "generation": generation_config(),
        "retrieval": retrieval_config(),
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]


class CacheService:
    def __init__(self) -> None:
        self.client = aioredis.Redis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            decode_responses=True,
            socket_connect_timeout=settings.REDIS_TIMEOUT_SECONDS,
            socket_timeout=settings.REDIS_TIMEOUT_SECONDS,
        )
        logger.info(f"CacheService initialized at '{settings.REDIS_HOST}:{settings.REDIS_PORT}'")

    def _generate_key(
        self, prefix: str, query: str, limit: int = 5, filters: ProductFilters | None = None, collection: str | None = None,
    ) -> str:
        """Separate answers by configuration fingerprint, limit, canonical
        filters, and normalized query. Versions are repeated in clear text
        only to make keys readable in redis-cli. Empty filters and omitted
        filters are equivalent.

        Normalization is limited to case and surrounding whitespace: both
        embedding models are case-insensitive, so retrieval is identical.
        Punctuation, numbers and word order are significant."""
        normalized = query.lower().strip()
        hash_digest = hashlib.sha256(normalized.encode()).hexdigest()
        filter_data = filters.model_dump(exclude_none=True) if filters is not None else {}
        filter_digest = hashlib.sha256(json.dumps(filter_data, sort_keys=True).encode()).hexdigest()
        return (
            f"{prefix}:{settings.CATALOG_VERSION}:{settings.PROMPT_VERSION}:"
            f"{settings.MODEL_VERSION}:config:{config_fingerprint(collection)}:limit:{limit}:filters:{filter_digest}:{hash_digest}"
        )

    async def get(self, key: str) -> str | None:
        try:
            return await asyncio.wait_for(self.client.get(key), settings.REDIS_TIMEOUT_SECONDS)
        except (RedisError, TimeoutError, OSError, UnicodeDecodeError):
            logger.warning("Redis cache read unavailable; continuing without cached data.")
            return None

    async def set(self, key: str, value: str, ttl_seconds: int = 300) -> None:
        try:
            await asyncio.wait_for(self.client.set(key, value, ex=ttl_seconds), settings.REDIS_TIMEOUT_SECONDS)
        except (RedisError, TimeoutError, OSError):
            logger.warning("Redis cache write unavailable; returning the generated answer.")

    async def invalidate(self, key: str) -> None:
        await asyncio.wait_for(self.client.delete(key), settings.REDIS_TIMEOUT_SECONDS)
        logger.info(f"Cache invalidated for key: {key}")

    @traceable(name="cache_lookup", run_type="tool")
    async def lookup(
        self, query: str, limit: int = 5, filters: ProductFilters | None = None, collection: str | None = None,
    ) -> dict:
        """Traced cache-check used by the /ask pipeline. Returns the cache key
        (for the write-back) and whether it was a hit. An entry in an older or
        otherwise invalid format is a miss and gets overwritten."""
        key = self._generate_key("rag:cache", query, limit, filters, collection)
        value = await self.get(key)
        miss = {"cache_key": key, "cache_hit": False, "answer": None, "retrieved_products": []}
        if value is None:
            return miss
        try:
            cached = CachedResponse.model_validate_json(value)
        except ValidationError:
            logger.warning("Ignoring a cache entry with an incompatible format.")
            return miss
        return {
            "cache_key": key,
            "cache_hit": True,
            "answer": cached.answer,
            "retrieved_products": [product.model_dump() for product in cached.retrieved_products],
        }

    async def close(self) -> None:
        await self.client.aclose()
