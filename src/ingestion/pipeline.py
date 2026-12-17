"""Batch ingestion shared by every dataset: embed (through the cache), upsert
with bounded retries, verify, and record the outcome.

Each collection carries a marker in its Qdrant metadata naming the dataset,
scope and status it was loaded with. It is what keeps datasets from mixing and
a limited or interrupted load from passing for a complete catalog.
"""

import importlib.metadata
import itertools
import json
import os
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import grpc
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from src.ingestion.collection import (
    DENSE_VECTOR_SIZE,
    dense_vectors_config,
    require_compatible,
    sparse_vectors_config,
)
from src.ingestion.embedder import DENSE_MODEL_NAME, SPARSE_MODEL_NAME
from src.ingestion.embedding_cache import CachedEmbedder, identity_hash
from src.ingestion.points import build_points, resolve_point_id
from src.ingestion.schemas import ProductRecord

MARKER_KEY = "ingestion"
FULL, LIMITED = "full", "limited"
IN_PROGRESS, COMPLETE = "in_progress", "complete"
VERIFY_BATCH_SIZE = 1000

MAX_ATTEMPTS = 5
MAX_RETRY_DELAY_SECONDS = 16
RETRYABLE_GRPC_CODES = {
    grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.RESOURCE_EXHAUSTED, grpc.StatusCode.ABORTED,
}


def embedding_identities() -> dict[str, dict[str, Any]]:
    """Everything besides the text that determines a stored document vector."""
    fastembed_version = importlib.metadata.version("fastembed")
    return {
        "dense": {
            "model": DENSE_MODEL_NAME, "size": DENSE_VECTOR_SIZE, "encoding": "document",
            "fastembed": fastembed_version,
        },
        "sparse": {
            # FastEmbed defaults, which the query side uses too.
            "model": SPARSE_MODEL_NAME, "encoding": "document", "k": 1.2, "b": 0.75, "avg_len": 256.0,
            "language": "english", "fastembed": fastembed_version,
        },
    }


# ── Retries ────────────────────────────────────────────────
def is_retryable(exc: Exception) -> bool:
    """Only faults that can clear up by themselves. A rejected request (bad
    vector size, missing collection, ...) fails the same way every time."""
    if isinstance(exc, grpc.RpcError):
        return exc.code() in RETRYABLE_GRPC_CODES
    if isinstance(exc, UnexpectedResponse):
        return exc.status_code == 429 or (exc.status_code or 0) >= 500
    return isinstance(exc, (ResponseHandlingException, ResourceExhaustedResponse, ConnectionError, TimeoutError))


def with_retries(operation: Callable[[], Any], stats: Counter, description: str) -> Any:
    for attempt in itertools.count(1):
        try:
            return operation()
        except Exception as exc:
            if attempt == MAX_ATTEMPTS or not is_retryable(exc):
                stats["failed_operations"] += 1
                raise
            stats["retries"] += 1
            delay = min(2 ** (attempt - 1), MAX_RETRY_DELAY_SECONDS)
            logger.warning(f"{description} failed ({type(exc).__name__}); retry {attempt} of {MAX_ATTEMPTS - 1} in {delay}s.")
            time.sleep(delay)


# ── Collection marker ──────────────────────────────────────
class CollectionGuardError(RuntimeError):
    pass


def read_marker(info: Any) -> dict[str, Any] | None:
    metadata = getattr(info.config, "metadata", None) or {}
    marker = metadata.get(MARKER_KEY)
    return marker if isinstance(marker, dict) else None


@dataclass
class Target:
    """What an ingestion run is about to write, and where."""

    collection: str
    dataset: str
    scope: str
    revision: str | None
    config_hash: str

    def marker(self, status: str, points: int | None = None) -> dict[str, Any]:
        return {
            "dataset": self.dataset, "revision": self.revision, "scope": self.scope, "status": status,
            "config_hash": self.config_hash, "points": points,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }


def check_target(target: Target, marker: dict[str, Any] | None, points: int) -> None:
    """Refuse combinations that would leave a collection whose contents don't
    match its marker. `--rebuild` is the explicit way past most of these."""
    def refuse(reason: str) -> None:
        raise CollectionGuardError(
            f"Refusing to ingest {target.scope} '{target.dataset}' into '{target.collection}': {reason} "
            "Nothing was changed. Choose another --collection, or replace this one with --rebuild."
        )

    if points == 0 and marker is None:
        return
    if marker is None:
        # Sample collections predate markers; a full sample run may update them.
        if target.dataset != "sample" or target.scope == LIMITED:
            refuse(f"it already holds {points} points of unknown origin.")
        return
    if marker.get("dataset") != target.dataset:
        refuse(f"it holds the '{marker.get('dataset')}' dataset.")
    if target.scope == LIMITED and marker.get("scope") == FULL:
        refuse("it holds a full load, which a limited run must not relabel or partly overwrite.")
    if marker.get("revision") != target.revision:
        refuse(f"it holds revision {marker.get('revision')}, and products removed since then would remain.")
    if marker.get("config_hash") != target.config_hash:
        # A full run would replace every vector, but only if it finishes.
        refuse("it was built with a different configuration, and an interrupted run would leave the two mixed.")


@contextmanager
def collection_lock(collection: str, directory: Path) -> Iterator[None]:
    """Keep a second ingestion on this machine out of the same collection.

    An open SQLite transaction serves as the lock because the operating system
    releases it when the process ends, however it ends; the file itself stays.
    Runs on different machines are not coordinated."""
    directory.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^\w.-]", "_", collection)
    connection = sqlite3.connect(directory / f"{name}.lock", timeout=0, isolation_level=None)
    try:
        try:
            connection.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc):
                raise
            raise CollectionGuardError(
                f"Another ingestion into '{collection}' is already running. Nothing was changed."
            ) from exc
        yield
    finally:
        connection.close()


def prepare_collection(client: QdrantClient, target: Target, rebuild: bool, rebuild_any: bool = False) -> None:
    """Create or check the collection and mark it in progress. Only deletes
    when `rebuild` is set. A rebuild of another dataset's collection also needs
    `rebuild_any`, so that a COLLECTION_NAME left over in the environment can't
    cost an unrelated catalog."""
    name = target.collection
    if client.collection_exists(name):
        info = client.get_collection(name)
        marker, points = read_marker(info), client.count(name, exact=True).count
        if rebuild:
            if marker and marker.get("dataset") != target.dataset and not rebuild_any:
                raise CollectionGuardError(
                    f"Refusing to delete '{name}': it holds the '{marker.get('dataset')}' dataset, not "
                    f"'{target.dataset}'. Name it explicitly with --collection if that is intended."
                )
            logger.warning(f"Deleting collection '{name}' and its {points} points (--rebuild).")
            client.delete_collection(name)
        else:
            require_compatible(name, info)
            check_target(target, marker, points)
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=dense_vectors_config(),
            sparse_vectors_config=sparse_vectors_config(),
        )
        logger.info(f"Collection '{name}' created.")
    set_marker(client, target, IN_PROGRESS)


def create_payload_indexes(client: QdrantClient, collection: str, fields: dict[str, str]) -> None:
    """Without an index, Qdrant can miss matches of a narrow filter. Creating
    an index that already exists changes nothing."""
    for name, schema in fields.items():
        client.create_payload_index(collection, field_name=name, field_schema=schema, wait=True)


def set_marker(client: QdrantClient, target: Target, status: str, points: int | None = None) -> None:
    client.update_collection(target.collection, metadata={MARKER_KEY: target.marker(status, points)})
    stored = read_marker(client.get_collection(target.collection))
    if stored is None or stored.get("status") != status:
        message = "This Qdrant server does not store collection metadata (1.16 or later is needed)"
        if target.dataset != "sample":
            raise CollectionGuardError(f"{message}, so '{target.collection}' cannot be protected from mix-ups.")
        logger.warning(f"{message}; the collection will not record what it holds.")


# ── Ingestion ──────────────────────────────────────────────
@dataclass
class RunStats:
    selected: int = 0
    embedded: int = 0
    uploaded: int = 0
    verified: int = 0
    points_total: int | None = None
    points_not_in_run: int | None = None
    operations: Counter = field(default_factory=lambda: Counter(retries=0, failed_operations=0))


def batched(items: Iterable[Any], size: int) -> Iterator[list[Any]]:
    iterator = iter(items)
    while batch := list(itertools.islice(iterator, size)):
        yield batch


class IncompleteIngestionError(RuntimeError):
    pass


def ingest_records(client: QdrantClient, collection: str, records: Iterable[ProductRecord], embedder: CachedEmbedder,
                   batch_size: int, stats: RunStats, expected: int) -> None:
    """Each batch is embedded, committed to the cache, then upserted, so at
    most one batch of embedding work is lost when the run stops. Point IDs are
    derived from product IDs, which makes repeated upserts idempotent."""
    point_ids: list[int | str] = []
    started = last_log = time.perf_counter()
    for batch in batched(records, batch_size):
        stats.selected += len(batch)
        dense, sparse = embedder.embed([record.get_text_payload() for record in batch])
        stats.embedded += len(batch)
        points = build_points(batch, dense, sparse)
        with_retries(lambda: client.upsert(collection_name=collection, points=points, wait=True),
                     stats.operations, f"Upsert of {len(points)} points")
        stats.uploaded += len(points)
        point_ids += [point.id for point in points]
        if time.perf_counter() - last_log > 15 or stats.uploaded == expected:
            last_log = time.perf_counter()
            rate = stats.uploaded / (last_log - started)
            logger.info(f"{stats.uploaded}/{expected} products ingested ({rate:.1f}/s).")

    for ids in batched(point_ids, VERIFY_BATCH_SIZE):
        found = with_retries(
            lambda: client.retrieve(collection, ids=ids, with_payload=False, with_vectors=False),
            stats.operations, "Point verification",
        )
        stats.verified += len(found)
    stats.points_total = with_retries(
        lambda: client.count(collection, exact=True).count, stats.operations, "Point count",
    )
    stats.points_not_in_run = stats.points_total - stats.verified
    if not (expected == stats.uploaded == len(set(point_ids)) == stats.verified):
        raise IncompleteIngestionError(
            f"Expected {expected} products, uploaded {stats.uploaded}, unique point IDs "
            f"{len(set(point_ids))}, found in Qdrant {stats.verified}."
        )


# ── Report ─────────────────────────────────────────────────
def write_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def target_config_hash(text_config: dict[str, Any], price_config: dict[str, Any]) -> str:
    return identity_hash({"embedding": embedding_identities(), "text": text_config, "price": price_config})[:16]
