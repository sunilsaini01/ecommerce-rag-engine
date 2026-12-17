"""Local SQLite cache of document embeddings, so an interrupted or repeated
ingestion only embeds text it has not seen. Unrelated to the Redis answer cache.

Entries are keyed by vector kind, model identity and the SHA-256 of the exact
embedded text. Dense and sparse vectors are independent entries: changing one
model keeps the other's. Sparse vectors are FastEmbed's raw term frequencies;
IDF depends on the collection and is applied by Qdrant at query time.
"""

import hashlib
import json
import sqlite3
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

DEFAULT_CACHE_PATH = Path("data/cache/embeddings.sqlite3")
CHECKSUM_BYTES = 16
NORM_TOLERANCE = 1e-3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    kind TEXT NOT NULL,
    identity TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    checksum BLOB NOT NULL,
    data BLOB NOT NULL,
    PRIMARY KEY (kind, identity, text_hash)
)
"""


def identity_hash(identity: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


# ── Serialization ──────────────────────────────────────────
# float32 is what Qdrant stores. Computed vectors go through the same round
# trip as cached ones, so both produce identical points.
def encode_dense(vector: Any) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def decode_dense(data: bytes, size: int) -> np.ndarray:
    vector = np.frombuffer(data, dtype="<f4")
    if vector.size != size or not np.isfinite(vector).all():
        raise ValueError("wrong dimension or non-finite values")
    if abs(float(np.linalg.norm(vector)) - 1) > NORM_TOLERANCE:
        raise ValueError("not a unit vector")
    return vector


def encode_sparse(vector: dict[str, Any]) -> bytes:
    if len(vector["indices"]) != len(vector["values"]):
        raise ValueError("indices and values differ in length")
    return np.asarray(vector["indices"], dtype="<u4").tobytes() + np.asarray(vector["values"], dtype="<f4").tobytes()


def decode_sparse(data: bytes) -> dict[str, Any]:
    if len(data) % 8:
        raise ValueError("truncated")
    half = len(data) // 2
    indices, values = np.frombuffer(data[:half], dtype="<u4"), np.frombuffer(data[half:], dtype="<f4")
    if np.unique(indices).size != indices.size or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("invalid term frequencies")
    return {"indices": indices.tolist(), "values": values.tolist()}


# ── Store ──────────────────────────────────────────────────
class EmbeddingCache:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.connection = self._open()
        except sqlite3.OperationalError:
            raise  # locked, unwritable, ...: the file itself may be fine
        except sqlite3.DatabaseError as exc:
            # Never delete it: set it aside and start over.
            backup = path.with_name(f"{path.name}.corrupt-{time.time_ns()}")
            path.rename(backup)
            logger.warning(f"Embedding cache is not a valid database ({exc}); moved to {backup} and starting empty.")
            self.connection = self._open()

    def _open(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(_SCHEMA)
            connection.commit()
        except sqlite3.DatabaseError:
            connection.close()
            raise
        return connection

    def get(self, kind: str, identity: str, text_hashes: list[str]) -> dict[str, tuple[bytes, bytes]]:
        found = {}
        for start in range(0, len(text_hashes), 500):
            chunk = text_hashes[start:start + 500]
            found.update({
                text_hash: (checksum, data) for text_hash, checksum, data in self.connection.execute(
                    "SELECT text_hash, checksum, data FROM embeddings WHERE kind = ? AND identity = ? "
                    f"AND text_hash IN ({','.join('?' * len(chunk))})", (kind, identity, *chunk),
                )
            })
        return found

    def put(self, kind: str, identity: str, entries: dict[str, bytes]) -> None:
        with self.connection:  # one committed transaction per call
            self.connection.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?, ?)",
                [(kind, identity, text_hash, _checksum(data), data) for text_hash, data in entries.items()],
            )

    def close(self) -> None:
        self.connection.close()


def _checksum(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()[:CHECKSUM_BYTES]


# ── Cached embedding ───────────────────────────────────────
class CachedEmbedder:
    """Serves vectors from the cache and computes the rest. The model is only
    created when something has to be computed. `cache=None` disables caching,
    and so does a database error: the cache only saves time, so losing it must
    not stop an ingestion."""

    def __init__(self, create_embedder: Callable[[], Any], identities: dict[str, dict], dense_size: int,
                 cache: EmbeddingCache | None):
        self._create_embedder = create_embedder
        self._embedder = None
        self._identities = {kind: identity_hash(identity) for kind, identity in identities.items()}
        self._dense_size = dense_size
        self._cache = cache
        self.cache_error: str | None = None
        self.stats: dict[str, Counter] = {
            kind: Counter(hits=0, misses=0, corrupt=0, computed=0) for kind in ("dense", "sparse")
        }

    def embed(self, texts: list[str]) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
        return self._vectors("dense", texts), self._vectors("sparse", texts)

    def _stop_caching(self, exc: sqlite3.Error) -> None:
        self._cache = None
        self.cache_error = f"{type(exc).__name__}: {exc}"
        logger.warning(f"Embedding cache failed ({self.cache_error}); continuing this run without it.")

    def _stored(self, kind: str, identity: str, text_hashes: list[str]) -> dict[str, tuple[bytes, bytes]]:
        if not self._cache:
            return {}
        try:
            return self._cache.get(kind, identity, text_hashes)
        except sqlite3.Error as exc:
            self._stop_caching(exc)
            return {}

    def _store(self, kind: str, identity: str, entries: dict[str, bytes]) -> None:
        if not self._cache:
            return
        try:
            self._cache.put(kind, identity, entries)
        except sqlite3.Error as exc:
            self._stop_caching(exc)

    def _decode(self, kind: str, data: bytes) -> Any:
        return decode_dense(data, self._dense_size) if kind == "dense" else decode_sparse(data)

    def _compute(self, kind: str, texts: list[str]) -> list[bytes]:
        if self._embedder is None:
            self._embedder = self._create_embedder()
        if kind == "dense":
            return [encode_dense(v) for v in self._embedder.embed_dense_documents(texts)]
        return [encode_sparse(v) for v in self._embedder.embed_sparse_documents(texts)]

    def _vectors(self, kind: str, texts: list[str]) -> list[Any]:
        hashes = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
        identity, stats = self._identities[kind], self.stats[kind]
        vectors: dict[str, Any] = {}
        stored = self._stored(kind, identity, list(dict.fromkeys(hashes)))
        for text_hash, (checksum, data) in stored.items():
            try:
                if checksum != _checksum(data):
                    raise ValueError("checksum mismatch")
                vectors[text_hash] = self._decode(kind, data)
            except ValueError as exc:
                stats["corrupt"] += 1
                logger.warning(f"Recomputing a corrupt {kind} cache entry ({exc}).")
        stats["hits"] += sum(text_hash in vectors for text_hash in hashes)
        stats["misses"] += sum(text_hash not in vectors for text_hash in hashes)

        # Products with identical text are computed once.
        missing = {h: text for h, text in zip(hashes, texts) if h not in vectors}
        if missing:
            encoded = dict(zip(missing, self._compute(kind, list(missing.values())), strict=True))
            # Decoding validates fresh vectors by the same rules before they are stored.
            vectors.update({h: self._decode(kind, data) for h, data in encoded.items()})
            stats["computed"] += len(encoded)
            self._store(kind, identity, encoded)
        return [vectors[h] for h in hashes]
