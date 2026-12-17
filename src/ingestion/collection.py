"""Qdrant collection schema shared by ingestion and online search.

Both sides must agree on vector names, dimensions and the sparse IDF
modifier. A mismatch does not necessarily raise in Qdrant — a missing IDF
modifier silently turns BM25 into plain term-frequency matching — so the
schema is checked explicitly instead of trusting that queries succeed.
"""

from typing import Any

from qdrant_client.models import (
    Distance,
    Modifier,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)

SAMPLE_COLLECTION = "ecommerce_products"
WANDS_COLLECTION = "ecommerce_wands"
ELECTRONICS_COLLECTION = "ecommerce_electronics"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DENSE_VECTOR_SIZE = 384  # BAAI/bge-small-en-v1.5

MIGRATION_HINT = (
    "The collection was NOT modified. If only the IDF modifier is missing, run "
    "`python -m src.ingestion.ingest --enable-idf` (in place, keeps all points). "
    "Otherwise ingest into a new collection by setting COLLECTION_NAME, then point "
    "the backend at it. See README 'Migrating an existing collection'."
)


class IncompatibleCollectionError(RuntimeError):
    def __init__(self, collection_name: str, problems: list[str]):
        self.problems = problems
        super().__init__(
            f"Qdrant collection '{collection_name}' has an incompatible schema: "
            f"{'; '.join(problems)}. {MIGRATION_HINT}"
        )


def dense_vectors_config() -> dict[str, VectorParams]:
    return {DENSE_VECTOR_NAME: VectorParams(size=DENSE_VECTOR_SIZE, distance=Distance.COSINE)}


def sparse_vectors_config() -> dict[str, SparseVectorParams]:
    # FastEmbed's Qdrant/bm25 emits only the term-frequency half of BM25 and
    # requires Qdrant to apply IDF at query time.
    return {
        SPARSE_VECTOR_NAME: SparseVectorParams(
            index=SparseIndexParams(on_disk=False), modifier=Modifier.IDF,
        )
    }


def schema_problems(collection_info: Any) -> list[str]:
    """Human-readable schema mismatches; empty when compatible."""
    params = collection_info.config.params
    problems = []

    vectors = params.vectors if isinstance(params.vectors, dict) else {}
    dense = vectors.get(DENSE_VECTOR_NAME)
    if dense is None:
        problems.append(f"missing named dense vector '{DENSE_VECTOR_NAME}'")
    else:
        if dense.size != DENSE_VECTOR_SIZE:
            problems.append(f"dense vector size is {dense.size}, expected {DENSE_VECTOR_SIZE}")
        if dense.distance != Distance.COSINE:
            problems.append(f"dense distance is {dense.distance}, expected {Distance.COSINE}")

    sparse = (params.sparse_vectors or {}).get(SPARSE_VECTOR_NAME)
    if sparse is None:
        problems.append(f"missing named sparse vector '{SPARSE_VECTOR_NAME}'")
    elif sparse.modifier != Modifier.IDF:
        problems.append(f"sparse vector '{SPARSE_VECTOR_NAME}' has no IDF modifier, which BM25 requires")
    return problems


def require_compatible(collection_name: str, collection_info: Any) -> None:
    problems = schema_problems(collection_info)
    if problems:
        raise IncompatibleCollectionError(collection_name, problems)
