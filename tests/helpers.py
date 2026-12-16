from types import SimpleNamespace

from src.ingestion.collection import dense_vectors_config, sparse_vectors_config


def collection_info(vectors=None, sparse_vectors=None):
    """Minimal stand-in for Qdrant's CollectionInfo; compatible by default."""
    params = SimpleNamespace(
        vectors=dense_vectors_config() if vectors is None else vectors,
        sparse_vectors=sparse_vectors_config() if sparse_vectors is None else sparse_vectors,
    )
    return SimpleNamespace(config=SimpleNamespace(params=params))
