import hashlib
from types import SimpleNamespace

import numpy as np

from config.settings import settings
from src.ingestion.collection import dense_vectors_config, sparse_vectors_config
from src.ingestion.pipeline import Target


def collection_info(vectors=None, sparse_vectors=None):
    """Minimal stand-in for Qdrant's CollectionInfo; compatible by default."""
    params = SimpleNamespace(
        vectors=dense_vectors_config() if vectors is None else vectors,
        sparse_vectors=sparse_vectors_config() if sparse_vectors is None else sparse_vectors,
    )
    return SimpleNamespace(config=SimpleNamespace(params=params))


def sample_target(collection=None):
    return Target(
        collection=collection or settings.COLLECTION_NAME, dataset="sample", scope="full", revision=None, config_hash="x",
    )


class FakeEmbedder:
    """Deterministic, text-dependent vectors without any model download."""

    texts: list[str] = []  # every text whose dense vector was computed

    def embed_dense_documents(self, texts):
        FakeEmbedder.texts += texts
        vectors = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
            vector = np.random.default_rng(seed).normal(size=384)
            vectors.append(vector / np.linalg.norm(vector))
        return vectors

    def embed_sparse_documents(self, texts):
        return [{"indices": sorted({len(w) for w in text.split()}), "values": [1.5] * len({len(w) for w in text.split()})}
                for text in texts]


def wands_row(**overrides):
    """One product.csv row in the formats the real file uses."""
    values = {
        "product_id": "0",
        "product_name": "solid wood platform bed",
        "product_class": "Beds|Kids Beds",
        "category hierarchy": "Furniture / Bedroom Furniture / Beds & Headboards / Beds",
        "product_description": "good , deep sleep",
        "product_features": (
            "overallwidth-sidetoside:64.7|dsprimaryproductstyle : modern|woodspecies : rubberwood|"
            "woodspecies : acacia|color : caramel|color : chocolate| : yes|cabinets : no|"
            "warrantylength:1 year|piecesincluded : |compatible : size 4:3 screens| stray fragment"
        ),
        "rating_count": "15.0",
        "average_rating": "4.5",
        "review_count": "12.0",
    }
    return {**values, **overrides}
