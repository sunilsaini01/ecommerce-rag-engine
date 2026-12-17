from fastembed import TextEmbedding, SparseTextEmbedding
from typing import Any

from src.backend.observability.tracing import traceable


DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL_NAME = "Qdrant/bm25"
DENSE_BATCH_SIZE = 32  # affects speed and memory only, not the vectors


class ProductEmbedder:
    def __init__(self) -> None:
        self.dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)
        self.sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)

    # ── Batch paths used by offline ingestion ──
    # Intentionally untraced: ingestion is a bulk offline job, not a live
    # RAG request.
    def embed_dense_documents(self, texts: list[str]) -> list[Any]:
        return list(self.dense_model.embed(texts, batch_size=DENSE_BATCH_SIZE))

    def embed_sparse_documents(self, texts: list[str]) -> list[dict[str, Any]]:
        return [
            {"indices": s.indices.tolist(), "values": s.values.tolist()}
            for s in self.sparse_model.embed(texts)
        ]

    def embed_text_chunks(self, texts: list[str]) -> tuple[list[Any], list[dict[str, Any]]]:
        return self.embed_dense_documents(texts), self.embed_sparse_documents(texts)

    # ── Single-query path used by the online search pipeline ──
    # Split into two functions (rather than reusing embed_text_chunks) so
    # each half of query embedding gets its own LangSmith span — answers
    # "how long did dense vs. sparse embedding take" independently.
    @traceable(name="dense_embedding", run_type="tool")
    def embed_dense_query(self, text: str) -> dict[str, Any]:
        vector = next(iter(self.dense_model.query_embed(text))).tolist()
        return {"dim": len(vector), "vector": vector}

    @traceable(name="sparse_embedding", run_type="tool")
    def embed_sparse_query(self, text: str) -> dict[str, Any]:
        # BM25 is asymmetric: documents carry saturated term frequencies
        # (`embed`), queries carry a weight of 1 per unique term
        # (`query_embed`). Encoding a query with `embed` would weight terms
        # by query length and repetition.
        result = next(iter(self.sparse_model.query_embed(text)))
        return {
            "indices": result.indices.tolist(),
            "values": [float(value) for value in result.values],
            "nnz": len(result.indices),
        }