"""Catalog record -> Qdrant point conversion."""

import uuid

from qdrant_client.models import PointStruct, SparseVector

from src.ingestion.collection import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME
from src.ingestion.schemas import ProductRecord

MAX_NUMERIC_POINT_ID = 2**64 - 1


# Qdrant point IDs must be an unsigned int or a UUID — arbitrary strings
# (e.g. a real SKU like "TSHIRT-BLK-M") are not accepted. Canonical decimal
# IDs ("101") map straight through; anything else gets a deterministic UUID5
# so the same product ID always resolves to the same point. Numeric-looking
# IDs that int() would alter ("001", non-ASCII digits) must take the UUID
# path: converting them would overwrite the product whose ID is "1". Integers
# beyond Qdrant's unsigned 64-bit range do too. The original catalog
# ID is kept in the payload (see build_points) and used as the canonical
# "id" everywhere downstream, so callers never see the UUID.
def resolve_point_id(product_id: str) -> int | str:
    if product_id.isascii() and product_id.isdigit():
        number = int(product_id)
        if str(number) == product_id and number <= MAX_NUMERIC_POINT_ID:
            return number
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, product_id))


def build_points(
    records: list[ProductRecord],
    dense_vectors: list,
    sparse_vectors: list[dict],
) -> list[PointStruct]:
    return [
        PointStruct(
            id=resolve_point_id(record.id),
            vector={
                DENSE_VECTOR_NAME: dense.tolist(),
                SPARSE_VECTOR_NAME: SparseVector(indices=sparse["indices"], values=sparse["values"]),
            },
            payload=record.to_payload(),
        )
        for record, dense, sparse in zip(records, dense_vectors, sparse_vectors, strict=True)
    ]
