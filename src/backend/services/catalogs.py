"""The catalogs a request can choose between. Each is one Qdrant collection;
a request that names none is served from COLLECTION_NAME."""

from config.settings import settings
from src.ingestion.collection import ELECTRONICS_COLLECTION, SAMPLE_COLLECTION, WANDS_COLLECTION

CATALOGS = {
    "sample": SAMPLE_COLLECTION,
    "furniture": WANDS_COLLECTION,
    "electronics": ELECTRONICS_COLLECTION,
}
# "under $25" in a question becomes a price filter only where prices are real.
# WANDS prices are random, and the sample catalog's benchmark was measured
# without this.
PRICE_AWARE_COLLECTIONS = {ELECTRONICS_COLLECTION}


def collection_for(catalog: str | None) -> str:
    return CATALOGS[catalog] if catalog else settings.COLLECTION_NAME
