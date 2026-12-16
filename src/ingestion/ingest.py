import argparse
import json
import uuid
from pathlib import Path
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Modifier,
    PointStruct,
    SparseVector,
    SparseVectorParams,
)

from config.settings import settings
from src.ingestion.schemas import ProductRecord, IngestionReport, validate_catalog
from src.ingestion.embedder import ProductEmbedder
from src.ingestion.collection import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    IncompatibleCollectionError,
    dense_vectors_config,
    require_compatible,
    schema_problems,
    sparse_vectors_config,
)

# ── Constants ────────────────────────────────────────────
DEFAULT_DATA_PATH = Path("data/raw/sample_products.json")
REPORTS_DIR = Path("data/reports")
BATCH_SIZE = 64
MAX_NUMERIC_POINT_ID = 2**64 - 1


# ── Qdrant Setup ─────────────────────────────────────────
def get_client() -> QdrantClient:
    return QdrantClient(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT,
        grpc_port=settings.QDRANT_GRPC_PORT,
        prefer_grpc=True,
    )


def ensure_collection(client: QdrantClient, recreate: bool = False) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if settings.COLLECTION_NAME in existing:
        if not recreate:
            # Never rebuild or delete silently: refuse to write to a
            # collection that search cannot use correctly.
            require_compatible(settings.COLLECTION_NAME, client.get_collection(settings.COLLECTION_NAME))
            logger.info(f"Collection '{settings.COLLECTION_NAME}' already exists.")
            return
        logger.warning(f"Recreating collection '{settings.COLLECTION_NAME}' (--recreate).")
        client.delete_collection(settings.COLLECTION_NAME)

    client.create_collection(
        collection_name=settings.COLLECTION_NAME,
        vectors_config=dense_vectors_config(),
        sparse_vectors_config=sparse_vectors_config(),
    )
    logger.info(f"Collection '{settings.COLLECTION_NAME}' created.")


def enable_idf(client: QdrantClient) -> None:
    """Explicit, non-destructive migration for collections created before the
    IDF modifier was configured. Stored document vectors are already correct
    BM25 term frequencies, so only the collection setting changes."""
    info = client.get_collection(settings.COLLECTION_NAME)
    other_problems = [p for p in schema_problems(info) if "IDF" not in p]
    if other_problems:
        raise IncompatibleCollectionError(settings.COLLECTION_NAME, other_problems)
    client.update_collection(
        collection_name=settings.COLLECTION_NAME,
        sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)},
    )
    require_compatible(settings.COLLECTION_NAME, client.get_collection(settings.COLLECTION_NAME))
    logger.info(f"IDF modifier enabled on collection '{settings.COLLECTION_NAME}'; no points were changed.")


# ── Point ID Resolution ────────────────────────────────────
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


# ── Batch Processing ──────────────────────────────────────
def build_points(
    records: list[ProductRecord],
    dense_vectors: list,
    sparse_vectors: list[dict],
) -> list[PointStruct]:
    points = []
    for record, dense, sparse in zip(records, dense_vectors, sparse_vectors):
        point = PointStruct(
            id=resolve_point_id(record.id),
            vector={
                DENSE_VECTOR_NAME: dense.tolist(),
                SPARSE_VECTOR_NAME: SparseVector(
                    indices=sparse["indices"],
                    values=sparse["values"],
                ),
            },
            payload=record.to_payload(),
        )
        points.append(point)
    return points


# ── Quality Report ─────────────────────────────────────────
def print_report(report: IngestionReport) -> None:
    print("\n" + "=" * 70)
    print(f"{'INGESTION QUALITY REPORT':^70}")
    print("=" * 70)
    print(f"  Source file          : {report.source_file}")
    print(f"  Total records        : {report.total_records}")
    print(f"  Valid records        : {report.valid_records}")
    print(f"  Invalid records      : {report.invalid_records}")
    print(f"  Duplicate IDs        : {len(report.duplicate_ids)} {report.duplicate_ids[:10]}")
    print(f"  Unknown categories   : {report.unknown_categories or 'none'}")
    print("  Categories:")
    for category, count in sorted(report.categories.items(), key=lambda kv: -kv[1]):
        print(f"    - {category:<20} {count}")
    print("  Missing optional fields (count of records without a value):")
    for field, count in report.missing_optional_fields.items():
        print(f"    - {field:<20} {count}/{report.total_records}")
    if report.errors:
        print(f"  First {min(5, len(report.errors))} validation errors:")
        for err in report.errors[:5]:
            print(f"    - index={err['index']} id={err['id']} -> {err['errors']}")
    print("=" * 70)


def write_report(report: IngestionReport, catalog_version: str) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"ingestion_report_{catalog_version}.json"
    out_path.write_text(json.dumps(report.model_dump(), indent=2))
    logger.info(f"Ingestion report written to {out_path}")
    return out_path


# ── Strict validation for fixed-size benchmark catalogs ────
class CatalogSizeError(RuntimeError):
    pass


def require_catalog_size(expected: int, records: list[ProductRecord], report: IngestionReport) -> None:
    """Checks everything knowable before Qdrant is touched, so a bad benchmark
    catalog can't cause --recreate to drop a good collection."""
    counts = {
        "source records": report.total_records,
        "valid records": report.valid_records,
        "unique point IDs": len({resolve_point_id(r.id) for r in records}),
    }
    wrong = [f"{name}: {count}" for name, count in counts.items() if count != expected]
    if wrong:
        raise CatalogSizeError(f"Expected exactly {expected} products, but got {', '.join(wrong)}.")


def require_indexed_count(client: QdrantClient, expected: int) -> None:
    indexed = client.count(collection_name=settings.COLLECTION_NAME, exact=True).count
    if indexed != expected:
        raise CatalogSizeError(
            f"Expected exactly {expected} indexed products in '{settings.COLLECTION_NAME}', but found {indexed}. "
            "The collection may hold products from another catalog: ingest into a new COLLECTION_NAME, "
            "or use --recreate if this one can be replaced."
        )
    logger.info(f"Indexed product count verified: {indexed}.")


# ── Entry Point ───────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and ingest a product catalog into Qdrant.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH, help="Path to the catalog JSON file.")
    parser.add_argument("--catalog-version", type=str, default=settings.CATALOG_VERSION, help="Label used for the report filename and logs.")
    parser.add_argument("--expect-count", type=int, default=None, help="Strict mode for benchmark catalogs: fail unless the source, valid, unique point-ID and final indexed counts all equal this number. Without it, invalid records are skipped and reported.")
    parser.add_argument("--validate-only", action="store_true", help="Run validation and print/write the report without touching Qdrant.")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate the Qdrant collection before ingesting (use when switching catalogs).")
    parser.add_argument("--enable-idf", action="store_true", help="Add the BM25 IDF modifier to the existing collection in place, then exit. Does not ingest or delete anything.")
    args = parser.parse_args()

    if args.enable_idf:
        try:
            enable_idf(get_client())
        except IncompatibleCollectionError as exc:
            logger.error(str(exc))
            raise SystemExit(1) from exc
        return

    logger.info(f"Starting ingestion pipeline for {args.data_path} (catalog_version={args.catalog_version}).")

    with open(args.data_path, "r", encoding="utf-8") as f:
        raw_records: list[dict] = json.load(f)
    logger.info(f"Loaded {len(raw_records)} raw records.")

    valid_records, report = validate_catalog(raw_records, source_file=str(args.data_path))
    print_report(report)
    write_report(report, args.catalog_version)

    if not report.is_ingestible():
        logger.error("Catalog failed ingestibility checks (no valid records, or duplicate IDs present). Aborting.")
        raise SystemExit(1)

    if args.expect_count is not None:
        try:
            require_catalog_size(args.expect_count, valid_records, report)
        except CatalogSizeError as exc:
            logger.error(str(exc))
            raise SystemExit(1) from exc

    if args.validate_only:
        logger.info("Validate-only mode — skipping Qdrant ingestion.")
        return

    embedder = ProductEmbedder()
    client = get_client()
    try:
        ensure_collection(client, recreate=args.recreate)
    except IncompatibleCollectionError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    for batch_start in range(0, len(valid_records), BATCH_SIZE):
        batch = valid_records[batch_start: batch_start + BATCH_SIZE]
        logger.info(f"Processing batch {batch_start} → {batch_start + len(batch)}")

        texts = [r.get_text_payload() for r in batch]
        dense_vectors, sparse_vectors = embedder.embed_text_chunks(texts)

        points = build_points(batch, dense_vectors, sparse_vectors)

        client.upsert(
            collection_name=settings.COLLECTION_NAME,
            points=points,
        )
        logger.info(f"Uploaded {len(points)} points to Qdrant.")

    if args.expect_count is not None:
        try:
            require_indexed_count(client, args.expect_count)
        except CatalogSizeError as exc:
            logger.error(str(exc))
            raise SystemExit(1) from exc

    logger.info("Ingestion pipeline complete.")
    logger.warning(
        f"Cached answers are keyed by CATALOG_VERSION (currently '{settings.CATALOG_VERSION}' here). "
        "If catalog content changed, set a new CATALOG_VERSION and restart the backend; "
        "otherwise answers about the old content can be served until their TTL expires."
    )


if __name__ == "__main__":
    main()
