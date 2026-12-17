"""Product ingestion command.

    python -m src.ingestion.ingest                          # sample catalog
    python -m src.ingestion.ingest --dataset wands          # full WANDS catalog
    python -m src.ingestion.ingest --dataset wands --limit 500
    python -m src.ingestion.ingest --dataset electronics    # Amazon electronics

Exit codes: 0 success, 1 failure, 130 interrupted (rerun to resume).
"""

import argparse
import contextlib
import hashlib
import itertools
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import Modifier, SparseVectorParams

from config.settings import settings
from src.ingestion import pipeline
from src.ingestion.schemas import ProductRecord, IngestionReport, SourceError, validate_catalog
from src.ingestion.embedder import ProductEmbedder
from src.ingestion.embedding_cache import DEFAULT_CACHE_PATH, CachedEmbedder, EmbeddingCache
from src.ingestion.collection import (
    DENSE_VECTOR_SIZE,
    ELECTRONICS_COLLECTION,
    SPARSE_VECTOR_NAME,
    WANDS_COLLECTION,
    IncompatibleCollectionError,
    require_compatible,
    schema_problems,
)
from src.ingestion.download_electronics import DEFAULT_DATA_DIR as DEFAULT_ELECTRONICS_DIR
from src.ingestion.download_wands import DEFAULT_DATA_DIR as DEFAULT_WANDS_DIR
from src.ingestion.electronics import ElectronicsSource
from src.ingestion.points import build_points, resolve_point_id  # noqa: F401  (re-exported)
from src.ingestion.wands import WandsSource

# ── Constants ────────────────────────────────────────────
DEFAULT_DATA_PATH = Path("data/raw/sample_products.json")
REPORTS_DIR = Path("data/reports")
BATCH_SIZE = 64
LIMITED_SUFFIX = "_limited"
QDRANT_TIMEOUT_SECONDS = 60
# Datasets read from a download directory: (source, default directory, collection).
DOWNLOADED = {
    "wands": (WandsSource, DEFAULT_WANDS_DIR, WANDS_COLLECTION),
    "electronics": (ElectronicsSource, DEFAULT_ELECTRONICS_DIR, ELECTRONICS_COLLECTION),
}
PAYLOAD_INDEXES = {"electronics": {"price": "float", "brand_key": "keyword"}}


# ── Qdrant Setup ─────────────────────────────────────────
def get_client() -> QdrantClient:
    return QdrantClient(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT,
        grpc_port=settings.QDRANT_GRPC_PORT,
        prefer_grpc=True,
        timeout=QDRANT_TIMEOUT_SECONDS,
    )


def enable_idf(client: QdrantClient, collection: str | None = None) -> None:
    """Explicit, non-destructive migration for collections created before the
    IDF modifier was configured. Stored document vectors are already correct
    BM25 term frequencies, so only the collection setting changes."""
    collection = collection or settings.COLLECTION_NAME
    info = client.get_collection(collection)
    other_problems = [p for p in schema_problems(info) if "IDF" not in p]
    if other_problems:
        raise IncompatibleCollectionError(collection, other_problems)
    client.update_collection(
        collection_name=collection,
        sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)},
    )
    require_compatible(collection, client.get_collection(collection))
    logger.info(f"IDF modifier enabled on collection '{collection}'; no points were changed.")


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


def require_indexed_count(client: QdrantClient, expected: int, collection: str | None = None) -> None:
    collection = collection or settings.COLLECTION_NAME
    indexed = client.count(collection_name=collection, exact=True).count
    if indexed != expected:
        raise CatalogSizeError(
            f"Expected exactly {expected} indexed products in '{collection}', but found {indexed}. "
            "The collection may hold products from another catalog: ingest into a new COLLECTION_NAME, "
            "or use --recreate if this one can be replaced."
        )
    logger.info(f"Indexed product count verified: {indexed}.")


# ── Sample catalog as a pipeline source ────────────────────
class SampleSource:
    dataset = "sample"
    # The sample catalog's text is ProductRecord.get_text_payload, unbounded.
    text_config: dict[str, Any] = {"version": "sample-text-v1", "max_chars": None}
    price_config: dict[str, Any] = {"synthetic": False}

    def __init__(self, path: Path, catalog_version: str, expect_count: int | None):
        content = path.read_bytes()  # hashed and parsed from the same bytes
        self.sha256 = hashlib.sha256(content).hexdigest()
        raw_records: list[dict] = json.loads(content.decode("utf-8"))
        logger.info(f"Loaded {len(raw_records)} raw records.")
        self.path = path
        self._records, self.report = validate_catalog(raw_records, source_file=str(path))
        print_report(self.report)
        write_report(self.report, catalog_version)
        if not self.report.is_ingestible():
            raise SourceError("Catalog failed ingestibility checks (no valid records, or duplicate IDs present). Aborting.")
        if expect_count is not None:
            require_catalog_size(expect_count, self._records, self.report)

    def provenance(self) -> dict[str, Any]:
        return {"dataset": "sample", "revision": None, "files": {self.path.name: {"sha256": self.sha256}}}

    def records(self):
        return iter(self._records)

    def validate(self) -> dict[str, Any]:
        duplicates = len(self.report.duplicate_ids)
        return {
            "counts": {
                "source": self.report.total_records, "valid": self.report.valid_records,
                "rejected": self.report.invalid_records, "duplicate": duplicates,
            },
            "missing_fields": self.report.missing_optional_fields,
            "categories": self.report.categories,
            "rejections": {"schema_validation": {
                "count": self.report.invalid_records,
                "examples": [{"index": e["index"], "id": e["id"], "detail": str(e["errors"])[:300]} for e in self.report.errors[:5]],
            }} if self.report.errors else {},
        }


# ── Entry Point ───────────────────────────────────────────
def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and ingest a product catalog into Qdrant.")
    parser.add_argument("--dataset", choices=["sample", *DOWNLOADED], default="sample")
    parser.add_argument("--data-path", type=Path, default=None, help=f"Sample dataset: catalog JSON file (default {DEFAULT_DATA_PATH}).")
    parser.add_argument("--data-dir", type=Path, default=None, help=f"Download directory of wands (default {DEFAULT_WANDS_DIR}) or electronics (default {DEFAULT_ELECTRONICS_DIR}).")
    parser.add_argument("--collection", default=None, help=f"Target collection. Default: COLLECTION_NAME for sample, '{WANDS_COLLECTION}' for wands, '{ELECTRONICS_COLLECTION}' for electronics; '{LIMITED_SUFFIX}' is appended when --limit is used.")
    parser.add_argument("--limit", type=positive_int, default=None, help="Ingest only the first N valid products, for debugging. Marked as limited in the collection and the report.")
    parser.add_argument("--batch-size", type=positive_int, default=BATCH_SIZE, help="Products embedded, cached and upserted per step.")
    parser.add_argument("--no-cache", action="store_true", help="Neither read nor write the local embedding cache.")
    parser.add_argument("--catalog-version", type=str, default=settings.CATALOG_VERSION, help="Sample dataset: label used for the quality report filename.")
    parser.add_argument("--expect-count", type=int, default=None, help="Sample dataset, strict mode for benchmark catalogs: fail unless the source, valid, unique point-ID and final indexed counts all equal this number. Without it, invalid records are skipped and reported.")
    parser.add_argument("--validate-only", action="store_true", help="Validate the whole source and write the report without embedding or touching Qdrant.")
    parser.add_argument("--rebuild", "--recreate", dest="rebuild", action="store_true", help="DESTRUCTIVE: delete the target collection and all its points, then ingest from scratch. The embedding cache is kept.")
    parser.add_argument("--enable-idf", action="store_true", help="Add the BM25 IDF modifier to the existing collection in place, then exit. Does not ingest or delete anything.")
    args = parser.parse_args()
    if args.dataset in DOWNLOADED and (args.data_path or args.expect_count is not None):
        parser.error("--data-path and --expect-count apply to the sample dataset; use --data-dir for the others")
    if args.dataset == "sample" and args.data_dir:
        parser.error("--data-dir does not apply to the sample dataset; use --data-path")
    if args.limit and args.expect_count is not None:
        parser.error("--limit and --expect-count contradict each other")
    return args


def target_collection(args: argparse.Namespace) -> str:
    if args.collection:
        return args.collection
    name = DOWNLOADED[args.dataset][2] if args.dataset in DOWNLOADED else settings.COLLECTION_NAME
    return name + LIMITED_SUFFIX if args.limit else name


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Runs the ingestion and returns its report, which is also written to disk
    whatever the outcome."""
    collection = target_collection(args)
    scope = pipeline.LIMITED if args.limit else pipeline.FULL
    started_at, start = datetime.now(timezone.utc), time.perf_counter()
    stats = pipeline.RunStats()
    embedder: CachedEmbedder | None = None
    report: dict[str, Any] = {
        "report_schema_version": 1, "status": "failed", "error": None, "full_catalog_indexed": False,
        "dataset": args.dataset, "scope": scope, "limit": args.limit, "started_at": started_at.isoformat(timespec="seconds"),
    }
    timings: dict[str, float] = {}
    ingest_start = None
    lock = contextlib.ExitStack()
    try:
        if args.dataset in DOWNLOADED:
            create_source, default_dir, _ = DOWNLOADED[args.dataset]
            source: Any = create_source(args.data_dir or default_dir)
        else:
            source = SampleSource(args.data_path or DEFAULT_DATA_PATH, args.catalog_version, args.expect_count)
        report["provenance"] = source.provenance()
        report["validation"] = source.validate()
        timings["validation_seconds"] = round(time.perf_counter() - start, 2)
        identities = pipeline.embedding_identities()
        report["configuration"] = {
            "embedding_models": identities, "embedding_text": source.text_config, "batch_size": args.batch_size,
            "embedding_cache": not args.no_cache,
        }
        report["price"] = source.price_config
        counts = report["validation"]["counts"]
        logger.info(f"Source validated: {counts}")
        if not counts["valid"]:
            raise SourceError("The source has no valid products.")
        if args.validate_only:
            report["status"] = "validated"
            return report

        expected = min(args.limit or counts["valid"], counts["valid"])
        client = get_client()
        target = pipeline.Target(
            collection=collection, dataset=args.dataset, scope=scope, revision=report["provenance"]["revision"],
            config_hash=pipeline.target_config_hash(source.text_config, source.price_config),
        )
        lock.enter_context(pipeline.collection_lock(collection, DEFAULT_CACHE_PATH.parent))
        pipeline.prepare_collection(client, target, args.rebuild, rebuild_any=bool(args.collection))
        cache = None if args.no_cache else EmbeddingCache(DEFAULT_CACHE_PATH)
        try:
            embedder = CachedEmbedder(ProductEmbedder, identities, DENSE_VECTOR_SIZE, cache)
            ingest_start = time.perf_counter()
            pipeline.ingest_records(
                client, collection, itertools.islice(source.records(), expected), embedder,
                args.batch_size, stats, expected,
            )
        finally:
            if cache:
                cache.close()
        if args.expect_count is not None:
            require_indexed_count(client, args.expect_count, collection)
        pipeline.with_retries(
            lambda: pipeline.create_payload_indexes(client, collection, PAYLOAD_INDEXES.get(args.dataset, {})),
            stats.operations, "Payload indexes",
        )
        pipeline.with_retries(
            lambda: pipeline.set_marker(client, target, pipeline.COMPLETE, stats.verified),
            stats.operations, "Completion marker",
        )
        if stats.points_not_in_run:
            logger.warning(
                f"'{collection}' also holds {stats.points_not_in_run} points that are not part of this run. "
                "Upserts never remove products; use --rebuild to drop them."
            )
        info = pipeline.with_retries(lambda: client.get_collection(collection), stats.operations, "Collection details")
        report["collection"] = {
            "marker": pipeline.read_marker(info), "qdrant_status": str(getattr(info.status, "value", info.status)),
            "dense": info.config.params.vectors["dense"].model_dump(mode="json", exclude_none=True),
            "sparse": info.config.params.sparse_vectors["sparse"].model_dump(mode="json", exclude_none=True),
        }
        report["status"] = "completed"
        report["full_catalog_indexed"] = scope == pipeline.FULL
        return report
    except KeyboardInterrupt:
        report["status"], report["error"] = "interrupted", "Interrupted; rerun the same command to resume."
        raise
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        raise
    finally:
        lock.close()
        if ingest_start is not None:
            seconds = time.perf_counter() - ingest_start
            timings["ingestion_seconds"] = round(seconds, 2)
            timings["products_per_second"] = round(stats.uploaded / seconds, 2) if seconds else 0.0
        timings["total_seconds"] = round(time.perf_counter() - start, 2)
        report["this_run"] = {
            "selected": stats.selected, "embedded": stats.embedded, "uploaded": stats.uploaded,
            "verified_in_qdrant": stats.verified, "upsert_retries": stats.operations["retries"],
            "failed_operations": stats.operations["failed_operations"],
        }
        report["embedding_cache"] = {kind: dict(c) for kind, c in embedder.stats.items()} if embedder else None
        report["embedding_cache_error"] = embedder.cache_error if embedder else None
        report["collection"] = {
            "name": None if args.validate_only else collection, "points_total": stats.points_total,
            "points_not_in_this_run": stats.points_not_in_run, **report.get("collection", {}),
        }
        report["timing"] = timings
        path = REPORTS_DIR / f"ingestion_run_{args.dataset}_{scope}_{started_at:%Y%m%dT%H%M%S%fZ}.json"
        pipeline.write_json(path, report)
        logger.info(f"Run report ({report['status']}) written to {path}")


def main() -> None:
    args = parse_args()
    expected_errors = (IncompatibleCollectionError, pipeline.CollectionGuardError, pipeline.IncompleteIngestionError,
                       CatalogSizeError, SourceError)
    try:
        if args.enable_idf:
            enable_idf(get_client(), args.collection)
            return
        report = run(args)
    except KeyboardInterrupt:
        logger.warning("Interrupted. Finished batches are cached; rerun the same command to resume.")
        raise SystemExit(130) from None
    except expected_errors as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc
    except Exception as exc:
        if not pipeline.is_retryable(exc):
            raise
        logger.error(f"Qdrant is unavailable ({type(exc).__name__}). Finished batches are cached; rerun the same command to resume.")
        raise SystemExit(1) from exc

    if report["status"] != "completed":
        return
    collection = report["collection"]["name"]
    if args.limit:
        logger.warning(f"LIMITED run: '{collection}' holds only part of the {args.dataset} catalog.")
    logger.info("Ingestion pipeline complete.")
    logger.warning(
        f"The application reads COLLECTION_NAME (currently '{settings.COLLECTION_NAME}' here). Changing it separates "
        "cached answers automatically. If products changed inside the collection the application already uses, set a "
        "new CATALOG_VERSION and restart the backend; otherwise old answers can be served until their TTL expires."
    )


if __name__ == "__main__":
    main()
