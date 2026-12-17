"""Builds the electronics catalog from two public Amazon datasets.

    python -m src.ingestion.download_electronics [--data-dir data/electronics] [--force]

* Amazon Reviews 2023 (McAuley Lab): titles, listed prices, brands, details.
* Amazon ESCI (Shopping Queries): searches with human relevance judgments.

A product is kept when it has a listed price and at least one US judgment. The
metadata is 17 files, about 3.2 GB in total. They are fetched one at a time,
checked against pinned SHA-256 checksums, filtered and deleted again. Finished
files are remembered, so an interrupted build can simply be rerun.

Amazon Reviews 2023 is published without a licence: keep the output local.
"""

import argparse
import hashlib
import json
import math
import os
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from src.ingestion.download_wands import DownloadError, fetch, sha256_file, temporary_path

AMAZON_REPOSITORY = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
AMAZON_REVISION = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"
ESCI_REPOSITORY = "https://github.com/amazon-science/esci-data"
ESCI_REVISION = "7916cdf6ab75a462e77f20ab40428a10923998d5"
ESCI_URL = (
    f"https://media.githubusercontent.com/media/amazon-science/esci-data/{ESCI_REVISION}/"
    "shopping_queries_dataset/shopping_queries_dataset_examples.parquet"
)
ESCI_SHA256 = "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a"

# SHA-256 of each metadata file at AMAZON_REVISION, in file order.
METADATA_SHA256 = {
    "Electronics": (
        "116fe3967889da3d2fd1f5785f46532955d7c952649aa8eebf6eb6434bb9db16",
        "9b32782313769ddc64b8b959aa6b60be520c09ef3f4485917dec0b98ed0d7ab7",
        "c2d3ca9f83a986a25fa66c8c66812daeb0e5ea15701fbd77bcbc2939b197f934",
        "c61d2128abd3420c3f95ec2b55ebc13dbad6b5e5953d40fdfa485a45e21a648f",
        "254ce8d4fb835a4e1ff62a2c8e421d3c2cb08490ba2c4b39eb17fb81368ec076",
        "76d7a5d65a3128684a50d9b2d001134914554a4412ee94924d7ce11335fa805b",
        "2c2d6fa3517cf377449f5ba34114b019eee6377deb7f5b9870bf0576e36199bb",
        "c6b97eaaa3579712b961063ed4de16042ea3d49654b9e448947f8a406487eba9",
        "2d71b84f1ab378b432213c29cc460d134bb0d0f35bc72540b9b8a0611e2ebf28",
        "9676263126312281e7fda20acb09468d3bfed9cdec9515332a17db7216b0d48b",
    ),
    "Cell_Phones_and_Accessories": (
        "cddd78045c58ed09f89920d4c067a509ece33e62114b33f3638d5896d8bff7d7",
        "a1b7043ba09f34fc081818809eb40bb24730107576cf9a32eb358ff8585d132e",
        "429c9ccfbc71b896784a6cb2867a42f5e19472e9dc74086539bd12d56cad54d0",
        "543632919b2d4063589ef06353d657c75129e831b837231081e39da39a319d0f",
        "5464a480cb241a71ea9dcbbb2969017af4e2d632538005ad2561b1a476eb9b4f",
        "b25ce73611ee04b8627527ae705e9b9692c685328e43612a0a97350115c1ec6a",
        "70aa3043745515447be2298588415026b12119014f22ca205e0df3e828bc2c81",
    ),
}
METADATA_COLUMNS = [
    "parent_asin", "title", "main_category", "price", "store", "average_rating", "rating_number",
    "categories", "features", "description", "details",
]

# Bump when the selection or the output format changes.
BUILD_VERSION = "electronics-build-v1"
REVISION = f"{BUILD_VERSION}+amazon-{AMAZON_REVISION[:12]}+esci-{ESCI_REVISION[:12]}"
DEFAULT_DATA_DIR = Path("data/electronics")
PRODUCTS_NAME, JUDGMENTS_NAME, MANIFEST_NAME = "products.jsonl", "judgments.jsonl", "manifest.json"
PRICE_PERIOD = "2023"  # when Amazon Reviews 2023 was collected


def parse_price(raw: Any) -> float | None:
    """Prices are strings. Missing ones are "None" or a dash, and a few are
    ranges ("from 1.99"), which name no price for this product."""
    try:
        price = float(raw)
    except (TypeError, ValueError):
        return None
    return price if math.isfinite(price) and price > 0 else None


def metadata_files() -> list[tuple[str, str, str]]:
    """(name of the filtered part, URL, SHA-256) in a fixed order."""
    return [
        (
            f"{category}-{number:02d}",
            f"{AMAZON_REPOSITORY}/resolve/{AMAZON_REVISION}/raw_meta_{category}/full-{number:05d}-of-{len(checksums):05d}.parquet",
            checksum,
        )
        for category, checksums in METADATA_SHA256.items() for number, checksum in enumerate(checksums)
    ]


def _read_rows(path: Path, columns: list[str]) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as parquet  # only needed to build the catalog

    with parquet.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=10_000, columns=columns):
            yield from batch.to_pylist()


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with temporary_path(path) as temporary:
        with open(temporary, "w", encoding="utf-8", newline="\n") as f:
            for count, row in enumerate(rows, start=1):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    return count


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _us_judgments(path: Path) -> Iterator[dict[str, Any]]:
    columns = ["query_id", "query", "product_id", "product_locale", "esci_label", "split"]
    for row in _read_rows(path, columns):
        if row.pop("product_locale") == "us":
            yield row


def read_manifest(data_dir: Path) -> dict[str, Any] | None:
    """The manifest, if it belongs to this build and its files are unmodified."""
    try:
        manifest = json.loads((data_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
        intact = manifest["revision"] == REVISION and all(
            sha256_file(data_dir / name) == entry["sha256"] for name, entry in manifest["files"].items()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return manifest if intact else None


def build(data_dir: Path, force: bool = False) -> None:
    if not force and read_manifest(data_dir):
        logger.info(f"The electronics catalog is already built and verified in {data_dir}.")
        return
    # Parts depend on the revision, so another build's parts are never reused.
    parts = data_dir / "parts" / hashlib.sha256(REVISION.encode()).hexdigest()[:12]
    parts.mkdir(parents=True, exist_ok=True)
    judgments = parts / "judgments.parquet"
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120, connect=15)) as client:
        if not judgments.is_file() or sha256_file(judgments) != ESCI_SHA256:
            logger.info("Downloading the ESCI judgments (51 MB).")
            fetch(client, ESCI_URL, judgments, ESCI_SHA256)
        judged = {row["product_id"] for row in _us_judgments(judgments)}

        files = metadata_files()
        for number, (name, url, checksum) in enumerate(files, start=1):
            part = parts / f"{name}.jsonl"
            if part.is_file():
                continue
            logger.info(f"Metadata file {number} of {len(files)}: downloading {name}.")
            source = parts / f"{name}.parquet"
            try:
                fetch(client, url, source, checksum)
                kept = _write_jsonl(part, (
                    row for row in _read_rows(source, METADATA_COLUMNS)
                    if row["parent_asin"] in judged and parse_price(row["price"]) is not None
                ))
            finally:
                source.unlink(missing_ok=True)
            logger.info(f"Kept {kept} products from {name}.")

    selected: set[str] = set()

    def products() -> Iterator[dict[str, Any]]:
        for name, _, _ in files:
            for row in read_jsonl(parts / f"{name}.jsonl"):
                selected.add(row["parent_asin"])
                yield row

    counts = {PRODUCTS_NAME: _write_jsonl(data_dir / PRODUCTS_NAME, products())}
    counts[JUDGMENTS_NAME] = _write_jsonl(
        data_dir / JUDGMENTS_NAME, (row for row in _us_judgments(judgments) if row["product_id"] in selected),
    )
    manifest = {
        "dataset": "Amazon electronics", "revision": REVISION,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {
            "amazon_reviews_2023": {
                "repository": AMAZON_REPOSITORY, "revision": AMAZON_REVISION, "license": None,
                "note": "No licence is published. Do not redistribute.",
            },
            "esci": {"repository": ESCI_REPOSITORY, "revision": ESCI_REVISION, "license": "Apache-2.0"},
        },
        "files": {
            name: {"records": count, "sha256": sha256_file(data_dir / name)} for name, count in counts.items()
        },
    }
    with temporary_path(data_dir / MANIFEST_NAME) as temporary:
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(temporary, data_dir / MANIFEST_NAME)
    logger.info(f"Built {counts[PRODUCTS_NAME]} products and {counts[JUDGMENTS_NAME]} judgments in {data_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and build the Amazon electronics catalog.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--force", action="store_true", help="Build the output files again. Finished parts are reused.")
    args = parser.parse_args()
    try:
        build(args.data_dir, force=args.force)
    except DownloadError as exc:
        logger.error(f"{exc} Finished files are kept; rerun the same command to continue.")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
