"""Reproducible download of the Wayfair WANDS dataset.

    python -m src.ingestion.download_wands [--data-dir data/wands] [--force]

Files come from one pinned commit of the official repository and are verified
against pinned SHA-256 checksums. A file only appears under its final name once
it is complete and verified, so an interrupted download can simply be rerun.
"""

import argparse
import hashlib
import json
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
from loguru import logger

REPOSITORY = "https://github.com/wayfair/WANDS"
REVISION = "3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5"
RAW_URL = f"https://raw.githubusercontent.com/wayfair/WANDS/{REVISION}/"
LICENSE_NAME = "MIT"
DEFAULT_DATA_DIR = Path("data/wands")
MANIFEST_NAME = "manifest.json"

# local name -> (path in the repository, SHA-256 at REVISION)
FILES = {
    "product.csv": ("dataset/product.csv", "d993926254572e6eba96c8fd87cc549a17fb91ad3748308036eee4cf92b10ac6"),
    "query.csv": ("dataset/query.csv", "63b61660560fecc33ec490804c7e2b81402ee3e7c31a9cbb5e03736639f68e95"),
    "label.csv": ("dataset/label.csv", "c11fe81ad62f17f56f316b0ec9630ebe8fbe1393578cb0ca4f05c17253a180ef"),
    "LICENSE": ("LICENSE", "e3ce14610132897db9f64e21d7871a7a60c0bc04364ec61e4faa99643c5072d6"),
}

MAX_ATTEMPTS = 4
CHUNK_SIZE = 1024 * 1024


class DownloadError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _is_retryable(exc: httpx.HTTPError) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return True


@contextmanager
def _temporary_path(destination: Path) -> Iterator[Path]:
    """A name no other process uses, removed again unless it was published."""
    temporary = destination.with_name(f"{destination.name}.{uuid.uuid4().hex}.part")
    try:
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)


def fetch(client: httpx.Client, url: str, destination: Path, expected_sha256: str) -> None:
    """Stream to a temporary file, verify, then move into place atomically."""
    with _temporary_path(destination) as temporary:
        _download(client, url, temporary, destination.name)
        actual = sha256_file(temporary)
        if actual != expected_sha256:
            raise DownloadError(
                f"Checksum mismatch for {url}: expected {expected_sha256}, got {actual}. "
                "The file was discarded."
            )
        os.replace(temporary, destination)


def _download(client: httpx.Client, url: str, path: Path, name: str) -> None:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in response.iter_bytes(CHUNK_SIZE):
                        f.write(chunk)
            return
        except httpx.HTTPError as exc:
            if attempt == MAX_ATTEMPTS or not _is_retryable(exc):
                raise DownloadError(f"Could not download {url}: {type(exc).__name__}: {exc}") from exc
            delay = 2 ** attempt
            logger.warning(f"Download of {name} failed ({type(exc).__name__}); retrying in {delay}s.")
            time.sleep(delay)


def verify(data_dir: Path) -> dict[str, str]:
    """Problem per file; empty when every file is present and unmodified."""
    problems = {}
    for name, (_, expected) in FILES.items():
        path = data_dir / name
        if not path.is_file():
            problems[name] = "missing"
        elif sha256_file(path) != expected:
            problems[name] = "checksum mismatch"
    return problems


def write_manifest(data_dir: Path) -> None:
    manifest = {
        "dataset": "WANDS",
        "repository": REPOSITORY,
        "revision": REVISION,
        "license": LICENSE_NAME,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {
            name: {"url": RAW_URL + source, "sha256": expected, "bytes": (data_dir / name).stat().st_size}
            for name, (source, expected) in FILES.items()
        },
    }
    with _temporary_path(data_dir / MANIFEST_NAME) as temporary:
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(temporary, data_dir / MANIFEST_NAME)


def download(data_dir: Path, force: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    needed = dict.fromkeys(FILES, "forced") if force else verify(data_dir)
    if needed:
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60, connect=15)) as client:
            for name, reason in needed.items():
                source, expected = FILES[name]
                logger.info(f"Downloading {name} ({reason}).")
                fetch(client, RAW_URL + source, data_dir / name, expected)
    if needed or not (data_dir / MANIFEST_NAME).is_file():
        write_manifest(data_dir)
        logger.info(f"WANDS revision {REVISION[:12]} is verified in {data_dir}.")
    else:
        logger.info(f"WANDS revision {REVISION[:12]} is already present and verified in {data_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify the WANDS dataset.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--force", action="store_true", help="Download again even if verified files exist.")
    args = parser.parse_args()
    try:
        download(args.data_dir, force=args.force)
    except DownloadError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
