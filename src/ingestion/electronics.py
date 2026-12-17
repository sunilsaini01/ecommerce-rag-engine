"""Amazon electronics: products.jsonl (see download_electronics.py) -> records.

Prices are real listed prices from 2023, so `price_is_synthetic` stays false
and `price_as_of` says how old they are. Stock, availability and discounts are
not in the source and stay empty. `judgments.jsonl` is not read here: search
queries and human labels must never reach product embeddings.
"""

import html
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from src.ingestion.download_electronics import PRICE_PERIOD, PRODUCTS_NAME, REVISION, parse_price, read_jsonl, read_manifest
from src.ingestion.schemas import ProductRecord, SourceError
from src.ingestion.text import brand_key, normalize, truncate

DEFAULT_CATEGORY = "Electronics"
# Sellers and placeholders that say nothing about who made the product.
NOT_A_BRAND = {"amazon renewed", "generic", "unknown", "unbranded", "none", "n/a", "no brand"}

# Limits on what is stored, because it is also what the LLM is given.
MAX_FEATURES, MAX_FEATURE_CHARS = 6, 200
MAX_STORED_DESCRIPTION_CHARS = 600
MAX_SPECIFICATIONS, MAX_SPECIFICATION_CHARS = 12, 100
# Details that are bookkeeping, or repeated in another field.
SKIPPED_DETAILS = {
    "brand", "brand name", "manufacturer", "color", "best sellers rank", "date first available", "asin", "upc",
    "customer reviews", "is discontinued by manufacturer", "item model number", "manufacturer part number",
    "part number", "model number", "package dimensions", "department", "country of origin", "number of items",
    "domestic shipping", "international shipping", "global trade identification number", "batteries", "other display features",
}

# Bump when anything below changes what get_text_payload returns.
EMBEDDING_TEXT_VERSION = "electronics-text-v1"
MAX_TITLE_CHARS, MAX_BRAND_CHARS, MAX_CATEGORY_CHARS = 300, 60, 200
MAX_FEATURES_CHARS, MAX_DESCRIPTION_CHARS = 500, 300
MAX_REJECTION_EXAMPLES = 5


class ElectronicsProductRecord(ProductRecord):
    price_as_of: str = PRICE_PERIOD
    category_path: list[str] = Field(default_factory=list)
    rating_count: int | None = Field(default=None, ge=0)

    def to_payload(self) -> dict[str, Any]:
        return {
            **super().to_payload(),
            "price_as_of": self.price_as_of,
            "category_path": self.category_path,
            "rating_count": self.rating_count,
            "brand_key": brand_key(self.brand) if self.brand else None,
        }

    def get_text_payload(self) -> str:
        parts = [f"Title: {truncate(self.title, MAX_TITLE_CHARS)}"]
        if self.brand:
            parts.append(f"Brand: {truncate(self.brand, MAX_BRAND_CHARS)}")
        if self.category_path:
            parts.append("Category: " + truncate(" > ".join(self.category_path), MAX_CATEGORY_CHARS))
        if self.features:
            parts.append("Features: " + truncate("; ".join(self.features), MAX_FEATURES_CHARS))
        if self.description:
            parts.append("Description: " + truncate(self.description, MAX_DESCRIPTION_CHARS))
        return " | ".join(parts)


# ── Row mapping ────────────────────────────────────────────
def _clean(value: Any) -> str:
    return normalize(html.unescape(str(value))) if value is not None else ""


def _details(raw: Any) -> dict[str, str]:
    try:
        details = json.loads(raw or "{}")
    except ValueError:
        return {}
    if not isinstance(details, dict):
        return {}
    return {_clean(k): _clean(v) for k, v in details.items() if isinstance(v, (str, int, float)) and _clean(v)}


def _brand(details: dict[str, str], store: str) -> str | None:
    """The maker named in the details, else the store if it isn't a reseller."""
    for candidate in (details.get("Brand", ""), details.get("Brand Name", ""), store):
        if candidate and candidate.casefold() not in NOT_A_BRAND:
            return candidate
    return None


def map_row(row: dict[str, Any]) -> ElectronicsProductRecord:
    details = _details(row["details"])
    path = [_clean(part) for part in row["categories"] or [] if _clean(part)]
    features = [truncate(_clean(f), MAX_FEATURE_CHARS) for f in row["features"] or [] if _clean(f)]
    specifications = {
        name: truncate(value, MAX_SPECIFICATION_CHARS) for name, value in details.items()
        if name.casefold() not in SKIPPED_DETAILS
    }
    return ElectronicsProductRecord(
        id=row["parent_asin"],
        title=_clean(row["title"]),
        description=truncate(_clean(" ".join(row["description"] or [])), MAX_STORED_DESCRIPTION_CHARS),
        price=parse_price(row["price"]),
        # The top level is nearly always "Electronics", so the second one is
        # the useful filter value.
        category=(path[1] if len(path) > 1 else path[0] if path else _clean(row["main_category"])) or DEFAULT_CATEGORY,
        category_path=path,
        brand=_brand(details, _clean(row["store"])),
        rating=row["average_rating"],
        rating_count=row["rating_number"],
        features=features[:MAX_FEATURES],
        colors=[details["Color"]] if details.get("Color") else [],
        specifications=dict(list(specifications.items())[:MAX_SPECIFICATIONS]),
        metadata={"source": "amazon-reviews-2023", "source_revision": REVISION},
    )


# ── Source ─────────────────────────────────────────────────
class ElectronicsSource:
    dataset = "electronics"
    text_config: dict[str, Any] = {
        "version": EMBEDDING_TEXT_VERSION,
        "field_order": ["title", "brand", "category", "features", "description"],
        "max_chars": {
            "title": MAX_TITLE_CHARS, "brand": MAX_BRAND_CHARS, "category": MAX_CATEGORY_CHARS,
            "features": MAX_FEATURES_CHARS, "description": MAX_DESCRIPTION_CHARS,
        },
    }
    price_config: dict[str, Any] = {"synthetic": False, "as_of": PRICE_PERIOD}

    def __init__(self, data_dir: Path):
        self.manifest = read_manifest(data_dir)
        if self.manifest is None:
            raise SourceError(
                f"No complete electronics catalog in {data_dir}. "
                f"Run `python -m src.ingestion.download_electronics --data-dir {data_dir}`."
            )
        self._records: list[ElectronicsProductRecord] = []
        self._rejections: dict[str, dict[str, Any]] = {}
        self._source_count = 0
        seen: set[str] = set()
        for number, row in enumerate(read_jsonl(data_dir / PRODUCTS_NAME), start=1):
            self._source_count = number
            product_id = row["parent_asin"]
            try:
                record = map_row(row)
            except ValidationError as exc:
                self._reject("schema_validation", number, product_id, "; ".join(e["msg"] for e in exc.errors()))
                continue
            if product_id in seen:
                self._reject("duplicate_product_id", number, product_id, "already appeared in an earlier row")
                continue
            seen.add(product_id)
            self._records.append(record)

    def _reject(self, reason: str, number: int, product_id: str, detail: str) -> None:
        entry = self._rejections.setdefault(reason, {"count": 0, "examples": []})
        entry["count"] += 1
        if len(entry["examples"]) < MAX_REJECTION_EXAMPLES:
            entry["examples"].append({"data_row": number, "product_id": product_id, "detail": detail[:300]})

    def provenance(self) -> dict[str, Any]:
        return self.manifest

    def records(self) -> Iterator[ElectronicsProductRecord]:
        return iter(self._records)

    def validate(self) -> dict[str, Any]:
        optional = ("brand", "rating", "description", "features", "specifications", "colors", "category_path")
        return {
            "counts": {
                "source": self._source_count, "valid": len(self._records),
                "rejected": self._source_count - len(self._records),
                "duplicate": self._rejections.get("duplicate_product_id", {}).get("count", 0),
            },
            "missing_fields": {name: sum(not getattr(r, name) for r in self._records) for name in optional},
            "categories": dict(Counter(r.category for r in self._records).most_common()),
            "rejections": self._rejections,
        }
