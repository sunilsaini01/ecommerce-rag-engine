"""Wayfair WANDS product loader.

Maps `product.csv` (tab-separated despite its name) to the application's
product schema. Source facts are copied, never inferred: WANDS has no brand
field, stock, availability or price, so the first three stay empty and the
price is generated and flagged (see synthetic_price).

Policies:
* Missing ID or title, wrong column count, or a malformed/out-of-range number:
  the row is rejected with a reason. A bad number usually means a shifted row,
  so the rest of it is not trusted either.
* Missing description, class, category, ratings or attributes: accepted. Missing
  numbers are None, never 0, and `metadata.missing_fields` names every gap.
* Duplicate product IDs: the first row wins, later ones are rejected. Detection
  spans the whole file.

`query.csv` and `label.csv` are not read here: search queries and human labels
must never reach product embeddings.
"""

import csv
import hashlib
import io
import json
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from src.ingestion.download_wands import FILES, LICENSE_NAME, MANIFEST_NAME, RAW_URL, REPOSITORY, REVISION
from src.ingestion.schemas import ProductRecord

EXPECTED_COLUMNS = [
    "product_id", "product_name", "product_class", "category hierarchy", "product_description",
    "product_features", "rating_count", "average_rating", "review_count",
]
UNKNOWN_CATEGORY = "Unknown"
MAX_REJECTION_EXAMPLES = 5


class SourceError(RuntimeError):
    """The source as a whole is unusable (as opposed to a single bad row)."""


class RowRejected(ValueError):
    def __init__(self, reason: str, detail: str):
        self.reason = reason
        super().__init__(detail)


# ── Synthetic prices ───────────────────────────────────────
PRICE_METHOD = "sha256-uniform-v1"
PRICE_SEED = "42"
PRICE_MIN_DOLLARS = 10
PRICE_MAX_DOLLARS = 999
PRICE_DISCLOSURE = (
    "WANDS contains no prices. These are generated from the product ID for demonstration only: "
    "they are not Wayfair prices and have no relation to the product."
)


def synthetic_price(product_id: str) -> float:
    """Whole dollars in [10, 999] plus $0.99, from a SHA-256 of the ID. Integer
    arithmetic only, so every platform and process gives the same value
    (unlike hash(), which is randomized per process)."""
    digest = hashlib.sha256(f"{PRICE_METHOD}:{PRICE_SEED}:{product_id}".encode()).digest()
    dollars = PRICE_MIN_DOLLARS + int.from_bytes(digest[:8], "big") % (PRICE_MAX_DOLLARS - PRICE_MIN_DOLLARS + 1)
    return (dollars * 100 + 99) / 100


# ── Attributes ─────────────────────────────────────────────
# Source attribute -> label, for the curated `specifications` shown by the API
# and given to the LLM. A product has up to 403 attributes, mostly compliance
# and packaging flags; the complete set stays in `source_attributes`. The
# source gives no units for dimensions and weights, so none are added.
SPECIFICATION_LABELS = {
    "producttype": "product type",
    "style": "style",
    "dsprimaryproductstyle": "primary style",
    "dssecondaryproductstyle": "secondary style",
    "design": "design",
    "theme": "theme",
    "shape": "shape",
    "pattern": "pattern",
    "finish": "finish",
    "primarymaterial": "primary material",
    "material": "material",
    "framematerial": "frame material",
    "upholsterymaterial": "upholstery material",
    "topmaterial": "top material",
    "basematerial": "base material",
    "legmaterial": "leg material",
    "woodspecies": "wood species",
    "dswoodtone": "wood tone",
    "basecolor": "base color",
    "upholsterycolor": "upholstery color",
    "topcolor": "top color",
    "location": "location",
    "mounttype": "mount type",
    "durability": "durability",
    "lifestage": "life stage",
    "levelofassembly": "assembly",
    "overallwidth-sidetoside": "overall width (side to side)",
    "overalldepth-fronttoback": "overall depth (front to back)",
    "overallheight-toptobottom": "overall height (top to bottom)",
    "overalllength-endtoend": "overall length (end to end)",
    "overalllength-headtotoe": "overall length (head to toe)",
    "overallproductweight": "overall product weight",
    "weightcapacity": "weight capacity",
    "seatingcapacity": "seating capacity",
    "numberofdrawers": "number of drawers",
    "numberofshelves": "number of shelves",
    "capacityquarts": "capacity (quarts)",
}
MAX_SPECIFICATION_VALUES = 5
MAX_SPECIFICATION_VALUE_CHARS = 120
# Attributes with a direct equivalent in the application schema.
LIST_FIELDS = {"color": "colors", "size": "sizes", "features": "features"}

# Values that state an absence rather than a property.
PLACEHOLDER_VALUES = {"", "none", "no", "n/a", "does not apply", "unavailable", "no theme", "no pattern"}


@dataclass
class ParsedAttributes:
    named: dict[str, list[str]] = field(default_factory=dict)
    unlabeled: list[str] = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)


def parse_attributes(raw: str) -> ParsedAttributes:
    """`name:value|name : value|...`. Names repeat for multi-valued attributes,
    so values are collected in order without exact repeats. Values may contain
    ':' but the first one always ends the name. Nothing is discarded silently:
    nameless values and fragments without ':' go to `unlabeled`, and a name
    without a value is kept with an empty list."""
    parsed = ParsedAttributes()
    for segment in raw.split("|"):
        if not segment.strip():
            continue
        parsed.stats["attributes"] += 1
        name, separator, value = (part.strip() for part in segment.partition(":"))
        if not separator:
            parsed.stats["fragments_without_separator"] += 1
            name, value = "", name
        elif not name:
            parsed.stats["values_without_name"] += 1
        if not value:
            parsed.stats["names_without_value"] += 1
        target = parsed.named.setdefault(name, []) if name else parsed.unlabeled
        if value and value in target:
            parsed.stats["repeated_values"] += 1
        elif value:
            target.append(value)
    return parsed


def _meaningful(values: list[str]) -> list[str]:
    return [v for v in values if v.lower() not in PLACEHOLDER_VALUES]


def build_specifications(attributes: dict[str, list[str]]) -> dict[str, Any]:
    specifications = {}
    for name, label in SPECIFICATION_LABELS.items():
        values = [
            truncate(v, MAX_SPECIFICATION_VALUE_CHARS) for v in _meaningful(attributes.get(name, []))
        ][:MAX_SPECIFICATION_VALUES]
        if values:
            specifications[label] = values[0] if len(values) == 1 else values
    return specifications


# ── Embedding text ─────────────────────────────────────────
# Bump when anything below changes what get_text_payload returns. (The cache is
# keyed by the text itself; this version is for reports and collections.)
EMBEDDING_TEXT_VERSION = "wands-text-v1"
MAX_TITLE_CHARS = 300
MAX_CLASS_CHARS = 150
MAX_CATEGORY_CHARS = 200
MAX_ATTRIBUTES_CHARS = 300
MAX_DESCRIPTION_CHARS = 500
EMBEDDED_VALUES_PER_ATTRIBUTE = 3
EMBEDDED_ATTRIBUTES = (
    "producttype", "color", "style", "dsprimaryproductstyle", "primarymaterial", "material",
    "framematerial", "upholsterymaterial", "topmaterial", "shape", "pattern", "finish", "theme",
    "location", "features", "size",
)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def truncate(text: str, limit: int) -> str:
    """At most `limit` characters, cut at a word boundary where possible."""
    if len(text) <= limit:
        return text
    head, _, partial = text[:limit + 1].rpartition(" ")
    return head if head else partial[:limit]


def embedding_text_config() -> dict[str, Any]:
    return {
        "version": EMBEDDING_TEXT_VERSION,
        "field_order": ["title", "class", "category", "attributes", "description"],
        "max_chars": {
            "title": MAX_TITLE_CHARS, "class": MAX_CLASS_CHARS, "category": MAX_CATEGORY_CHARS,
            "attributes": MAX_ATTRIBUTES_CHARS, "description": MAX_DESCRIPTION_CHARS,
        },
        "attributes": list(EMBEDDED_ATTRIBUTES),
        "normalization": "whitespace collapsed; cut at word boundaries; missing fields omitted",
    }


class WandsProductRecord(ProductRecord):
    """Adds what WANDS provides beyond the shared schema. Kept separate so the
    sample catalog's records and payloads stay exactly as they are."""

    price_is_synthetic: bool = True
    product_classes: list[str] = Field(default_factory=list)
    category_path: list[str] = Field(default_factory=list)
    rating_count: int | None = Field(default=None, ge=0)
    source_attributes: dict[str, list[str]] = Field(default_factory=dict)
    unlabeled_attributes: list[str] = Field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        return {
            **super().to_payload(),
            "price_is_synthetic": self.price_is_synthetic,
            "product_classes": self.product_classes,
            "category_path": self.category_path,
            "rating_count": self.rating_count,
            "source_attributes": self.source_attributes,
            "unlabeled_attributes": self.unlabeled_attributes,
        }

    def get_text_payload(self) -> str:
        """Most identifying fields first, each with its own limit: a long
        description cannot push out the title, and if the model still truncates
        its input, the description is what loses its tail. Prices, ratings and
        IDs are left out because they carry no searchable meaning."""
        parts = [f"Title: {truncate(normalize(self.title), MAX_TITLE_CHARS)}"]
        if self.product_classes:
            parts.append("Class: " + truncate(normalize(", ".join(self.product_classes)), MAX_CLASS_CHARS))
        if self.category_path:
            parts.append("Category: " + truncate(normalize(" > ".join(self.category_path)), MAX_CATEGORY_CHARS))
        values: list[str] = []
        for name in EMBEDDED_ATTRIBUTES:
            for value in _meaningful(self.source_attributes.get(name, []))[:EMBEDDED_VALUES_PER_ATTRIBUTE]:
                if normalize(value) not in values:
                    values.append(normalize(value))
        if values:
            parts.append("Attributes: " + truncate(", ".join(values), MAX_ATTRIBUTES_CHARS).rstrip(","))
        if self.description:
            parts.append("Description: " + truncate(normalize(self.description), MAX_DESCRIPTION_CHARS))
        return " | ".join(parts)


# ── Row mapping ────────────────────────────────────────────
def _number(row: dict[str, str], column: str, maximum: float | None = None, integer: bool = True) -> float | int | None:
    raw = row[column].strip()
    if not raw:
        return None
    # The source writes counts as "15.0".
    if not re.fullmatch(r"\d+(\.\d+)?", raw):
        raise RowRejected(f"invalid_{column}", f"{column}={raw[:40]!r} is not a non-negative number")
    value = float(raw)
    if integer and not value.is_integer():
        raise RowRejected(f"invalid_{column}", f"{column}={raw[:40]!r} is not a whole number")
    if maximum is not None and value > maximum:
        raise RowRejected(f"invalid_{column}", f"{column}={raw[:40]!r} is above {maximum}")
    return int(value) if integer else value


def map_row(row: dict[str | None, Any]) -> tuple[WandsProductRecord, Counter]:
    if None in row or None in row.values():
        raise RowRejected("wrong_column_count", f"expected {len(EXPECTED_COLUMNS)} columns")
    product_id, title = row["product_id"].strip(), row["product_name"].strip()
    if not product_id:
        raise RowRejected("missing_product_id", "product_id is empty")
    if not title:
        raise RowRejected("missing_title", "product_name is empty")

    missing = [column for column in EXPECTED_COLUMNS if not row[column].strip()]
    category_path = [part.strip() for part in row["category hierarchy"].split("/") if part.strip()]
    attributes = parse_attributes(row["product_features"])
    mapped_lists = {
        target: _meaningful(attributes.named.get(name, [])) for name, target in LIST_FIELDS.items()
    }
    try:
        record = WandsProductRecord(
            id=product_id,
            title=title,
            description=row["product_description"].strip(),
            price=synthetic_price(product_id),
            category=category_path[0] if category_path else UNKNOWN_CATEGORY,
            category_path=category_path,
            product_classes=[part.strip() for part in row["product_class"].split("|") if part.strip()],
            rating=_number(row, "average_rating", maximum=5, integer=False),
            rating_count=_number(row, "rating_count"),
            review_count=_number(row, "review_count"),
            specifications=build_specifications(attributes.named),
            source_attributes=attributes.named,
            unlabeled_attributes=attributes.unlabeled,
            **mapped_lists,
            metadata={
                "source": "wands",
                "source_revision": REVISION,
                "missing_fields": missing,
                "price_method": PRICE_METHOD,
            },
        )
    except ValidationError as exc:
        detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise RowRejected("schema_validation", detail) from exc
    return record, attributes.stats


# ── Source ─────────────────────────────────────────────────
class WandsSource:
    """Parses records one at a time from a copy of product.csv (about 90 MB)
    held in memory, so what is ingested is exactly what was checksummed."""

    dataset = "wands"

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.path = data_dir / "product.csv"
        if not self.path.is_file():
            raise SourceError(f"{self.path} not found. Run `python -m src.ingestion.download_wands --data-dir {data_dir}`.")
        self._content = self.path.read_bytes()
        self.sha256 = hashlib.sha256(self._content).hexdigest()
        if self.sha256 != FILES["product.csv"][1]:
            raise SourceError(
                f"{self.path} does not match WANDS revision {REVISION[:12]} (sha256 {self.sha256}). "
                f"Run `python -m src.ingestion.download_wands --data-dir {data_dir}` to restore it."
            )

    @property
    def text_config(self) -> dict[str, Any]:
        return embedding_text_config()

    @property
    def price_config(self) -> dict[str, Any]:
        return {
            "synthetic": True, "method": PRICE_METHOD, "seed": PRICE_SEED,
            "range": [PRICE_MIN_DOLLARS + 0.99, PRICE_MAX_DOLLARS + 0.99], "disclosure": PRICE_DISCLOSURE,
        }

    def provenance(self) -> dict[str, Any]:
        manifest = {}
        if (self.data_dir / MANIFEST_NAME).is_file():
            manifest = json.loads((self.data_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
        return {
            "dataset": "WANDS", "repository": REPOSITORY, "revision": REVISION, "license": LICENSE_NAME,
            "downloaded_at": manifest.get("downloaded_at"),
            "files": {"product.csv": {
                "url": RAW_URL + FILES["product.csv"][0], "sha256": self.sha256, "verified": True,
            }},
        }

    def _rows(self) -> Iterator[tuple[int, WandsProductRecord | None, Counter | RowRejected, str | None]]:
        seen: set[str] = set()
        with io.TextIOWrapper(io.BytesIO(self._content), encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            if reader.fieldnames != EXPECTED_COLUMNS:
                raise SourceError(f"Unexpected columns in {self.path}: {reader.fieldnames}")
            try:
                for number, row in enumerate(reader, start=1):
                    raw_id = row.get("product_id")
                    try:
                        record, stats = map_row(row)
                        if record.id in seen:
                            raise RowRejected("duplicate_product_id", "product_id already appeared in an earlier row")
                        seen.add(record.id)
                    except RowRejected as exc:
                        yield number, None, exc, raw_id
                    else:
                        yield number, record, stats, raw_id
            except (csv.Error, UnicodeDecodeError) as exc:
                raise SourceError(f"{self.path} is unreadable near line {reader.line_num}: {exc}") from exc

    def records(self) -> Iterator[WandsProductRecord]:
        return (record for _, record, _, _ in self._rows() if record is not None)

    def validate(self) -> dict[str, Any]:
        """Full pass over the source, whatever limit the ingestion will use."""
        counts = Counter(source=0, valid=0, rejected=0, duplicate=0)
        missing, attributes, reasons, categories = Counter(), Counter(), Counter(), Counter()
        examples: dict[str, list] = {}
        encoding_artifacts = 0
        for number, record, outcome, raw_id in self._rows():
            counts["source"] += 1
            if record is None:
                counts["rejected"] += 1
                reasons[outcome.reason] += 1
                counts["duplicate"] += outcome.reason == "duplicate_product_id"
                shown = examples.setdefault(outcome.reason, [])
                if len(shown) < MAX_REJECTION_EXAMPLES:
                    shown.append({"data_row": number, "product_id": raw_id, "detail": str(outcome)[:300]})
                continue
            counts["valid"] += 1
            missing.update(record.metadata["missing_fields"])
            attributes.update(outcome)
            categories[record.category] += 1
            encoding_artifacts += "â€" in record.title + record.description
        return {
            "counts": dict(counts),
            "missing_fields": dict(missing),
            "attribute_parsing": dict(attributes),
            "texts_with_source_encoding_artifacts": encoding_artifacts,
            "categories": dict(categories.most_common()),
            "rejections": {
                reason: {"count": count, "examples": examples[reason]} for reason, count in reasons.most_common()
            },
        }
