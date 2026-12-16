import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from config.settings import settings
from src.ingestion import ingest
from src.ingestion.catalog_generator import generate_catalog
from src.ingestion.schemas import ProductRecord, validate_catalog
from src.ingestion.ingest import resolve_point_id


class TestProductRecord:
    def test_valid_product(self, valid_product):
        record = ProductRecord(**valid_product)
        assert record.id == "999"
        assert record.title == "Test Widget"
        assert record.price == 19.99

    def test_valid_product_with_optional_fields(self, valid_product_with_optional_fields):
        record = ProductRecord(**valid_product_with_optional_fields)
        assert record.brand == "Testcorp"
        assert record.rating == 4.5
        assert record.is_known_category()

    def test_baseline_product_without_optional_fields_still_valid(self, valid_product):
        """The original 39-product baseline has none of the Part 8 optional
        fields — this must keep validating exactly as before."""
        record = ProductRecord(**valid_product)
        assert record.brand is None
        assert record.tags == []
        assert record.specifications == {}

    def test_missing_title_rejected(self, valid_product):
        del valid_product["title"]
        with pytest.raises(ValidationError):
            ProductRecord(**valid_product)

    def test_empty_title_rejected(self, valid_product):
        valid_product["title"] = "   "
        with pytest.raises(ValidationError):
            ProductRecord(**valid_product)

    def test_negative_price_rejected(self, valid_product):
        valid_product["price"] = -5.0
        with pytest.raises(ValidationError):
            ProductRecord(**valid_product)

    def test_malformed_metadata_rejected(self, valid_product):
        valid_product["metadata"] = "not-a-dict"
        with pytest.raises(ValidationError):
            ProductRecord(**valid_product)

    def test_invalid_rating_rejected(self, valid_product):
        valid_product["rating"] = 6.0  # out of 0-5 range
        with pytest.raises(ValidationError):
            ProductRecord(**valid_product)

    def test_negative_stock_rejected(self, valid_product):
        valid_product["stock"] = -1
        with pytest.raises(ValidationError):
            ProductRecord(**valid_product)

    def test_invalid_availability_rejected(self, valid_product):
        valid_product["availability"] = "maybe"
        with pytest.raises(ValidationError):
            ProductRecord(**valid_product)

    def test_id_coerced_to_string(self, valid_product):
        valid_product["id"] = 999
        record = ProductRecord(**valid_product)
        assert record.id == "999"

    def test_unknown_category_flagged_but_not_rejected(self, valid_product):
        """Categories outside CANONICAL_CATEGORIES are allowed (backward
        compatibility) but surfaced via is_known_category()."""
        valid_product["category"] = "Some New Category"
        record = ProductRecord(**valid_product)
        assert not record.is_known_category()


class TestValidateCatalog:
    def test_all_valid(self, valid_product):
        records, report = validate_catalog([valid_product])
        assert report.total_records == 1
        assert report.valid_records == 1
        assert report.invalid_records == 0
        assert report.is_ingestible()

    def test_duplicate_id_detected(self, valid_product):
        raw = [valid_product, dict(valid_product)]
        records, report = validate_catalog(raw)
        assert len(records) == 1
        assert report.duplicate_ids == ["999"]
        assert not report.is_ingestible()

    def test_invalid_record_skipped_not_fatal(self, valid_product):
        bad = dict(valid_product)
        bad["id"] = "1000"
        bad["price"] = -1.0
        raw = [valid_product, bad]
        records, report = validate_catalog(raw)
        assert report.total_records == 2
        assert report.valid_records == 1
        assert report.invalid_records == 1
        assert report.is_ingestible()  # one bad row shouldn't block ingestion

    def test_empty_catalog_not_ingestible(self):
        records, report = validate_catalog([])
        assert not report.is_ingestible()

    def test_category_counts_and_missing_fields(self, valid_product):
        records, report = validate_catalog([valid_product])
        assert report.categories == {"Electronics": 1}
        assert report.missing_optional_fields["brand"] == 1


class TestResolvePointId:
    def test_numeric_id_maps_to_int(self):
        assert resolve_point_id("101") == 101

    def test_non_numeric_id_maps_to_deterministic_uuid(self):
        first = resolve_point_id("SKU-ABC")
        second = resolve_point_id("SKU-ABC")
        assert first == second  # deterministic
        assert resolve_point_id("SKU-XYZ") != first


    @pytest.mark.parametrize("product_id", ["001", "00", "\u0661", "\u00b2", "-1", "1.0", str(2**64)])
    def test_non_canonical_numbers_get_a_uuid(self, product_id):
        """\\u0661 is ARABIC-INDIC ONE (int() gives 1); \\u00b2 is SUPERSCRIPT TWO
        (isdigit() is True but int() raises)."""
        assert isinstance(resolve_point_id(product_id), str)

    def test_largest_numeric_point_id_is_kept(self):
        assert resolve_point_id(str(2**64 - 1)) == 2**64 - 1

    @pytest.mark.parametrize("catalog,size", [("sample_products.json", 39), ("products_100.json", 100)])
    def test_existing_catalog_point_ids_are_unchanged(self, catalog, size):
        products = json.loads(Path("data/raw", catalog).read_text(encoding="utf-8"))
        assert len(products) == size
        for product in products:
            assert resolve_point_id(str(product["id"])) == int(product["id"])


class FakeEmbedder:
    """Deterministic vectors; keeps ingestion tests free of model downloads."""

    def embed_text_chunks(self, texts):
        return [np.ones(384) for _ in texts], [{"indices": [1], "values": [1.0]} for _ in texts]


@pytest.fixture
def qdrant():
    client = QdrantClient(location=":memory:")
    yield client
    client.close()


@pytest.fixture
def run_ingest(monkeypatch, tmp_path, qdrant):
    """Runs the real CLI entry point against in-memory Qdrant."""
    monkeypatch.setattr(ingest, "ProductEmbedder", FakeEmbedder)
    monkeypatch.setattr(ingest, "get_client", lambda: qdrant)
    monkeypatch.setattr(ingest, "REPORTS_DIR", tmp_path / "reports")

    def run(products, *args):
        path = tmp_path / "catalog.json"
        path.write_text(json.dumps(products))
        monkeypatch.setattr(sys, "argv", ["ingest", "--data-path", str(path), "--catalog-version", "test", *args])
        ingest.main()

    return run


def product(product_id, **overrides):
    return {"id": product_id, "title": f"Product {product_id}", "price": 1.0, "category": "Electronics", **overrides}


def indexed(client):
    return client.count(settings.COLLECTION_NAME, exact=True).count


def test_padded_and_plain_ids_are_stored_and_retrieved_independently(run_ingest, qdrant):
    run_ingest([product("1"), product("001")], "--expect-count", "2")
    assert indexed(qdrant) == 2
    for product_id in ("1", "001"):
        match = models.FieldCondition(key="id", match=models.MatchValue(value=product_id))
        points, _ = qdrant.scroll(settings.COLLECTION_NAME, scroll_filter=models.Filter(must=[match]))
        assert [p.payload["title"] for p in points] == [f"Product {product_id}"]
        by_point_id = qdrant.retrieve(settings.COLLECTION_NAME, ids=[resolve_point_id(product_id)])
        assert [p.payload["id"] for p in by_point_id] == [product_id]


class TestStrictCatalogSize:
    def test_partial_ingestion_still_works_without_strict_mode(self, run_ingest, qdrant):
        run_ingest([product("1"), product("2", price=-1)])
        assert indexed(qdrant) == 1

    @pytest.mark.parametrize("products,reason", [
        ([product("1")], "source records: 1"),
        ([product("1"), product("2"), product("3")], "source records: 3"),
        ([product("1"), product("2", price=-1)], "valid records: 1"),
    ])
    @pytest.mark.parametrize("mode", ["--recreate", "--validate-only"])
    def test_wrong_size_fails_before_touching_the_collection(self, run_ingest, qdrant, products, reason, mode):
        run_ingest([product("8"), product("9")])
        errors = []
        sink = ingest.logger.add(errors.append, level="ERROR")
        try:
            with pytest.raises(SystemExit) as exc:
                run_ingest(products, "--expect-count", "2", mode)
        finally:
            ingest.logger.remove(sink)
        assert exc.value.code == 1
        assert reason in "".join(errors)
        assert {p.payload["id"] for p in qdrant.scroll(settings.COLLECTION_NAME)[0]} == {"8", "9"}

    def test_point_id_collision_fails(self, monkeypatch):
        records, report = validate_catalog([product("1"), product("2")])
        monkeypatch.setattr(ingest, "resolve_point_id", lambda product_id: 1)
        with pytest.raises(ingest.CatalogSizeError, match="unique point IDs: 1"):
            ingest.require_catalog_size(2, records, report)

    def test_leftover_products_fail_the_final_count(self, run_ingest):
        run_ingest([product("9")])
        with pytest.raises(SystemExit):
            run_ingest([product("1"), product("2")], "--expect-count", "2")
        run_ingest([product("1"), product("2")], "--expect-count", "2", "--recreate")

    def test_missing_indexed_product_fails(self):
        client = MagicMock()
        client.count.return_value.count = 99
        with pytest.raises(ingest.CatalogSizeError, match="found 99"):
            ingest.require_indexed_count(client, 100)


def test_seed_42_reproduces_the_100_product_catalog():
    """Must hold on every platform: the generator once read the UTF-8 baseline
    with the OS default encoding, which garbled the degree sign on Windows."""
    stored = json.loads(Path("data/raw/products_100.json").read_text(encoding="utf-8"))
    assert generate_catalog(100, seed=42) == stored
    assert "0\u00b0C" in next(p["description"] for p in stored if p["id"] == 114)
