"""WANDS download and field mapping. Formats mirror the real product.csv."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from src.backend.models.api_schemas import ProductSearchResult, RetrievedProduct
from src.backend.services.context_builder import SYNTHETIC_PRICE_NOTE, build_context
from src.ingestion import download_wands, wands
from src.ingestion.points import resolve_point_id
from src.ingestion.wands import EXPECTED_COLUMNS, RowRejected, map_row, parse_attributes, synthetic_price
from tests.helpers import wands_row as row


class TestMapping:
    def test_fields(self):
        record, _ = map_row(row())
        assert (record.id, record.title, record.description) == ("0", "solid wood platform bed", "good , deep sleep")
        assert record.category == "Furniture"
        assert record.category_path == ["Furniture", "Bedroom Furniture", "Beds & Headboards", "Beds"]
        assert record.product_classes == ["Beds", "Kids Beds"]
        assert (record.rating, record.rating_count, record.review_count) == (4.5, 15, 12)
        assert record.colors == ["caramel", "chocolate"]
        assert record.specifications["wood species"] == ["rubberwood", "acacia"]
        assert record.specifications["overall width (side to side)"] == "64.7"  # no unit in the source
        assert record.metadata["source"] == "wands"
        assert record.metadata["source_revision"] == download_wands.REVISION
        assert record.metadata["missing_fields"] == []

    def test_unavailable_facts_stay_empty(self):
        record, _ = map_row(row())
        assert record.brand is record.stock is record.availability is record.discount is None

    def test_missing_optional_fields_are_accepted_and_named(self):
        optional = [c for c in EXPECTED_COLUMNS if c not in ("product_id", "product_name")]
        record, _ = map_row(row(**dict.fromkeys(optional, "")))
        assert record.metadata["missing_fields"] == optional
        assert record.rating is record.rating_count is record.review_count is None
        assert record.description == "" and record.category == "Unknown"
        assert record.category_path == record.product_classes == []
        assert record.get_text_payload() == "Title: solid wood platform bed"

    def test_zero_is_not_missing(self):
        record, _ = map_row(row(review_count="0.0"))
        assert record.review_count == 0
        assert record.metadata["missing_fields"] == []

    @pytest.mark.parametrize("overrides,reason", [
        ({"product_id": " "}, "missing_product_id"),
        ({"product_name": ""}, "missing_title"),
        ({"average_rating": "5.5"}, "invalid_average_rating"),
        ({"average_rating": "good"}, "invalid_average_rating"),
        ({"average_rating": "nan"}, "invalid_average_rating"),
        ({"rating_count": "-1"}, "invalid_rating_count"),
        ({"review_count": "2.5"}, "invalid_review_count"),
        ({"review_count": None}, "wrong_column_count"),
        ({None: ["extra"]}, "wrong_column_count"),
    ])
    def test_malformed_rows_are_rejected_with_a_reason(self, overrides, reason):
        with pytest.raises(RowRejected) as exc:
            map_row({**row(), **overrides})
        assert exc.value.reason == reason
        assert str(exc.value)


class TestAttributes:
    def test_formats_found_in_the_source(self):
        parsed = parse_attributes(row()["product_features"])
        assert parsed.named["woodspecies"] == ["rubberwood", "acacia"]
        assert parsed.named["warrantylength"] == ["1 year"]
        assert parsed.named["compatible"] == ["size 4:3 screens"]
        assert parsed.named["cabinets"] == ["no"]
        assert parsed.named["piecesincluded"] == []  # listed without a value, not absent
        assert parsed.unlabeled == ["yes", "stray fragment"]
        assert parsed.stats == {
            "attributes": 12, "values_without_name": 1, "names_without_value": 1, "fragments_without_separator": 1,
        }

    def test_exact_repeats_are_merged(self):
        parsed = parse_attributes("color : red|color:red|color : blue")
        assert parsed.named == {"color": ["red", "blue"]}
        assert parsed.stats["repeated_values"] == 1

    def test_full_attributes_reach_the_payload_but_not_the_api_or_llm(self):
        payload = map_row(row())[0].to_payload()
        assert payload["source_attributes"]["cabinets"] == ["no"]
        assert "cabinets" not in build_context([payload])["context"]
        assert "source_attributes" not in RetrievedProduct(**payload, rrf_score=0.1).model_dump()


class TestSyntheticPrice:
    def test_known_values(self):
        """Pinned: changing them silently would change every demo price."""
        assert [synthetic_price(i) for i in ("0", "1", "42993")] == [485.99, 58.99, 565.99]
        assert all(10.99 <= synthetic_price(str(i)) <= 999.99 for i in range(2000))

    def test_independent_of_the_process_hash_seed(self):
        code = "from src.ingestion.wands import synthetic_price as p; print(p('7'))"
        outputs = {
            subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, check=True,
                env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": "."},
            ).stdout
            for seed in ("1", "2")
        }
        assert outputs == {f"{synthetic_price('7')}\n"}

    def test_disclosed_in_payload_api_and_llm_context(self):
        payload = map_row(row())[0].to_payload()
        assert payload["price_is_synthetic"] is True
        assert payload["metadata"]["price_method"] == wands.PRICE_METHOD
        assert RetrievedProduct(**payload, rrf_score=0.1).price_is_synthetic is True
        assert ProductSearchResult(**payload, score=0.1).price_is_synthetic is True
        context = json.loads(build_context([payload])["context"])
        assert context["price"] == f"{payload['price']} ({SYNTHETIC_PRICE_NOTE})"

    def test_real_prices_are_not_marked(self):
        product = {"id": "1", "title": "Widget", "price": 9.99}
        assert RetrievedProduct(**product, category="", rrf_score=0.1).price_is_synthetic is False
        for flag in ({}, {"price_is_synthetic": False}):
            assert json.loads(build_context([{**product, **flag}])["context"]) == product


class TestEmbeddingText:
    def test_order_and_content(self):
        assert map_row(row())[0].get_text_payload() == (
            "Title: solid wood platform bed | Class: Beds, Kids Beds | "
            "Category: Furniture > Bedroom Furniture > Beds & Headboards > Beds | "
            "Attributes: caramel, chocolate, modern | Description: good , deep sleep"
        )

    def test_long_fields_are_bounded_without_losing_the_title(self):
        record, _ = map_row(row(**{"product_description": "word " * 2000, "category hierarchy": "Deep / " * 200}))
        text = record.get_text_payload()
        assert text.startswith("Title: solid wood platform bed | Class:")
        assert text.endswith("word") and "Description: word" in text
        assert len(text) < 1600
        assert len(record.description) > 9000  # the payload keeps all of it

    def test_whitespace_is_normalized(self):
        assert map_row(row(product_name="a\t b  c"))[0].get_text_payload().startswith("Title: a b c |")

    @pytest.mark.parametrize("text,limit,expected", [
        ("short", 10, "short"), ("one two three", 7, "one two"), ("one two three", 9, "one two"),
        ("unbroken", 4, "unbr"),
    ])
    def test_truncate(self, text, limit, expected):
        assert wands.truncate(text, limit) == expected

    def test_generated_price_and_ids_are_not_embedded(self):
        record, _ = map_row(row(product_id="987654"))
        assert "987654" not in record.get_text_payload()
        assert str(record.price) not in record.get_text_payload()


def test_point_ids_are_stable_source_ids():
    assert resolve_point_id(map_row(row(product_id="42993"))[0].id) == 42993


class TestDownload:
    @pytest.fixture
    def server(self, monkeypatch):
        """(names requested so far, name -> queued responses)"""
        files = {"product.csv": b"products", "query.csv": b"queries"}
        monkeypatch.setattr(download_wands, "FILES", {
            name: (f"dataset/{name}", hashlib.sha256(content).hexdigest()) for name, content in files.items()
        })
        monkeypatch.setattr(download_wands.time, "sleep", lambda _: None)
        requests, responses = [], {}
        real_client = httpx.Client

        def handler(request):
            name = Path(request.url.path).name
            requests.append(name)
            queued = responses.get(name)
            return queued.pop(0) if queued else httpx.Response(200, content=files[name])

        monkeypatch.setattr(
            download_wands.httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(handler)),
        )
        return requests, responses

    def test_repeatable_and_self_repairing(self, server, tmp_path):
        requests, _ = server
        download_wands.download(tmp_path)
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        assert manifest["revision"] == download_wands.REVISION
        assert manifest["files"]["product.csv"]["sha256"] == hashlib.sha256(b"products").hexdigest()
        download_wands.download(tmp_path)
        assert requests == ["product.csv", "query.csv"]
        (tmp_path / "query.csv").write_bytes(b"damaged")
        download_wands.download(tmp_path)
        assert requests[2:] == ["query.csv"]
        assert (tmp_path / "query.csv").read_bytes() == b"queries"

    def test_transient_errors_are_retried(self, server, tmp_path):
        requests, responses = server
        responses["product.csv"] = [httpx.Response(503), httpx.Response(429)]
        download_wands.download(tmp_path)
        assert requests.count("product.csv") == 3

    @pytest.mark.parametrize("status,content,message", [
        (404, b"", "404"), (200, b"tampered", "Checksum mismatch"),
    ])
    def test_permanent_errors_leave_no_file(self, server, tmp_path, status, content, message):
        requests, responses = server
        responses["product.csv"] = [httpx.Response(status, content=content)]
        with pytest.raises(download_wands.DownloadError, match=message):
            download_wands.download(tmp_path)
        assert requests.count("product.csv") == 1
        assert list(tmp_path.iterdir()) == []

    def test_simultaneous_downloads_use_different_temporary_files(self, tmp_path):
        with download_wands._temporary_path(tmp_path / "a") as first, download_wands._temporary_path(tmp_path / "a") as second:
            assert first != second

    def test_every_published_file_is_pinned(self):
        assert set(download_wands.FILES) == {"product.csv", "query.csv", "label.csv", "LICENSE"}
        assert all(len(checksum) == 64 for _, checksum in download_wands.FILES.values())
        assert len(download_wands.REVISION) == 40
