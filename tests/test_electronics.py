"""Amazon electronics: build, field mapping, ingestion, catalog choice and
price limits in questions. Rows mirror the real metadata."""

import hashlib
import json
import sys
from unittest.mock import AsyncMock

import httpx
import pyarrow
import pyarrow.parquet as parquet
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from config.settings import settings
from src.backend.main import app
from src.backend.models.api_schemas import ProductFilters
from src.backend.services.cache import config_fingerprint
from src.backend.services.context_builder import build_context
from src.backend.services.errors import CatalogNotLoaded, DependencyUnavailable
from src.backend.services.price_query import add_price_limits, price_limits
from src.backend.services.search import ProductSearchService, build_product_filter
from src.frontend.components.answer import answer_markdown
from src.ingestion import download_electronics, ingest, pipeline
from src.ingestion.collection import ELECTRONICS_COLLECTION, WANDS_COLLECTION
from src.ingestion.electronics import map_row
from tests.helpers import FakeEmbedder


def row(**overrides):
    details = {
        "Brand": "Yootech", "Color": "Black", "Connectivity Technology": "Wireless",
        "Best Sellers Rank": {"Cell Phones & Accessories": 12}, "Date First Available": "May 1, 2018",
    }
    return {
        "parent_asin": "B000000001", "title": "Yootech Wireless Charger &amp; Stand", "main_category": "All Electronics",
        "price": "14.99", "store": "yootech store", "average_rating": 4.6, "rating_number": 1200,
        "categories": ["Cell Phones & Accessories", "Accessories", "Chargers"],
        "features": ["10W  fast charging", ""], "description": ["Charges", "phones."], "details": json.dumps(details),
        **overrides,
    }


# ── Mapping ────────────────────────────────────────────────
class TestMapping:
    def test_fields(self):
        record = map_row(row())
        assert record.title == "Yootech Wireless Charger & Stand"
        assert (record.price, record.brand, record.rating, record.rating_count) == (14.99, "Yootech", 4.6, 1200)
        assert (record.category, record.description) == ("Accessories", "Charges phones.")
        assert (record.features, record.colors) == (["10W fast charging"], ["Black"])
        assert record.specifications == {"Connectivity Technology": "Wireless"}
        payload = record.to_payload()
        assert (payload["brand_key"], payload["price_as_of"]) == ("yootech", "2023")
        assert payload["stock"] is None and payload["availability"] is None
        assert "price_is_synthetic" not in payload

    @pytest.mark.parametrize("brand,store,expected", [
        ("Microsoft", "Amazon Renewed", "Microsoft"), (None, "Amazon Renewed", None), (None, "Jabra", "Jabra"),
        ("Generic", "Generic", None), ("Unknown", "Anker", "Anker"), (None, None, None),
    ])
    def test_brand_is_the_maker_not_the_reseller(self, brand, store, expected):
        assert map_row(row(details=json.dumps({"Brand": brand}), store=store)).brand == expected

    @pytest.mark.parametrize("raw,expected", [
        ("21.98", 21.98), ("None", None), ("—", None), ("from 1.99", None), ("0", None), ("nan", None), (None, None),
    ])
    def test_only_definite_prices_count(self, raw, expected):
        assert download_electronics.parse_price(raw) == expected

    def test_sparse_rows_are_accepted(self):
        record = map_row(row(categories=[], features=None, description=[], details="not json", store=None, main_category=None))
        assert (record.category, record.brand, record.specifications) == ("Electronics", None, {})

    def test_long_text_is_bounded_and_price_is_not_embedded(self):
        record = map_row(row(features=["word " * 200] * 20, description=["word " * 1000], title="title " * 100))
        assert len(json.dumps(record.to_payload())) < 4000
        assert len(record.get_text_payload()) < 1500
        assert "14.99" not in record.get_text_payload()

    def test_price_period_reaches_the_llm(self):
        assert '"price_as_of": "2023"' in build_context([map_row(row()).to_payload()])["context"]


# ── Build ──────────────────────────────────────────────────
METADATA = [
    row(),
    row(parent_asin="B000000002", title="Charger without a price", price="None"),
    row(parent_asin="B000000003", title="Charger nobody judged"),
    row(parent_asin="B000000004", title="Samsung Pad", price="39.99", details=json.dumps({"Brand": "SAMSUNG"})),
]
JUDGMENTS = [
    {"query_id": 1, "query": "wireless charger", "product_id": asin, "product_locale": locale, "esci_label": "E", "split": "test"}
    for asin, locale in [
        ("B000000001", "us"), ("B000000002", "us"), ("B000000003", "jp"), ("B000000004", "us"), ("B999999999", "us"),
    ]
]


def parquet_bytes(rows):
    sink = pyarrow.BufferOutputStream()
    parquet.write_table(pyarrow.Table.from_pylist(rows), sink)
    return sink.getvalue().to_pybytes()


@pytest.fixture
def server(monkeypatch):
    """Requested URLs, and a set of URL fragments that should fail."""
    electronics, judgments = parquet_bytes(METADATA), parquet_bytes(JUDGMENTS)
    phones = parquet_bytes([row(parent_asin="X")])
    monkeypatch.setattr(download_electronics, "METADATA_SHA256", {
        "Electronics": (hashlib.sha256(electronics).hexdigest(),),
        "Cell_Phones_and_Accessories": (hashlib.sha256(phones).hexdigest(),),
    })
    monkeypatch.setattr(download_electronics, "ESCI_SHA256", hashlib.sha256(judgments).hexdigest())
    requests, broken = [], set()
    real_client = httpx.Client

    def handler(request):
        url = str(request.url)
        requests.append(url)
        if any(fragment in url for fragment in broken):
            return httpx.Response(404)
        if "esci-data" in url:
            return httpx.Response(200, content=judgments)
        return httpx.Response(200, content=electronics if "raw_meta_Electronics" in url else phones)

    monkeypatch.setattr(
        download_electronics.httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(handler)),
    )
    return requests, broken


class TestBuild:
    def test_keeps_priced_and_judged_products_with_their_judgments(self, server, tmp_path):
        download_electronics.build(tmp_path)
        products = [p["parent_asin"] for p in download_electronics.read_jsonl(tmp_path / "products.jsonl")]
        judged = [j["product_id"] for j in download_electronics.read_jsonl(tmp_path / "judgments.jsonl")]
        assert products == judged == ["B000000001", "B000000004"]
        manifest = download_electronics.read_manifest(tmp_path)
        assert manifest["files"]["products.jsonl"]["records"] == 2
        assert manifest["sources"]["amazon_reviews_2023"]["license"] is None
        assert not list(tmp_path.rglob("Electronics-*.parquet"))  # large files are not kept

    def test_interrupted_build_continues_and_finished_build_is_not_repeated(self, server, tmp_path):
        requests, broken = server
        broken.add("Cell_Phones")
        with pytest.raises(download_electronics.DownloadError):
            download_electronics.build(tmp_path)
        assert download_electronics.read_manifest(tmp_path) is None
        broken.clear()
        requests.clear()
        download_electronics.build(tmp_path)
        assert len(requests) == 1 and "Cell_Phones" in requests[0]
        download_electronics.build(tmp_path)
        assert len(requests) == 1

    def test_sources_are_pinned(self):
        files = download_electronics.metadata_files()
        assert len(files) == 17 and len({checksum for _, _, checksum in files}) == 17
        assert all(len(checksum) == 64 for _, _, checksum in files)


# ── Ingestion ──────────────────────────────────────────────
@pytest.fixture
def qdrant(server, tmp_path, monkeypatch):
    client = QdrantClient(location=":memory:")
    monkeypatch.setattr(ingest, "get_client", lambda: client)
    monkeypatch.setattr(ingest, "ProductEmbedder", FakeEmbedder)
    monkeypatch.setattr(ingest, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(ingest, "DEFAULT_CACHE_PATH", tmp_path / "cache.sqlite3")
    monkeypatch.setattr(sys, "argv", ["ingest", "--dataset", "electronics", "--data-dir", str(tmp_path / "data")])
    download_electronics.build(tmp_path / "data")
    yield client
    client.close()


class TestIngestion:
    def test_loads_into_its_own_collection(self, qdrant, tmp_path):
        ingest.main()
        assert [c.name for c in qdrant.get_collections().collections] == [ELECTRONICS_COLLECTION]
        marker = pipeline.read_marker(qdrant.get_collection(ELECTRONICS_COLLECTION))
        assert (marker["dataset"], marker["status"], marker["points"]) == ("electronics", "complete", 2)
        report = json.loads(next((tmp_path / "reports").glob("ingestion_run_electronics_*")).read_text(encoding="utf-8"))
        assert report["validation"]["counts"] == {"source": 2, "valid": 2, "rejected": 0, "duplicate": 0}
        assert report["price"] == {"synthetic": False, "as_of": "2023"}

    @pytest.mark.parametrize("filters,titles", [
        ({"brand": "samsung"}, ["Samsung Pad"]), ({"brand": "SAMSUNG"}, ["Samsung Pad"]),
        ({"max_price": 24.99}, ["Yootech Wireless Charger & Stand"]), ({"brand": "sam"}, []),
    ])
    def test_price_and_brand_filters(self, qdrant, filters, titles):
        ingest.main()
        points, _ = qdrant.scroll(ELECTRONICS_COLLECTION, scroll_filter=build_product_filter(ProductFilters(**filters)))
        assert [p.payload["title"] for p in points] == titles

    def test_modified_or_missing_data_is_refused(self, qdrant, tmp_path):
        (tmp_path / "data" / "products.jsonl").write_text("{}")
        with pytest.raises(SystemExit) as exc:
            ingest.main()
        assert exc.value.code == 1 and not qdrant.collection_exists(ELECTRONICS_COLLECTION)


# ── Price limits in questions ──────────────────────────────
@pytest.mark.parametrize("query,expected", [
    ("wireless charger under $25", (None, 24.99)),
    ("wireless charger below 25 dollars", (None, 24.99)),
    ("laptop less than $1,200", (None, 1199.99)),
    ("headphones up to $99.50.", (None, 99.5)),
    ("no more than $40 for a mouse", (None, 40)),
    ("camera over $500", (500.01, None)),
    ("at least 30 usd", (30, None)),
    ("tv between $200 and $400", (200, 400)),
    ("tv from 200 to 400 dollars", (200, 400)),
    ("over $20 and under $50", (20.01, 49.99)),
    ("monitor between $400 and $200", (None, None)),
    ("over $50 under $20", (None, None)),
    ("laptop under 5 lbs", (None, None)),
    ("over 10 hours battery", (None, None)),
    ("under 25", (None, None)),
    ("$25 wireless charger", (None, None)),
    ("laptop under $2k", (None, None)),
    ("more than a speaker", (None, None)),
])
def test_price_limits(query, expected):
    assert price_limits(query) == expected


def test_price_limits_apply_only_to_real_prices_and_never_replace_explicit_ones():
    query = "charger under $25"
    assert add_price_limits(query, None, WANDS_COLLECTION) is None
    assert add_price_limits(query, None, ELECTRONICS_COLLECTION).max_price == 24.99
    explicit = ProductFilters(max_price=10)
    assert add_price_limits(query, explicit, ELECTRONICS_COLLECTION) is explicit
    combined = add_price_limits(query, ProductFilters(brand="Anker"), ELECTRONICS_COLLECTION)
    assert (combined.brand, combined.max_price) == ("Anker", 24.99)


# ── Choosing a catalog ─────────────────────────────────────
@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(settings, "COLLECTION_NAME", WANDS_COLLECTION)
    app.state.search_service, app.state.cache_service, app.state.llm_service = AsyncMock(), AsyncMock(), AsyncMock()
    app.state.search_service.search.return_value = [{"id": "1", "title": "Pad", "price": 9.99, "score": 0.9, "price_as_of": "2023"}]
    app.state.cache_service.lookup.return_value = {"cache_key": "k", "cache_hit": False}
    app.state.cache_service.client.incr.return_value = 1
    app.state.llm_service.generate_answer.return_value = ("The pad costs $9.99.", True)
    return TestClient(app)


class TestCatalogChoice:
    @pytest.mark.parametrize("endpoint", ["search", "ask"])
    @pytest.mark.parametrize("body,collection,max_price", [
        ({}, WANDS_COLLECTION, None), ({"catalog": "furniture"}, WANDS_COLLECTION, None),
        ({"catalog": "electronics"}, ELECTRONICS_COLLECTION, 24.99),
    ])
    def test_request_selects_the_collection(self, api, endpoint, body, collection, max_price):
        response = api.post(f"/api/v1/{endpoint}", json={"q": "charger under $25", **body})
        assert response.status_code == 200
        call = app.state.search_service.search.call_args.kwargs
        assert call["collection"] == collection
        assert (response.json()["applied_filters"] or {}).get("max_price") == max_price
        if endpoint == "ask":
            assert app.state.cache_service.lookup.call_args.kwargs["collection"] == collection
            assert response.json()["retrieved_products"][0]["price_as_of"] == "2023"

    def test_unknown_catalog_is_rejected(self, api):
        assert api.post("/api/v1/search", json={"q": "x", "catalog": "ecommerce_wands"}).status_code == 422

    def test_catalog_that_is_not_loaded_is_explained(self, api):
        app.state.search_service.search.side_effect = CatalogNotLoaded()
        response = api.post("/api/v1/search", json={"q": "x", "catalog": "electronics"})
        assert response.status_code == 503 and "not been loaded" in response.json()["detail"]

    def test_answers_are_cached_per_catalog(self):
        assert config_fingerprint(WANDS_COLLECTION) != config_fingerprint(ELECTRONICS_COLLECTION)
        assert config_fingerprint() == config_fingerprint(settings.COLLECTION_NAME)

    @pytest.mark.parametrize("reachable,error", [(True, CatalogNotLoaded), (False, DependencyUnavailable)])
    async def test_missing_collection_is_told_apart_from_an_outage(self, reachable, error):
        service = ProductSearchService.__new__(ProductSearchService)
        service.client = AsyncMock()
        service.client.get_collection.side_effect = ConnectionError
        service.client.collection_exists.side_effect = None if reachable else ConnectionError
        service.client.collection_exists.return_value = False
        with pytest.raises(DependencyUnavailable) as raised:
            await service.search("x", collection=ELECTRONICS_COLLECTION)
        assert type(raised.value) is error

    def test_only_loaded_catalogs_are_listed(self, api):
        service = ProductSearchService.__new__(ProductSearchService)
        service.client = AsyncMock()
        service.client.get_collections.return_value = models.CollectionsResponse(collections=[
            models.CollectionDescription(name=name) for name in (WANDS_COLLECTION, ELECTRONICS_COLLECTION, "other")
        ])
        app.state.search_service = service
        assert api.get("/api/v1/catalogs").json() == {"catalogs": [
            {"name": "furniture", "is_default": True}, {"name": "electronics", "is_default": False},
        ]}


@pytest.mark.parametrize("answer,expected", [
    ("$5 or $6", r"\$5 or \$6"), (r"\$5", r"\$5"), ("| a<br>b<BR/> c |", "| a b c |"), ("plain", "plain"),
])
def test_answer_is_safe_to_render_as_markdown(answer, expected):
    assert answer_markdown(answer) == expected
