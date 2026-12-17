"""WANDS through the real CLI: SQLite cache, in-memory Qdrant, run report."""

import csv
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import grpc
import numpy as np
import pytest
from loguru import logger
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from config.settings import settings
from src.backend.services.cache import config_fingerprint
from src.backend.services.search import ProductSearchService
from src.ingestion import ingest, pipeline, wands
from src.ingestion.embedding_cache import EmbeddingCache, decode_dense, decode_sparse, encode_dense, encode_sparse
from src.ingestion.wands import EXPECTED_COLUMNS
from tests.helpers import FakeEmbedder, collection_info
from tests.helpers import wands_row as row

COLLECTION = ingest.WANDS_COLLECTION


class Env:
    def __init__(self, tmp_path, client, monkeypatch):
        self.client, self.monkeypatch = client, monkeypatch
        self.data_dir, self.reports = tmp_path / "wands", tmp_path / "reports"
        self.cache = tmp_path / "cache.sqlite3"
        self.data_dir.mkdir()

    def write(self, rows):
        path = self.data_dir / "product.csv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(EXPECTED_COLUMNS)
            writer.writerows([r[c] for c in EXPECTED_COLUMNS] for r in rows)
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        self.monkeypatch.setitem(wands.FILES, "product.csv", ("dataset/product.csv", checksum))

    def run(self, *args):
        """(exit code, report)"""
        before = set(self.reports.glob("ingestion_run_*"))
        FakeEmbedder.texts = []
        self.monkeypatch.setattr(sys, "argv", [
            "ingest", "--dataset", "wands", "--data-dir", str(self.data_dir), "--batch-size", "2", *args,
        ])
        code = 0
        try:
            ingest.main()
        except SystemExit as exc:
            code = exc.code
        new = set(self.reports.glob("ingestion_run_*")) - before
        assert len(new) == 1
        return code, json.loads(new.pop().read_text(encoding="utf-8"))

    def count(self, collection=COLLECTION):
        return self.client.count(collection, exact=True).count

    def points(self):
        return self.client.scroll(COLLECTION, with_vectors=True)[0]

    def marker(self, collection=COLLECTION):
        return pipeline.read_marker(self.client.get_collection(collection))


def assert_same_points(actual, expected):
    """Approximate only for dense values: the in-memory client normalizes
    vectors again on update, which can move the last float32 digit."""
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert (a.id, a.payload, a.vector["sparse"]) == (b.id, b.payload, b.vector["sparse"])
        assert np.allclose(a.vector["dense"], b.vector["dense"], atol=1e-6)


def products(n):
    return [row(product_id=str(i), product_name=f"product number {i}") for i in range(n)]


@pytest.fixture
def env(tmp_path, monkeypatch):
    client = QdrantClient(location=":memory:")
    monkeypatch.setattr(ingest, "get_client", lambda: client)
    monkeypatch.setattr(ingest, "ProductEmbedder", FakeEmbedder)
    monkeypatch.setattr(ingest, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(ingest, "DEFAULT_CACHE_PATH", tmp_path / "cache.sqlite3")
    monkeypatch.setattr(pipeline.time, "sleep", lambda _: None)
    env = Env(tmp_path, client, monkeypatch)
    env.write(products(5))
    yield env
    client.close()


class TestFullRun:
    def test_report_marker_and_points(self, env):
        code, report = env.run()
        assert code == 0
        assert (report["status"], report["scope"], report["full_catalog_indexed"]) == ("completed", "full", True)
        assert report["validation"]["counts"] == {"source": 5, "valid": 5, "rejected": 0, "duplicate": 0}
        assert report["this_run"] == {
            "selected": 5, "embedded": 5, "uploaded": 5, "verified_in_qdrant": 5,
            "upsert_retries": 0, "failed_operations": 0,
        }
        assert report["collection"]["name"] == COLLECTION
        assert (report["collection"]["points_total"], report["collection"]["points_not_in_this_run"]) == (5, 0)
        assert report["collection"]["sparse"]["modifier"] == "idf"
        assert report["provenance"]["files"]["product.csv"]["sha256"] == wands.FILES["product.csv"][1]
        assert report["price"]["synthetic"] is True and "not Wayfair prices" in report["price"]["disclosure"]
        assert report["configuration"]["embedding_text"]["version"] == wands.EMBEDDING_TEXT_VERSION
        assert env.marker()["status"] == "complete" and env.marker()["scope"] == "full"
        assert env.client.retrieve(COLLECTION, [3])[0].payload["title"] == "product number 3"

    def test_repeat_reuses_cache_and_changes_nothing(self, env):
        env.run()
        before = env.points()
        code, report = env.run()
        assert code == 0 and FakeEmbedder.texts == []
        assert report["embedding_cache"]["dense"] == {"hits": 5, "misses": 0, "corrupt": 0, "computed": 0}
        assert env.count() == 5
        assert_same_points(env.points(), before)

    def test_bad_rows_and_cross_batch_duplicates_are_rejected_and_reported(self, env):
        env.write([
            *products(5), row(product_id="0", product_name="a later duplicate"),
            *(row(product_id=f"1{i}", product_name="") for i in range(7)),
        ])
        code, report = env.run()
        assert code == 0
        assert report["validation"]["counts"] == {"source": 13, "valid": 5, "rejected": 8, "duplicate": 1}
        rejections = report["validation"]["rejections"]
        assert rejections["duplicate_product_id"]["examples"][0]["data_row"] == 6
        assert rejections["missing_title"]["count"] == 7 and len(rejections["missing_title"]["examples"]) == 5
        assert env.client.retrieve(COLLECTION, [0])[0].payload["title"] == "product number 0"

    def test_leftover_products_are_reported(self, env):
        env.run()
        env.write(products(3))
        _, report = env.run()
        assert report["status"] == "completed"
        assert report["collection"]["points_not_in_this_run"] == 2


class TestLimitedRun:
    def test_goes_elsewhere_and_is_labelled(self, env):
        code, report = env.run("--limit", "3")
        limited = COLLECTION + ingest.LIMITED_SUFFIX
        assert code == 0
        assert (report["scope"], report["limit"], report["full_catalog_indexed"]) == ("limited", 3, False)
        assert report["validation"]["counts"]["source"] == 5  # the whole source is still validated
        assert report["this_run"]["uploaded"] == env.count(limited) == 3
        assert env.marker(limited)["scope"] == "limited"
        assert not env.client.collection_exists(COLLECTION)

    def test_cannot_touch_a_full_collection(self, env):
        env.run()
        code, report = env.run("--limit", "3", "--collection", COLLECTION)
        assert code == 1 and "full load" in report["error"]
        assert env.marker()["scope"] == "full"

    def test_full_run_can_complete_a_limited_collection(self, env):
        env.run("--limit", "2", "--collection", COLLECTION)
        code, report = env.run()
        assert code == 0 and report["embedding_cache"]["dense"]["hits"] == 2
        assert env.marker()["scope"] == "full" and env.count() == 5

    @pytest.mark.parametrize("scope,status,warned", [
        ("full", "complete", False), ("limited", "complete", True), ("full", "in_progress", True),
    ])
    async def test_application_warns_about_incomplete_collections(self, env, monkeypatch, scope, status, warned):
        env.run()
        pipeline.set_marker(env.client, pipeline.Target(COLLECTION, "wands", scope, None, "x"), status)
        monkeypatch.setattr(settings, "COLLECTION_NAME", COLLECTION)

        class Client:
            async def get_collection(self, name):
                return env.client.get_collection(name)

        service = ProductSearchService.__new__(ProductSearchService)
        service.client = Client()
        messages = []
        sink = logger.add(messages.append, level="WARNING")
        await service._verify_schema()
        logger.remove(sink)
        assert any("complete catalog" in message for message in messages) is warned


    @pytest.mark.parametrize("marker", ["text", ["list"], 5])
    async def test_malformed_marker_does_not_break_search(self, marker):
        class Client:
            async def get_collection(self, name):
                info = collection_info()
                info.config.metadata = {"ingestion": marker}
                return info

        service = ProductSearchService.__new__(ProductSearchService)
        service.client = Client()
        await service._verify_schema()
        assert service._verified == {settings.COLLECTION_NAME}


class TestInterruption:
    @pytest.mark.parametrize("failure,expected_code,status", [
        (KeyboardInterrupt(), 130, "interrupted"), (ConnectionError(), 1, "failed"),
    ])
    def test_resumes_without_recomputing(self, env, monkeypatch, failure, expected_code, status):
        upsert, calls = env.client.upsert, []

        def flaky(**kwargs):
            calls.append(1)
            if len(calls) > 1:
                raise failure
            return upsert(**kwargs)

        monkeypatch.setattr(env.client, "upsert", flaky)
        code, report = env.run()
        assert code == expected_code
        assert (report["status"], report["full_catalog_indexed"]) == (status, False)
        assert report["this_run"]["uploaded"] == 2 and report["this_run"]["embedded"] == 4
        assert env.marker()["status"] == "in_progress"

        monkeypatch.setattr(env.client, "upsert", upsert)
        code, report = env.run()
        assert code == 0 and env.count() == 5
        assert len(FakeEmbedder.texts) == 1  # only the product never embedded before
        assert report["embedding_cache"]["dense"]["hits"] == 4
        assert env.marker()["status"] == "complete"

    def test_lost_points_are_not_reported_as_success(self, env, monkeypatch):
        monkeypatch.setattr(env.client, "upsert", lambda **kwargs: None)
        code, report = env.run()
        assert code == 1 and report["status"] == "failed"
        assert "found in Qdrant 0" in report["error"]


class _RpcError(grpc.RpcError):
    def __init__(self, code):
        self._code = code

    def code(self):
        return self._code


class TestRetries:
    @pytest.mark.parametrize("exc,retryable", [
        (ConnectionError(), True),
        (TimeoutError(), True),
        (ResponseHandlingException(OSError()), True),
        (_RpcError(grpc.StatusCode.UNAVAILABLE), True),
        (_RpcError(grpc.StatusCode.INVALID_ARGUMENT), False),
        (UnexpectedResponse(503, "", b"", {}), True),
        (UnexpectedResponse(400, "", b"", {}), False),
        (ValueError(), False),
    ])
    def test_classification(self, exc, retryable):
        assert pipeline.is_retryable(exc) is retryable

    def test_transient_failure_recovers_and_is_counted(self, env, monkeypatch):
        upsert, failures = env.client.upsert, [ConnectionError(), ConnectionError()]

        def flaky(**kwargs):
            if failures:
                raise failures.pop()
            return upsert(**kwargs)

        monkeypatch.setattr(env.client, "upsert", flaky)
        code, report = env.run()
        assert code == 0 and report["this_run"]["upsert_retries"] == 2

    def test_transient_failures_after_the_upload_recover(self, env, monkeypatch):
        failing = {"count", "update_collection"}

        def fail_once_after_upload(name):
            original = getattr(env.client, name)

            def call(*args, **kwargs):
                if name in failing and env.client.collection_exists(COLLECTION) and len(env.client.scroll(COLLECTION)[0]) == 5:
                    failing.remove(name)
                    raise ConnectionError
                return original(*args, **kwargs)

            monkeypatch.setattr(env.client, name, call)

        fail_once_after_upload("count")
        fail_once_after_upload("update_collection")
        code, report = env.run()
        assert code == 0 and not failing
        assert report["status"] == "completed" and env.marker()["status"] == "complete"

    @pytest.mark.parametrize("error,attempts", [(ConnectionError(), pipeline.MAX_ATTEMPTS), (ValueError("bad"), 1)])
    def test_only_transient_errors_are_retried_and_only_so_often(self, error, attempts, monkeypatch):
        monkeypatch.setattr(pipeline.time, "sleep", lambda _: None)
        calls, stats = [], pipeline.RunStats()

        def fail():
            calls.append(1)
            raise error

        with pytest.raises(type(error)):
            pipeline.with_retries(fail, stats.operations, "Test")
        assert len(calls) == attempts
        assert stats.operations == {"retries": attempts - 1, "failed_operations": 1}


class TestEmbeddingCache:
    def test_changed_text_is_recomputed(self, env):
        env.run()
        env.write([row(product_id="0", product_name="renamed"), *products(5)[1:]])
        env.run()
        assert len(FakeEmbedder.texts) == 1 and "renamed" in FakeEmbedder.texts[0]
        assert env.client.retrieve(COLLECTION, [0])[0].payload["title"] == "renamed"

    def test_changing_only_a_rating_reuses_the_embedding_but_updates_the_payload(self, env):
        env.run()
        env.write([{**products(1)[0], "average_rating": "1.0"}, *products(5)[1:]])
        env.run()
        assert FakeEmbedder.texts == []
        assert env.client.retrieve(COLLECTION, [0])[0].payload["rating"] == 1.0

    @pytest.mark.parametrize("operation", ["get", "put"])
    def test_cache_failure_does_not_stop_the_run(self, env, monkeypatch, operation):
        def fail(*args):
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(EmbeddingCache, operation, fail)
        code, report = env.run()
        assert code == 0 and env.count() == 5
        assert "disk I/O error" in report["embedding_cache_error"]

    @pytest.mark.parametrize("kind,dense_recomputed", [("dense", 5), ("sparse", 0)])
    def test_model_change_invalidates_only_that_model(self, env, monkeypatch, kind, dense_recomputed):
        env.run()
        identities = pipeline.embedding_identities()
        identities[kind]["model"] = "another-model"
        monkeypatch.setattr(pipeline, "embedding_identities", lambda: identities)
        code, report = env.run()
        assert code == 1 and "different configuration" in report["error"]
        assert env.marker()["status"] == "complete"
        code, report = env.run("--rebuild")
        assert code == 0
        assert len(FakeEmbedder.texts) == dense_recomputed
        assert report["embedding_cache"][kind]["computed"] == 5

    @pytest.mark.parametrize("statement", [
        "UPDATE embeddings SET data = zeroblob(length(data))",
        "UPDATE embeddings SET data = substr(data, 1, 10)",
    ])
    def test_corrupt_entries_are_recomputed_and_repaired(self, env, statement):
        env.run()
        before = env.points()
        db = sqlite3.connect(env.cache)
        with db:
            db.execute(statement)
        db.close()
        code, report = env.run()
        assert code == 0
        assert report["embedding_cache"]["dense"] == {"hits": 0, "misses": 5, "corrupt": 5, "computed": 5}
        assert_same_points(env.points(), before)
        assert env.run()[1]["embedding_cache"]["dense"]["hits"] == 5

    def test_unreadable_cache_file_is_set_aside(self, env):
        env.cache.write_bytes(b"this is not a database" * 100)
        assert env.run()[0] == 0
        assert len(list(env.cache.parent.glob("cache.sqlite3.corrupt-*"))) == 1

    def test_no_cache_neither_reads_nor_writes(self, env):
        assert env.run("--no-cache")[0] == 0
        assert not env.cache.exists()
        env.run()
        env.run("--no-cache")
        assert len(FakeEmbedder.texts) == 5

    def test_identical_texts_are_computed_once(self, env):
        env.write([row(product_id=str(i)) for i in range(4)])
        _, report = env.run()
        assert len(FakeEmbedder.texts) == 1
        assert report["embedding_cache"]["dense"] == {"hits": 2, "misses": 2, "corrupt": 0, "computed": 1}

    def test_validation_rules(self):
        unit = np.ones(384) / np.sqrt(384)
        assert decode_dense(encode_dense(unit), 384).tolist() == np.float32(unit).tolist()
        for bad in (unit[:10], unit * 2, np.full(384, np.nan)):
            with pytest.raises(ValueError):
                decode_dense(encode_dense(bad), 384)
        vector = {"indices": [5, 2**31 - 1], "values": [1.5, 0.5]}
        assert decode_sparse(encode_sparse(vector)) == vector
        for bad in ({"indices": [1, 1], "values": [1, 1]}, {"indices": [1], "values": [-1]}):
            with pytest.raises(ValueError):
                decode_sparse(encode_sparse(bad))


class TestCollectionProtection:
    def test_second_run_on_the_same_collection_is_refused(self, env):
        with pipeline.collection_lock(COLLECTION, env.cache.parent):
            code, report = env.run()
            assert code == 1 and "already running" in report["error"]
            assert not env.client.collection_exists(COLLECTION)
            assert env.run("--limit", "2")[0] == 0  # goes to another collection
        assert env.run()[0] == 0

    def test_wands_never_touches_an_unmarked_collection(self, env):
        env.client.create_collection(
            "shop", vectors_config=pipeline.dense_vectors_config(),
            sparse_vectors_config=pipeline.sparse_vectors_config(),
        )
        env.client.upsert("shop", [models.PointStruct(id=1, payload={"id": "1"}, vector={"dense": [1.0] * 384})])
        code, report = env.run("--collection", "shop")
        assert code == 1 and "unknown origin" in report["error"]
        assert env.count("shop") == 1

    @pytest.mark.parametrize("extra,expected_code,points", [
        ([], 1, 5), (["--rebuild"], 1, 5), (["--rebuild", "--collection", COLLECTION], 0, 39),
    ])
    def test_sample_replaces_wands_only_when_named_explicitly(self, env, monkeypatch, extra, expected_code, points):
        """COLLECTION_NAME points at WANDS once the application uses it."""
        env.run()
        monkeypatch.setattr(settings, "COLLECTION_NAME", COLLECTION)
        monkeypatch.setattr(sys, "argv", ["ingest", "--catalog-version", "t", *extra])
        code = 0
        try:
            ingest.main()
        except SystemExit as exc:
            code = exc.code
        assert (code, env.count()) == (expected_code, points)

    def test_rebuild_removes_leftovers_and_keeps_the_cache(self, env):
        env.run()
        env.write(products(3))
        code, _ = env.run("--rebuild")
        assert (code, env.count(), FakeEmbedder.texts) == (0, 3, [])

    def test_incompatible_schema_is_refused(self, env):
        env.client.create_collection(COLLECTION, vectors_config={
            "dense": models.VectorParams(size=3, distance=models.Distance.COSINE),
        })
        code, report = env.run()
        assert code == 1 and "incompatible schema" in report["error"]


class TestSource:
    def test_source_changed_during_a_run_is_not_ingested(self, env):
        """The report's checksum must describe the products that were loaded."""
        source = wands.WandsSource(env.data_dir)
        (env.data_dir / "product.csv").write_text("changed")
        assert len(list(source.records())) == 5

    def test_validate_only_does_not_need_qdrant_or_models(self, env, monkeypatch):
        monkeypatch.setattr(ingest, "get_client", None)
        monkeypatch.setattr(ingest, "ProductEmbedder", None)
        code, report = env.run("--validate-only")
        assert code == 0
        assert (report["status"], report["full_catalog_indexed"]) == ("validated", False)
        assert report["this_run"]["uploaded"] == 0 and report["collection"]["name"] is None

    def test_queries_and_labels_are_not_needed(self, env):
        """Only product.csv exists here: the loader can't leak what it never opens."""
        assert [p.name for p in env.data_dir.iterdir()] == ["product.csv"]
        assert env.run()[0] == 0

    @pytest.mark.parametrize("damage,message", [
        (lambda path: path.unlink(), "download_wands"), (lambda path: path.write_text("changed"), "does not match"),
    ])
    def test_missing_or_modified_source_is_refused(self, env, damage, message):
        damage(env.data_dir / "product.csv")
        code, report = env.run()
        assert code == 1 and message in report["error"]
        assert not env.client.collection_exists(COLLECTION)

    @pytest.mark.parametrize("args", [
        ["--dataset", "wands", "--expect-count", "5"], ["--data-dir", "x"], ["--limit", "0"],
        ["--limit", "2", "--expect-count", "2"],
    ])
    def test_contradictory_options_are_rejected(self, monkeypatch, args):
        monkeypatch.setattr(sys, "argv", ["ingest", *args])
        with pytest.raises(SystemExit) as exc:
            ingest.main()
        assert exc.value.code == 2


def test_original_sample_command_still_works(env, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "ingest", "--data-path", "data/raw/products_100.json", "--catalog-version", "t",
        "--expect-count", "100", "--recreate",
    ])
    ingest.main()
    assert env.count(settings.COLLECTION_NAME) == 100
    assert (env.reports / "ingestion_report_t.json").exists()
    payload = env.client.retrieve(settings.COLLECTION_NAME, [210])[0].payload
    assert payload["price"] == 149.99 and "price_is_synthetic" not in payload
    assert env.marker(settings.COLLECTION_NAME)["dataset"] == "sample"


def test_switching_collection_separates_cached_answers(monkeypatch):
    monkeypatch.setattr(settings, "COLLECTION_NAME", "ecommerce_products")
    sample = config_fingerprint()
    monkeypatch.setattr(settings, "COLLECTION_NAME", COLLECTION)
    assert config_fingerprint() != sample


def test_downloads_and_cache_are_not_committed():
    ignored = Path(".gitignore").read_text(encoding="utf-8")
    assert "data/wands/" in ignored and "data/cache/" in ignored
