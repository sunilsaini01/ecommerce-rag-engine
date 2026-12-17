"""Retrieval benchmark: graded metrics, rating files and the collection check."""

import hashlib
import json
import math

import pytest

from src.evaluation import retrieval_benchmark as bench
from src.evaluation.retrieval_benchmark import BenchmarkError, Case
from src.ingestion import download_electronics, download_wands

GAINS = {"a": 1.0, "b": 0.5, "c": 0.0}


class TestMetrics:
    def test_graded_ndcg_by_hand(self):
        # DCG = 0.5 + 1/log2(3); ideal = 1 + 0.5/log2(3)
        expected = (0.5 + 1 / math.log2(3)) / (1 + 0.5 / math.log2(3))
        assert bench.graded_ndcg(["b", "a"], GAINS, 10) == pytest.approx(expected)

    def test_unrated_products_gain_nothing_and_cutoff_applies(self):
        assert bench.graded_ndcg(["x", "y", "a"], GAINS, 2) == 0.0

    def test_no_relevant_product_is_undefined(self):
        assert bench.graded_ndcg(["a"], {"a": 0.0}, 10) is None

    def test_best_possible_reorders_the_candidates(self):
        assert bench.best_possible_ndcg(["x", "b", "a"], GAINS, 10) == 1.0
        assert bench.best_possible_ndcg(["x", "b"], GAINS, 10) < 1.0

    def test_rated_only_empty_ranking_is_random_order(self):
        # Every position gets the average gain, 0.5.
        ideal = 1 + 0.5 / math.log2(3)
        expected = 0.5 * (1 + 1 / math.log2(3) + 0.5) / ideal
        assert bench.rated_only_ndcg([], GAINS, 10) == pytest.approx(expected)

    def test_rated_only_unreturned_products_share_last_place(self):
        perfect = bench.rated_only_ndcg(["a", "b", "c"], GAINS, 10)
        assert perfect == 1.0
        assert bench.rated_only_ndcg(["a"], GAINS, 10) == pytest.approx(
            (1 + 0.25 / math.log2(3) + 0.25 / 2) / (1 + 0.5 / math.log2(3)))

    def test_rated_only_needs_different_ratings(self):
        assert bench.rated_only_ndcg(["a"], {"a": 1.0, "b": 1.0}, 10) is None

    def test_score_uses_exact_matches_for_hit_and_mrr(self):
        scores = bench.score(["b", "x", "a"], Case("1", "q", GAINS))
        assert scores["hit_at_5"] == 1.0
        assert scores["mrr_at_10"] == pytest.approx(1 / 3)
        assert scores["recall_at_10"] == 1.0
        assert scores["rated_at_10"] == pytest.approx(2 / 3)

    def test_paired_difference(self):
        result = bench.paired_difference([1.0, 1.0, None], [0.5, 0.5, 0.0])
        assert result == {"mean": 0.5, "ci95": [0.5, 0.5]}
        assert bench.paired_difference([None], [1.0]) == {"mean": None, "ci95": None}


def _write(path, text, files, name):
    path.write_text(text, encoding="utf-8")
    files[name] = (name, hashlib.sha256(path.read_bytes()).hexdigest())


class TestRatings:
    def test_wands(self, tmp_path, monkeypatch):
        files = dict(download_wands.FILES)
        _write(tmp_path / "query.csv", "query_id\tquery\tquery_class\n0\tbed\tBeds\n1\tlamp\tLamps\n", files, "query.csv")
        _write(tmp_path / "label.csv", "id\tquery_id\tproduct_id\tlabel\n"
               "0\t0\t10\tExact\n1\t0\t11\tPartial\n2\t0\t11\tIrrelevant\n3\t1\t12\tIrrelevant\n", files, "label.csv")
        monkeypatch.setattr(download_wands, "FILES", files)
        cases, revision = bench.load_wands(tmp_path)
        assert revision == download_wands.REVISION
        # Conflicting ratings keep the lowest; a query with nothing relevant is left out.
        assert cases == [Case("0", "bed", {"10": 1.0, "11": 0.0})]

    def test_wands_refuses_changed_files(self, tmp_path):
        (tmp_path / "query.csv").write_text("changed", encoding="utf-8")
        (tmp_path / "label.csv").write_text("changed", encoding="utf-8")
        with pytest.raises(BenchmarkError, match="missing or changed"):
            bench.load_wands(tmp_path)

    def test_electronics_keeps_queries_with_enough_ratings_and_an_exact_match(self, tmp_path, monkeypatch):
        rows = [{"query_id": 1, "query": "usb cable", "product_id": f"P{i}", "esci_label": label, "split": "test"}
                for i, label in enumerate("ESCII")]
        rows += [{"query_id": 2, "query": "few", "product_id": "P9", "esci_label": "E", "split": "test"}]
        rows += [{"query_id": 3, "query": "no exact", "product_id": f"Q{i}", "esci_label": "S", "split": "test"}
                 for i in range(5)]
        (tmp_path / "judgments.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        monkeypatch.setattr(download_electronics, "read_manifest", lambda _: {"revision": "rev"})
        cases, revision = bench.load_electronics(tmp_path)
        assert revision == "rev"
        assert cases == [Case("1", "usb cable", {"P0": 1.0, "P1": 0.1, "P2": 0.01, "P3": 0.0, "P4": 0.0})]

    def test_electronics_needs_a_complete_build(self, tmp_path):
        with pytest.raises(BenchmarkError, match="No complete catalog"):
            bench.load_electronics(tmp_path)


class TestCollectionCheck:
    MARKER = {"dataset": "wands", "revision": "r1", "scope": "full", "status": "complete", "points": 10}

    def test_complete_catalog_passes(self):
        bench.check_marker(self.MARKER, "wands", "r1", 10)

    @pytest.mark.parametrize("change", [
        {"dataset": "electronics"}, {"revision": "r0"}, {"scope": "limited"}, {"status": "in_progress"}, {"points": 9},
    ])
    def test_anything_else_is_refused(self, change):
        with pytest.raises(BenchmarkError, match="does not hold the complete"):
            bench.check_marker({**self.MARKER, **change}, "wands", "r1", 10)

    def test_count_must_match_the_collection(self):
        with pytest.raises(BenchmarkError, match="points is 10, expected 11"):
            bench.check_marker(self.MARKER, "wands", "r1", 11)

    def test_missing_marker_is_refused(self):
        with pytest.raises(BenchmarkError):
            bench.check_marker(None, "wands", "r1", 10)


class FakeService:
    """Dense finds b then a, sparse finds a then x; the filter, when given,
    keeps only the rated products."""

    def __init__(self):
        self.filters = []

    async def _vectorize_query(self, query):
        return [0.0], {"indices": [], "values": []}

    async def _dense_query(self, vector, limit, query_filter, collection):
        self.filters.append(query_filter)
        return [{"id": 1, "payload": {"id": i}} for i in ("b", "a")]

    async def _sparse_query(self, vector, limit, query_filter, collection):
        ids = ["a"] if query_filter else ["a", "x"]
        return [{"id": 1, "payload": {"id": i}} for i in ids]

    async def _native_fusion_search(self, dense, sparse, limit, query_filter, collection):
        hits = [{"id": "a", "score": 2}, {"id": "b", "score": 1}, {"id": "x", "score": 0.5}]
        return hits[:2] if query_filter else hits


@pytest.mark.asyncio
async def test_evaluate_case_scores_each_method_and_ranks_rated_products_separately():
    service = FakeService()
    row = await bench.evaluate_case(service, Case("1", "lamp", GAINS), "ecommerce_electronics", rated_only=True)
    assert row["methods"]["hybrid"]["ndcg_at_10"] == 1.0
    assert row["methods"]["dense"]["mrr_at_10"] == 0.5
    assert row["top_10"] == ["a", "b", "x"]
    assert row["rated_only"]["sparse"] < row["rated_only"]["hybrid"] == 1.0
    assert service.filters[0] is None
    assert service.filters[1].must[0].has_id  # rated-only search is restricted to the rated products


@pytest.mark.asyncio
async def test_price_limits_in_the_question_are_applied_where_prices_are_real():
    service = FakeService()
    row = await bench.evaluate_case(service, Case("1", "lamp under $25", GAINS), "ecommerce_electronics", False)
    assert row["price_limited"] and service.filters[0].must[0].range.lte == 24.99
    row = await bench.evaluate_case(service, Case("1", "lamp under $25", GAINS), "ecommerce_wands", False)
    assert not row["price_limited"] and service.filters[-1] is None
