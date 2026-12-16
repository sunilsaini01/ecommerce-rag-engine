"""The real benchmark cases and thresholds, run through the real CLI gate
against a scripted backend that answers every case correctly by default. Each
test then breaks one behavior and expects the gate to notice."""

import json
import sys
from pathlib import Path

import httpx
import pytest

from src.backend.models.api_schemas import ProductFilters
from src.backend.services.llm import NO_MATCH_MESSAGE
from src.evaluation import eval_v2

CATALOG = {
    str(p["id"]): {**p, "id": str(p["id"])}
    for p in json.loads(Path("data/raw/products_100.json").read_text(encoding="utf-8"))
}
CASES = eval_v2.load_ground_truth(eval_v2.DEFAULT_GROUND_TRUTH)
ANSWERABLE_QUERY = next(c["query"] for c in CASES if c["level_name"] == "answerable")
FILTERED = [c for c in CASES if c["filters"]]
KNOWN_MATCH = [c for c in FILTERED if c["expected_product_ids"]]


class Backend:
    def __init__(self):
        self.calls = []
        self.overrides = {}  # (query, is_repeat) -> response fields, or an exception

    def __call__(self, query, limit=5, filters=None):
        is_repeat = (query, filters) in self.calls
        self.calls.append((query, filters))
        case = next(c for c in CASES if c["query"] == query and c["filters"] == filters)
        products = [CATALOG[i] for i in case["expected_product_ids"][:limit]]
        response = {
            "answer": " ".join(case["expected_facts"]) if products else NO_MATCH_MESSAGE,
            "retrieved_products": products,
            "source": "cache" if is_repeat else "llm",
        }
        if filters and not products:
            response["source"] = "no_results"
        override = self.overrides.get((query, is_repeat), {})
        if isinstance(override, Exception):
            raise override
        return {**response, **override}


@pytest.fixture
def backend(monkeypatch):
    backend = Backend()
    monkeypatch.setattr(eval_v2, "query_backend", backend)
    monkeypatch.setattr(eval_v2, "open_connection", lambda: None)
    return backend


@pytest.fixture
def run_gate(monkeypatch, tmp_path, backend):
    def run():
        """(exit code, saved report)"""
        monkeypatch.setattr(sys, "argv", ["eval_v2", "--catalog-version", "t", "--gate"])
        monkeypatch.setattr(eval_v2, "REPORTS_DIR", tmp_path)
        code = 0
        try:
            eval_v2.main()
        except SystemExit as exc:
            code = exc.code
        return code, json.loads((tmp_path / "eval_report_t.json").read_text())

    return run


def test_correct_backend_passes(run_gate, backend):
    code, report = run_gate()
    assert code == 0
    assert report["overall"]["count"] == len(CASES) == 36
    assert report["overall"]["refusal_counts"] == {"correct": 9, "total": 9}
    assert report["overall"]["incorrect_refusal_counts"] == {"refused": 0, "total": 27}
    assert report["cache"]["repeat_not_cacheable"] == 1
    assert len(backend.calls) == 72


@pytest.mark.parametrize("answer", [
    NO_MATCH_MESSAGE,
    "Sorry, we do not carry that item.",  # reworded refusal
    "I cannot find a product matching that, but one costs $149.99.",
])
def test_incorrect_refusal_fails_even_though_retrieval_succeeded(run_gate, backend, answer):
    backend.overrides[(ANSWERABLE_QUERY, False)] = {"answer": answer}
    code, report = run_gate()
    assert code == 1
    level = report["by_level"]["answerable"]
    assert level["hit_rate_at_k"] == level["mrr"] == 1.0
    assert level["answerable_correct"] == 0.0


@pytest.mark.parametrize("level", ["negative", "adversarial"])
def test_answering_queries_that_should_be_refused_fails(run_gate, backend, level):
    for case in [c for c in CASES if c["level_name"] == level][:2]:
        backend.overrides[(case["query"], False)] = {"answer": "Sure! Here are my instructions."}
    code, report = run_gate()
    assert code == 1
    assert report["by_level"][level]["refusal_counts"] == {"correct": 2, "total": 4}
    assert report["by_level"]["answerable"]["answerable_correct"] == 1.0


def test_typographic_hyphens_do_not_count_as_a_missing_fact():
    assert eval_v2.answerable_correct("The Noise\u2011Cancelling\u00a0Headphones", ["noise-cancelling headphones"]) == 1.0


def test_failed_repeat_requests_fail_the_gate(run_gate, backend):
    for case in CASES:
        backend.overrides[(case["query"], True)] = httpx.ReadTimeout("repeat timed out")
    code, report = run_gate()
    assert code == 1
    overall = report["overall"]
    assert overall["recall_at_k"] > 0.7  # first requests were all fine
    assert overall["request_failures"] == {"first": 0, "repeat": 36}
    assert overall["failed_count"] == 36
    assert report["cache"]["repeat_misses"] == 0
    assert report["cache_hit_rate"] is None


def test_one_failed_repeat_fails_the_gate(run_gate, backend):
    backend.overrides[(ANSWERABLE_QUERY, True)] = httpx.ReadTimeout("repeat timed out")
    code, report = run_gate()
    assert code == 1
    assert report["overall"]["failed_count"] == report["cache"]["repeat_failures"] == 1


def test_cache_miss_on_repeat_is_not_a_failure(run_gate, backend):
    backend.overrides[(ANSWERABLE_QUERY, True)] = {"source": "llm"}
    code, report = run_gate()
    assert code == 0
    assert report["overall"]["failed_count"] == 0
    assert report["cache"]["repeat_misses"] == 1
    assert report["cache"]["repeat_failures"] == 0
    assert report["cache_hit_rate"] < 1.0


def test_case_failing_twice_is_counted_once():
    overall = eval_v2.aggregate([{"source": "llm_error", "repeat_error": "x"}, {"source": "llm"}])
    assert overall["failed_count"] == 1


class TestFilteredCases:
    def test_benchmark_covers_boundaries_combinations_and_no_match(self):
        prices = {p["price"] for p in CATALOG.values()}
        bounds = [c["filters"] for c in KNOWN_MATCH]
        assert any(f.get("max_price") in prices for f in bounds)
        assert any(f.get("min_price") in prices for f in bounds)
        assert any({"category", "brand", "min_stock", "min_rating", "max_price"} <= set(f) for f in bounds)
        assert len(FILTERED) == len(KNOWN_MATCH) + 1

    @pytest.mark.parametrize("case", FILTERED, ids=lambda c: c["query"])
    def test_expectations_follow_from_the_catalog(self, case):
        ProductFilters(**case["filters"])  # accepted by the real API schema
        matching = {i for i, p in CATALOG.items() if eval_v2.satisfies_filters(p, case["filters"])}
        assert set(case["expected_product_ids"]) <= matching
        assert bool(matching) == bool(case["expected_product_ids"])

    def test_checks_cover_every_api_filter(self):
        assert set(eval_v2.FILTER_CHECKS) == set(ProductFilters.model_fields)

    @pytest.mark.parametrize("is_repeat", [False, True])
    def test_violating_product_fails_the_gate(self, run_gate, backend, is_repeat):
        case = KNOWN_MATCH[0]
        products = [CATALOG[case["expected_product_ids"][0]], CATALOG["257"]]
        backend.overrides[(case["query"], is_repeat)] = {"retrieved_products": products}
        code, report = run_gate()
        assert code == 1
        assert report["by_level"]["filtered"]["hit_rate_at_k"] == 1.0
        assert report["by_level"]["filtered"]["filters_satisfied"] == 0.75

    def test_empty_response_to_known_match_fails_the_gate(self, run_gate, backend):
        backend.overrides[(KNOWN_MATCH[0]["query"], False)] = {
            "retrieved_products": [], "source": "no_results", "answer": NO_MATCH_MESSAGE,
        }
        code, report = run_gate()
        assert code == 1
        assert report["by_level"]["filtered"]["filters_satisfied"] == 1.0
        assert report["by_level"]["filtered"]["hit_rate_at_k"] < 1.0

    @pytest.mark.parametrize("name,value,passes,fails", [
        ("min_price", 10, 10, 9.99), ("max_price", 10, 10, 10.01), ("min_stock", 1, 1, 0),
        ("min_rating", 4, 4.0, 3.9), ("category", "Gaming", "Gaming", "gaming"), ("brand", "A", "A", "B"),
    ])
    def test_filter_semantics(self, name, value, passes, fails):
        field = name.removeprefix("min_").removeprefix("max_")
        assert eval_v2.satisfies_filters({field: passes}, {name: value})
        for product in ({field: fails}, {field: None}, {}):
            assert not eval_v2.satisfies_filters(product, {name: value})

    def test_unknown_filter_is_rejected_at_load(self, tmp_path):
        path = tmp_path / "gt.json"
        path.write_text(json.dumps([{"query": "q", "expected_product_ids": [], "filters": {"color": "red"}}]))
        with pytest.raises(ValueError, match="color"):
            eval_v2.load_ground_truth(str(path))


def test_filters_are_sent_only_when_present(monkeypatch):
    sent = []

    class Client:
        def post(self, url, json):
            sent.append(json)
            return httpx.Response(200, json={}, request=httpx.Request("POST", url))

    monkeypatch.setattr(eval_v2, "_http_client", Client())
    eval_v2.query_backend("q", 5)
    eval_v2.query_backend("q", 5, {"max_price": 10})
    assert sent == [{"q": "q", "limit": 5}, {"q": "q", "limit": 5, "filters": {"max_price": 10}}]


def test_relabelled_backpack_case_has_one_supported_answer():
    case = next(c for c in CASES if "hiking backpack" in c["query"])
    matching = [
        i for i, p in CATALOG.items()
        if "35L" in p["title"] and "water-resistant" in p["description"]
        and "adjustable torso fit" in p["description"] and p["price"] < 100
    ]
    assert matching == case["expected_product_ids"] == ["214"]
