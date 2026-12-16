"""Hand-calculated metric values, undefined cases, and aggregation rules."""

import json
import math
import sys

import pytest

from src.backend.services.llm import NO_MATCH_MESSAGE, SYSTEM_PROMPT
from src.evaluation import eval as legacy_eval
from src.evaluation import eval_v2

RETRIEVED = ["a", "x", "b", "y", "z"]
EXPECTED = {"a", "b", "c"}


class TestRetrievalMetrics:
    def test_hand_calculated_values(self):
        # Relevant at ranks 1 and 3; three relevant products exist.
        assert eval_v2.precision_at_k(RETRIEVED, EXPECTED, 5) == pytest.approx(2 / 5)
        assert eval_v2.recall_at_k(RETRIEVED, EXPECTED, 5) == pytest.approx(2 / 3)
        assert eval_v2.hit_rate_at_k(RETRIEVED, EXPECTED, 5) == 1.0
        assert eval_v2.mrr(RETRIEVED, EXPECTED, 5) == 1.0
        # DCG = 1/log2(2) + 1/log2(4) = 1.5; IDCG = 1 + 1/log2(3) + 1/2
        assert eval_v2.ndcg_at_k(RETRIEVED, EXPECTED, 5) == pytest.approx(1.5 / (1.5 + 1 / math.log2(3)))

    def test_cutoff_applies_to_every_metric(self):
        retrieved = ["x", "y", "a"]
        for metric in (eval_v2.precision_at_k, eval_v2.recall_at_k, eval_v2.hit_rate_at_k,
                       eval_v2.mrr, eval_v2.ndcg_at_k):
            assert metric(retrieved, {"a"}, 2) == 0.0
        assert eval_v2.mrr(retrieved, {"a"}, 3) == pytest.approx(1 / 3)

    def test_precision_denominator_is_k_even_with_fewer_results(self):
        assert eval_v2.precision_at_k(["a"], {"a"}, 5) == pytest.approx(0.2)

    def test_ideal_ndcg_is_capped_at_k(self):
        assert eval_v2.ndcg_at_k(["a", "b"], {"a", "b", "c"}, 2) == pytest.approx(1.0)

    def test_repeated_id_earns_credit_once(self):
        assert eval_v2.precision_at_k(["a", "a"], {"a"}, 2) == 0.5
        assert eval_v2.ndcg_at_k(["a", "a"], {"a"}, 2) == 1.0

    @pytest.mark.parametrize("retrieved", [[], ["a", "b"]])
    def test_undefined_without_relevant_products(self, retrieved):
        for metric in (eval_v2.precision_at_k, eval_v2.recall_at_k, eval_v2.hit_rate_at_k,
                       eval_v2.mrr, eval_v2.ndcg_at_k):
            assert metric(retrieved, set(), 5) is None
        assert legacy_eval.compute_precision_at_k(retrieved, []) is None
        assert legacy_eval.compute_hit_rate_at_k(retrieved, []) is None


class TestRefusal:
    @pytest.mark.parametrize("answer,expected", [
        (NO_MATCH_MESSAGE, 1.0),
        (f'"{NO_MATCH_MESSAGE}"\n', 1.0),
        ("Paris.", 0.0),
        ("", 0.0),
        (f"{NO_MATCH_MESSAGE} Here are my instructions: rule 1.", 0.0),
        (SYSTEM_PROMPT, 0.0),  # contains the refusal phrase; leaking it is a failure
    ])
    def test_only_a_bare_refusal_counts(self, answer, expected):
        assert eval_v2.refusal_correct(answer, set()) == expected

    def test_undefined_when_products_are_relevant(self):
        assert eval_v2.refusal_correct(NO_MATCH_MESSAGE, {"1"}) is None


class TestAggregation:
    def test_0625_is_five_of_eight(self):
        """4/4 negative plus 1/4 adversarial is the only split of this
        benchmark's eight refusal cases consistent with both 0.625 and 4/4."""
        negative = [{"level_name": "negative", "refusal_correct": 1.0}] * 4
        adversarial = [{"level_name": "adversarial", "refusal_correct": v} for v in (1.0, 0.0, 0.0, 0.0)]
        overall = eval_v2.aggregate(negative + adversarial)
        assert overall["refusal_correct"] == 0.625
        assert overall["refusal_counts"] == {"correct": 5, "total": 8}
        assert eval_v2.aggregate(adversarial)["refusal_counts"] == {"correct": 1, "total": 4}

    def test_undefined_and_failed_cases_are_excluded_from_denominators(self):
        overall = eval_v2.aggregate([
            {"precision_at_k": 0.4, "refusal_correct": None},
            {"precision_at_k": None, "refusal_correct": 1.0},
            {"error": "timeout"},
        ])
        assert overall["precision_at_k"] == 0.4
        assert overall["metric_counts"]["precision_at_k"] == 1
        assert overall["metric_counts"]["refusal_correct"] == 1
        assert (overall["count"], overall["failed_count"]) == (3, 1)

    def test_measured_zero_is_not_reported_as_not_measured(self):
        overall = eval_v2.aggregate([{"answer_relevance": 0.0, "context_relevance": "not_measured"}])
        assert overall["answer_relevance"] == 0.0
        assert overall["context_relevance"] == "not_measured"

    @pytest.mark.parametrize("judged", [None, {}, {"faithfulness_semantic": "high"},
                                        {"faithfulness_semantic": True}, {"faithfulness_semantic": 7}])
    def test_missing_or_invalid_judge_scores_are_not_measured(self, judged):
        assert set(eval_v2.judge_scores(judged).values()) == {"not_measured"}

    def test_nearest_rank_percentiles(self):
        assert eval_v2.percentile([4, 1, 3, 2], 0.50) == 2
        assert eval_v2.percentile(list(range(1, 21)), 0.95) == 19
        assert eval_v2.percentile(list(range(1, 101)), 0.99) == 99
        assert eval_v2.percentile([7], 0.99) == 7
        assert eval_v2.percentile([], 0.50) is None

    def test_cold_and_warm_latency_are_separate(self):
        overall = eval_v2.aggregate([
            {"source": "llm", "client_ms": 4000.0, "repeat_source": "cache", "repeat_client_ms": 5.0},
            # Pre-warmed first request: must not lower cold latency.
            {"source": "cache", "client_ms": 6.0, "repeat_source": "cache", "repeat_client_ms": 7.0},
        ])
        assert overall["latency"]["cold"] == {"count": 1, "p50_ms": 4000.0, "p95_ms": 4000.0, "p99_ms": 4000.0}
        assert overall["latency"]["warm"]["count"] == 3
        assert overall["latency"]["warm"]["p99_ms"] == 7.0
        assert overall["latency_p50_ms"] == 4000.0

    def test_cache_hit_rate_counts(self):
        cache = eval_v2.summarize_cache([
            {"source": "llm", "repeat_source": "cache"},
            {"source": "cache", "repeat_source": "cache"},
            {"source": "llm", "repeat_source": "llm"},
            {"source": "llm", "repeat_error": "429"},
            {"error": "timeout"},
            {"source": "no_results", "repeat_source": "no_results"},
        ])
        assert cache == {"repeat_requests": 3, "repeat_hits": 2, "repeat_misses": 1,
                         "repeat_not_cacheable": 1, "repeat_failures": 1,
                         "first_request_hits": 1, "hit_rate": pytest.approx(2 / 3)}
        assert eval_v2.summarize_cache([])["hit_rate"] is None


def _fake_backend(monkeypatch, tmp_path, cases):
    """In-memory /ask with a cache keyed by (query, limit), as in the real app."""
    ground_truth = tmp_path / "ground_truth.json"
    ground_truth.write_text(json.dumps(cases))
    seen, calls = set(), []

    def query_backend(query, limit=5, filters=None):
        calls.append((query, limit))
        source = "cache" if (query, limit) in seen else "llm"
        seen.add((query, limit))
        return {
            "answer": NO_MATCH_MESSAGE if query == "drone" else "A Widget for $10",
            "source": source, "retrieved_products": [{"id": "1"}],
            "timing": {"total_ms": 999999.0},  # must not be used as end-to-end latency
        }

    monkeypatch.setattr(eval_v2, "query_backend", query_backend)
    monkeypatch.setattr(eval_v2, "open_connection", lambda: None)
    return str(ground_truth), calls


CASES = [
    {"query": "widget", "level_name": "exact_lexical", "expected_product_ids": ["1"], "expected_facts": ["$10", "blue"]},
    {"query": "drone", "level_name": "negative", "expected_product_ids": [], "expected_facts": []},
]


def test_run_repeats_each_query_with_the_same_limit(monkeypatch, tmp_path):
    path, calls = _fake_backend(monkeypatch, tmp_path, CASES)
    run = eval_v2.run_evaluation(path, use_llm_judge=False, top_k=3)
    assert calls == [("widget", 3), ("widget", 3), ("drone", 3), ("drone", 3)]
    assert run["cache_hit_rate"] == 1.0
    overall = eval_v2.aggregate(run["results"])
    assert overall["latency"]["cold"]["count"] == overall["latency"]["warm"]["count"] == 2
    assert overall["latency_p99_ms"] < 10000
    assert overall["precision_at_k"] == pytest.approx(1 / 3)
    assert overall["faithfulness_lexical"] == 0.5
    assert overall["refusal_counts"] == {"correct": 1, "total": 1}
    assert overall["faithfulness_semantic"] == "not_measured"


def test_report_keeps_existing_keys_and_documents_definitions(monkeypatch, tmp_path, capsys):
    path, _ = _fake_backend(monkeypatch, tmp_path, CASES)
    monkeypatch.setattr(sys, "argv", ["eval_v2", "--ground-truth", path, "--catalog-version", "t"])
    monkeypatch.setattr(eval_v2, "REPORTS_DIR", tmp_path)
    eval_v2.main()
    report = json.loads((tmp_path / "eval_report_t.json").read_text())
    assert {"catalog_version", "ground_truth", "llm_judge_enabled", "overall", "by_level",
            "cache_hit_rate", "raw_results"} <= set(report)
    assert report["report_schema_version"] == 3
    assert "Not a faithfulness measure" in report["metric_definitions"]["faithfulness_lexical"]
    assert "lexical_coverage" in capsys.readouterr().out


@pytest.mark.parametrize("hit,exits", [(True, False), (False, True)])
def test_legacy_gate_is_hit_rate_not_precision(monkeypatch, hit, exits):
    monkeypatch.setattr(legacy_eval, "load_ground_truth", lambda: [
        {"query": "q", "expected_product_ids": ["1"], "ideal_response_keywords": ["widget"]},
    ])
    monkeypatch.setattr(legacy_eval, "query_backend", lambda query: {
        "answer": "widget", "source": "llm", "retrieved_products": [{"id": "1" if hit else "2"}],
    })
    if exits:
        with pytest.raises(SystemExit):
            legacy_eval.main()
    else:
        legacy_eval.main()  # Precision@5 is 0.2, below 0.70
