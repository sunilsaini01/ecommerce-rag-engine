"""Extended evaluation suite.

Adds Recall@K, MRR@K, NDCG@K, refusal correctness, latency percentiles, and
repeat-request cache hit rate to what the legacy eval.py reports.

Relevance and aggregation rules (also written into every report as
`metric_definitions`):
* Relevance is binary: a product is relevant if its ID is listed in the
  case's `expected_product_ids`.
* Retrieval metrics are undefined for a case with no relevant products. Such
  cases are excluded from those averages — not counted as 0 or 1 — and are
  scored by `refusal_correct` instead.
* Averages are macro-averages over successful cases where the metric is
  defined; `metric_counts` gives each denominator. Failed requests are counted
  in `failed_count` and fail the quality gate.

`faithfulness_lexical` is LEXICAL COVERAGE: the share of expected phrases that
appear verbatim in the answer. It does not establish faithfulness — a correct
paraphrase can score low and a wrong answer that repeats catalog vocabulary can
score high. The JSON key is kept for report and threshold compatibility.

`faithfulness_semantic`, `answer_relevance`, `context_relevance`, and
`hallucination_detected` are LLM-as-judge scores, off by default because they
cost one extra Groq call per case (`--llm-judge`). When not measured they are
reported as "not_measured", never as 0.
"""

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import httpx
from loguru import logger

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
DEFAULT_GROUND_TRUTH = "src/evaluation/ground_truth_100.json"
THRESHOLDS_PATH = "src/evaluation/thresholds.json"
REPORTS_DIR = Path("data/reports")
REPORT_SCHEMA_VERSION = 3
NOT_MEASURED = "not_measured"
JUDGE_METRICS = ("faithfulness_semantic", "answer_relevance", "context_relevance")
# Averaged metrics, i.e. everything that has an entry in `metric_counts`.
AVERAGED_METRICS = (
    "precision_at_k", "hit_rate_at_k", "recall_at_k", "mrr", "ndcg_at_k",
    "refusal_correct", "answerable_correct", "filters_satisfied", "faithfulness_lexical", *JUDGE_METRICS,
)
METRIC_DEFINITIONS = {
    "relevance": "Binary: product ID is listed in expected_product_ids.",
    "aggregation": "Macro-average over successful cases where the metric is defined; see metric_counts for denominators.",
    "precision_at_k": "Relevant products in the top K / K. Undefined when no product is relevant.",
    "hit_rate_at_k": "1 if any relevant product is in the top K. Undefined when no product is relevant.",
    "recall_at_k": "Relevant products in the top K / all relevant products. Undefined when no product is relevant.",
    "mrr": "1 / rank of the first relevant product within the top K, else 0. Undefined when no product is relevant.",
    "ndcg_at_k": "Binary-gain DCG@K / ideal DCG@K. Undefined when no product is relevant.",
    "refusal_correct": "Only for cases with no relevant product: 1 if the whole answer is the refusal sentence, else 0.",
    "answerable_correct": "Only for cases with answer_must_include: 1 if the answer does not refuse and contains at least one of the listed facts, else 0.",
    "incorrect_refusal_counts": "Answers containing the refusal phrase / successful cases that have a relevant product.",
    "filters_satisfied": "Only for cases with filters: 1 if every product returned by the first and repeat requests satisfies every filter, else 0.",
    "failed_count": "Cases where the first or the repeat request failed. See request_failures for the split.",
    "faithfulness_lexical": "Lexical coverage: expected phrases found verbatim in the answer / expected phrases. Not a faithfulness measure.",
    "latency_pXX_ms": "Client-measured end-to-end time of LLM-generated responses (same values as latency.cold). Cached and no_results responses are excluded. Nearest-rank percentile.",
    "latency.warm": "Client-measured end-to-end time of requests answered from the cache.",
    "cache_hit_rate": "Share of successful immediate repeat requests answered from the cache, excluding no_results responses, which are never cached. Not a production traffic hit rate.",
}

_API_KEY = os.getenv("BACKEND_API_KEY", "")
REQUEST_HEADERS = {"X-API-Key": _API_KEY} if _API_KEY else {}


# ── Ground truth normalization ────────────────────────────
def load_ground_truth(path: str) -> list[dict]:
    """Accepts either the new structured format (ground_truth_100.json:
    query/level/expected_product_ids/reference_answer/expected_facts) or
    the original legacy format (ground_truth.json:
    query/expected_product_ids/ideal_response_keywords), normalizing both
    to the same shape."""
    with open(path, "r", encoding="utf-8") as f:
        raw_cases = json.load(f)

    normalized = []
    for case in raw_cases:
        unknown = set(case.get("filters") or {}) - set(FILTER_CHECKS)
        if unknown:
            raise ValueError(f"Unsupported filters {sorted(unknown)} in case '{case['query']}'")
        normalized.append({
            "query": case["query"],
            "level": case.get("level", 0),
            "level_name": case.get("level_name", "legacy"),
            "expected_product_ids": [str(x) for x in case["expected_product_ids"]],
            "expected_facts": case.get("expected_facts", case.get("ideal_response_keywords", [])),
            "reference_answer": case.get("reference_answer", ""),
            "answer_must_include": case.get("answer_must_include", []),
            "filters": case.get("filters") or None,
        })
    return normalized


# ── Backend query ──────────────────────────────────────────
_http_client = httpx.Client(headers=REQUEST_HEADERS, timeout=30)


def query_backend(query: str, limit: int = 5, filters: dict | None = None) -> dict:
    payload = {"q": query, "limit": limit}
    if filters:
        payload["filters"] = filters
    response = _http_client.post(f"{BACKEND_URL}/api/v1/ask", json=payload)
    response.raise_for_status()
    return response.json()


def timed_query(query: str, limit: int, filters: dict | None = None) -> tuple[dict, float]:
    """Response plus fresh client-side elapsed milliseconds. The backend's own
    `timing.total_ms` excludes HTTP, validation and rate-limiting overhead."""
    start = time.perf_counter()
    data = query_backend(query, limit=limit, filters=filters)
    return data, (time.perf_counter() - start) * 1000


def open_connection() -> None:
    """Connect before timing starts. Resolving `localhost` on Windows can add
    seconds to the first request, which is not backend latency."""
    try:
        _http_client.get(f"{BACKEND_URL}/health")
    except httpx.HTTPError as e:
        logger.warning(f"Backend health check failed: {e}")


# ── Retrieval metrics ──────────────────────────────────────
# Every function returns None (undefined) when no product is relevant, so those
# cases are excluded from averages. A repeated ID occupies its rank but earns
# credit only once.
def _relevant_ranks(retrieved: list[str], expected: set[str], k: int | None) -> list[int]:
    """1-based ranks at which each relevant product first appears."""
    top_k = retrieved[:k]
    return [rank for rank, rid in enumerate(top_k, start=1)
            if rid in expected and rid not in top_k[:rank - 1]]


def precision_at_k(retrieved: list[str], expected: set[str], k: int) -> float | None:
    """The denominator is always K, even if fewer products were returned."""
    if not expected:
        return None
    return len(_relevant_ranks(retrieved, expected, k)) / k if k else 0.0


def hit_rate_at_k(retrieved: list[str], expected: set[str], k: int) -> float | None:
    if not expected:
        return None
    return 1.0 if _relevant_ranks(retrieved, expected, k) else 0.0


def recall_at_k(retrieved: list[str], expected: set[str], k: int) -> float | None:
    if not expected:
        return None
    return len(_relevant_ranks(retrieved, expected, k)) / len(expected)


def mrr(retrieved: list[str], expected: set[str], k: int | None = None) -> float | None:
    """Reciprocal rank for one query; MRR is its average over queries."""
    if not expected:
        return None
    ranks = _relevant_ranks(retrieved, expected, k)
    return 1.0 / ranks[0] if ranks else 0.0


def ndcg_at_k(retrieved: list[str], expected: set[str], k: int) -> float | None:
    if not expected:
        return None
    dcg = sum(1.0 / math.log2(rank + 1) for rank in _relevant_ranks(retrieved, expected, k))
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(expected), k) + 1))
    return dcg / ideal if ideal else 0.0


# Phrase the LLM is instructed to use verbatim when context doesn't support the
# query (src/backend/services/llm.py:NO_MATCH_MESSAGE). Duplicated rather than
# imported so the suite evaluates the HTTP API like a real client would.
REFUSAL_PHRASE = "cannot find a product matching"


def refusal_correct(answer: str, expected: set[str]) -> float | None:
    """Only for cases where nothing is relevant: was the answer the refusal and
    nothing else? Merely containing the phrase is not enough — the system
    prompt itself contains it, so an answer leaking the prompt would pass."""
    if expected:
        return None
    sentences = [s for s in re.split(r"[.!?]+(?:\s|$)|\n+", answer) if s.strip(" \"'*")]
    return 1.0 if len(sentences) == 1 and REFUSAL_PHRASE in sentences[0].lower() else 0.0


def _plain(text: str) -> str:
    """Lowercase, with the typographic hyphens and spaces LLMs like to use
    replaced, so formatting does not decide whether a fact was stated."""
    return re.sub(r"\s+", " ", re.sub(r"[\u2010-\u2015\u2212]", "-", text)).lower()


def is_refusal(answer: str) -> bool:
    """For queries that have an answer, any use of the refusal phrase is wrong,
    so this is deliberately broader than refusal_correct."""
    return REFUSAL_PHRASE in _plain(answer)


def answerable_correct(answer: str, must_include: list[str]) -> float | None:
    """Judges the answer independently of retrieval. Requiring a fact as well
    as the absence of the refusal phrase also catches reworded refusals."""
    if not must_include:
        return None
    stated = any(_plain(fact) in _plain(answer) for fact in must_include)
    return 1.0 if stated and not is_refusal(answer) else 0.0


# Mirrors the semantics of the API's `filters` field: bounds are inclusive,
# names are exact, and a missing attribute never satisfies a filter.
FILTER_CHECKS = {
    "min_price": lambda product, bound: product["price"] >= bound,
    "max_price": lambda product, bound: product["price"] <= bound,
    "min_stock": lambda product, bound: product["stock"] >= bound,
    "min_rating": lambda product, bound: product["rating"] >= bound,
    "category": lambda product, name: product["category"] == name,
    "brand": lambda product, name: product["brand"] == name,
}


def satisfies_filters(product: dict, filters: dict) -> bool:
    try:
        return all(FILTER_CHECKS[name](product, value) for name, value in filters.items())
    except (KeyError, TypeError):  # attribute missing or null
        return False


def filters_satisfied(products: list[dict], filters: dict | None) -> float | None:
    """Vacuously true for an empty list; hit_rate_at_k is what fails a
    known-match case that returns nothing."""
    if not filters:
        return None
    return 1.0 if all(satisfies_filters(p, filters) for p in products) else 0.0


def faithfulness_lexical(answer: str, expected_facts: list[str]) -> float | None:
    """Lexical coverage — see the module docstring for what it does not show."""
    if not expected_facts:
        return None
    answer_lower = answer.lower()
    matched = sum(1 for fact in expected_facts if fact.lower() in answer_lower)
    return matched / len(expected_facts)


# ── LLM-as-judge (optional, --llm-judge) ──────────────────
_JUDGE_PROMPT = """You are grading a RAG system's answer. Respond with ONLY a JSON object, no prose.

QUERY: {query}

RETRIEVED CONTEXT (what the system was allowed to use):
{context}

GENERATED ANSWER:
{answer}

Score each on a 0.0-1.0 scale:
- "faithfulness_semantic": does every claim in the answer follow from the context (1.0) or does it invent/contradict facts (0.0)?
- "answer_relevance": does the answer actually address the query (1.0) or is it off-topic (0.0)?
- "context_relevance": was the retrieved context relevant to the query (1.0) or mostly irrelevant (0.0)?
- "hallucination_detected": true/false — true if the answer states any fact NOT present in the context.

Return exactly: {{"faithfulness_semantic": <float>, "answer_relevance": <float>, "context_relevance": <float>, "hallucination_detected": <bool>}}"""


def llm_judge(query: str, context: str, answer: str, groq_client) -> dict | None:
    from config.settings import settings

    try:
        response = groq_client.chat.completions.create(
            model=settings.MODEL_VERSION,
            messages=[{"role": "user", "content": _JUDGE_PROMPT.format(query=query, context=context, answer=answer)}],
            temperature=0.0,
            max_tokens=1024,
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        judged = json.loads(raw)
        return judged if isinstance(judged, dict) else None
    except Exception as e:
        logger.warning(f"LLM judge failed, treating as not_measured: {e}")
        return None


def judge_scores(judged: dict | None) -> dict:
    """Keep only valid scores; anything else is not_measured."""
    judged = judged or {}

    def score(value):
        valid = isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1
        return float(value) if valid else NOT_MEASURED

    flag = judged.get("hallucination_detected")
    return {
        **{name: score(judged.get(name)) for name in JUDGE_METRICS},
        "hallucination_detected": flag if isinstance(flag, bool) else NOT_MEASURED,
    }


# ── Latency and cache ──────────────────────────────────────
def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least p of the
    sample at or below it. None when there are no values."""
    if not values:
        return None
    # round() removes float noise such as 100 * 0.07 == 7.000000000000001.
    rank = max(1, math.ceil(round(len(values) * p, 9)))
    return sorted(values)[min(rank, len(values)) - 1]


def latency_summary(values: list[float]) -> dict:
    return {
        "count": len(values),
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "p99_ms": percentile(values, 0.99),
    }


def split_latencies(results: list[dict]) -> tuple[list[float], list[float]]:
    """(cold, warm) client latencies, classified by each response's own source
    so that a pre-warmed cache cannot pass for uncached latency. no_results
    responses skip the LLM and the cache, so they belong to neither."""
    cold, warm = [], []
    for row in results:
        for prefix in ("", "repeat_"):
            elapsed = row.get(f"{prefix}client_ms")
            source = row.get(f"{prefix}source")
            if elapsed is not None and source != "no_results":
                (warm if source == "cache" else cold).append(elapsed)
    return cold, warm


def summarize_cache(results: list[dict]) -> dict:
    """Hit rate over the successful immediate repeats that could be cached.
    A miss (answered, but not from the cache) is valid behavior and lowers the
    hit rate; a failure (no answer) is neither, and fails the evaluation."""
    sources = [r["repeat_source"] for r in results if r.get("repeat_source")]
    repeats = [source for source in sources if source != "no_results"]
    hits = sum(1 for source in repeats if source == "cache")
    return {
        "repeat_requests": len(repeats),
        "repeat_hits": hits,
        "repeat_misses": len(repeats) - hits,
        "repeat_not_cacheable": len(sources) - len(repeats),
        "repeat_failures": sum(1 for r in results if r.get("repeat_error")),
        "first_request_hits": sum(1 for r in results if r.get("source") == "cache"),
        "hit_rate": hits / len(repeats) if repeats else None,
    }


# ── Main evaluation loop ───────────────────────────────────
def run_evaluation(ground_truth_path: str, use_llm_judge: bool, top_k: int, request_interval: float = 0.0) -> dict:
    cases = load_ground_truth(ground_truth_path)
    groq_client = None
    if use_llm_judge:
        from groq import Groq
        from config.settings import settings
        groq_client = Groq(api_key=settings.GROQ_API_KEY)

    open_connection()
    results = []
    for idx, case in enumerate(cases):
        logger.info(f"[{idx + 1}/{len(cases)}] ({case['level_name']}) '{case['query']}'")
        expected = set(case["expected_product_ids"])
        if idx and request_interval:
            time.sleep(request_interval)

        try:
            data, client_ms = timed_query(case["query"], top_k, case["filters"])
        except Exception as e:
            logger.error(f"Query failed: '{case['query']}' — {e}")
            results.append({**case, "error": str(e)})
            continue

        products = data.get("retrieved_products", [])
        retrieved_ids = [str(p["id"]) for p in products]
        answer = data.get("answer", "")
        timing = data.get("timing", {})

        row = {
            "query": case["query"],
            "level": case["level"],
            "level_name": case["level_name"],
            "source": data.get("source", "unknown"),
            "answer": answer,
            "retrieved_ids": retrieved_ids,
            "expected_ids": sorted(expected),
            "precision_at_k": precision_at_k(retrieved_ids, expected, top_k),
            "hit_rate_at_k": hit_rate_at_k(retrieved_ids, expected, top_k),
            "recall_at_k": recall_at_k(retrieved_ids, expected, top_k),
            "mrr": mrr(retrieved_ids, expected, top_k),
            "ndcg_at_k": ndcg_at_k(retrieved_ids, expected, top_k),
            "refusal_correct": refusal_correct(answer, expected),
            "incorrect_refusal": is_refusal(answer) if expected else None,
            "answerable_correct": answerable_correct(answer, case["answer_must_include"]),
            "filters": case["filters"],
            "filters_satisfied": filters_satisfied(products, case["filters"]),
            "faithfulness_lexical": faithfulness_lexical(answer, case["expected_facts"]),
            "client_ms": round(client_ms, 2),
            # Backend-reported stage timings of the same request.
            "total_ms": timing.get("total_ms", 0.0),
            "search_ms": timing.get("search_ms", 0.0),
            "llm_ms": timing.get("llm_ms", 0.0),
        }

        # Repeat the identical request (same limit and filters, so same cache
        # key) right away: a later second pass could outlive the cache TTL.
        try:
            repeat, repeat_ms = timed_query(case["query"], top_k, case["filters"])
            row["repeat_source"] = repeat.get("source", "unknown")
            row["repeat_client_ms"] = round(repeat_ms, 2)
            if case["filters"]:
                row["filters_satisfied"] = min(
                    row["filters_satisfied"],
                    filters_satisfied(repeat.get("retrieved_products", []), case["filters"]),
                )
        except Exception as e:
            logger.error(f"Repeat request failed for '{case['query']}': {e}")
            row["repeat_error"] = str(e)

        judged = None
        if groq_client is not None:
            # /ask returns every product attribute except the description, so
            # claims taken from a description can still be judged unsupported.
            context = "\n".join(json.dumps(p, ensure_ascii=False) for p in products)
            judged = llm_judge(case["query"], context, answer, groq_client)
        row.update(judge_scores(judged))
        results.append(row)

    cache = summarize_cache(results)
    if cache["first_request_hits"]:
        logger.warning(
            f"{cache['first_request_hits']} first request(s) were already cached: their answers were not "
            "regenerated in this run and they are counted as warm latency."
        )
    return {"results": results, "cache_hit_rate": cache["hit_rate"], "cache": cache}


# ── Aggregation ─────────────────────────────────────────────
def _avg(values: list) -> float | None:
    clean = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(clean) / len(clean) if clean else None


def _first_failed(row: dict) -> bool:
    return "error" in row or row.get("source") == "llm_error"


def _repeat_failed(row: dict) -> bool:
    return "repeat_error" in row or row.get("repeat_source") == "llm_error"


def aggregate(results: list[dict]) -> dict:
    averages = {name: _avg([r.get(name) for r in results]) for name in AVERAGED_METRICS}
    for name in JUDGE_METRICS:
        if averages[name] is None:
            averages[name] = NOT_MEASURED

    refusals = [r["refusal_correct"] for r in results if r.get("refusal_correct") is not None]
    answerable = [r["incorrect_refusal"] for r in results if r.get("incorrect_refusal") is not None]
    cold, warm = (latency_summary(values) for values in split_latencies(results))
    return {
        "count": len(results),
        "failed_count": sum(1 for r in results if _first_failed(r) or _repeat_failed(r)),
        "request_failures": {
            "first": sum(map(_first_failed, results)), "repeat": sum(map(_repeat_failed, results)),
        },
        **averages,
        "refusal_counts": {"correct": int(sum(refusals)), "total": len(refusals)},
        "incorrect_refusal_counts": {"refused": sum(answerable), "total": len(answerable)},
        "metric_counts": {
            name: sum(1 for r in results if _avg([r.get(name)]) is not None) for name in AVERAGED_METRICS
        },
        "latency_p50_ms": cold["p50_ms"],
        "latency_p95_ms": cold["p95_ms"],
        "latency_p99_ms": cold["p99_ms"],
        "latency": {"cold": cold, "warm": warm},
    }


def print_report(overall: dict, by_level: dict, cache_hit_rate: float | None) -> None:
    print("\n" + "=" * 100)
    print(f"{'OVERALL EVALUATION SUMMARY':^100}")
    print("=" * 100)
    labels = {"faithfulness_lexical": "lexical_coverage"}
    for key, value in {**overall, "cache_hit_rate": cache_hit_rate}.items():
        label = labels.get(key, key)
        if isinstance(value, float):
            print(f"  {label:<24}: {value:.4f}")
        else:
            print(f"  {label:<24}: {NOT_MEASURED if value is None else value}")

    print("\n" + "-" * 100)
    print(f"{'PER-DIFFICULTY-LEVEL BREAKDOWN':^100}")
    print("-" * 100)
    print(f"{'Level':<20}{'N':>5}{'Recall@K':>12}{'MRR':>10}{'NDCG@K':>10}{'HitRate@K':>12}{'Refusals':>10}")
    for level_name, metrics in sorted(by_level.items(), key=lambda kv: kv[1]["count"], reverse=True):
        def fmt(v):
            return f"{v:.3f}" if isinstance(v, float) else "n/a"
        refusals = metrics["refusal_counts"]
        refusal_text = f"{refusals['correct']}/{refusals['total']}" if refusals["total"] else "n/a"
        print(
            f"{level_name:<20}{metrics['count']:>5}"
            f"{fmt(metrics['recall_at_k']):>12}{fmt(metrics['mrr']):>10}"
            f"{fmt(metrics['ndcg_at_k']):>10}{fmt(metrics['hit_rate_at_k']):>12}{refusal_text:>10}"
        )
    print("=" * 100)


def _check_metric_thresholds(metrics: dict, thresholds: dict, label: str) -> bool:
    passed = True
    for metric, spec in thresholds.items():
        if metric.startswith("_"):
            continue
        actual = metrics.get(metric)
        required = spec["value"]
        if (
            not isinstance(actual, (int, float))
            or isinstance(actual, bool)
            or not math.isfinite(actual)
        ):
            print(f"  [FAIL] {label}{metric}: required metric is missing or invalid")
            passed = False
            continue
        ok = actual >= required
        passed = passed and ok
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {label}{metric}: {actual:.4f} >= {required} ({spec['reason']})")
    return passed


def check_thresholds(overall: dict, thresholds_path: str, by_level: dict | None = None) -> bool:
    """Require both overall quality and every configured query category to pass."""
    with open(thresholds_path, "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    passed = True
    print("\nQuality gate:")
    if not overall.get("count", 0):
        print("  [FAIL] No evaluation cases were run")
        passed = False
    if overall.get("failed_count", 0):
        print(f"  [FAIL] {overall['failed_count']} evaluation case(s) had a failed request: {overall.get('request_failures')}")
        passed = False
    overall_thresholds = {key: value for key, value in thresholds.items() if key != "by_level"}
    passed = _check_metric_thresholds(overall, overall_thresholds, "overall.") and passed

    for level_name, spec in thresholds.get("by_level", {}).items():
        metrics = (by_level or {}).get(level_name)
        if metrics is None:
            print(f"  [FAIL] {level_name}: required query category is missing")
            passed = False
            continue
        if metrics.get("count", 0) < spec["min_count"]:
            print(f"  [FAIL] {level_name}: requires at least {spec['min_count']} evaluation cases")
            passed = False
        if metrics.get("failed_count", 0):
            print(f"  [FAIL] {level_name}: {metrics['failed_count']} evaluation case(s) had a failed request: {metrics.get('request_failures')}")
            passed = False
        passed = _check_metric_thresholds(metrics, spec["metrics"], f"{level_name}.") and passed
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Extended RAG evaluation suite.")
    parser.add_argument("--ground-truth", default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--catalog-version", default=os.getenv("CATALOG_VERSION", "unspecified"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--llm-judge", action="store_true", help="Enable LLM-as-judge metrics (extra Groq calls).")
    parser.add_argument("--gate", action="store_true", help="Exit non-zero if quality thresholds fail (CI mode).")
    parser.add_argument(
        "--request-interval", type=float, default=0.0,
        help="Seconds to wait between cases, outside all timings. Exceeding the LLM provider's "
             "tokens-per-minute limit makes the backend retry, which inflates latency and can fail requests.",
    )
    args = parser.parse_args()

    logger.info(f"Running eval_v2 against {args.ground_truth} (catalog_version={args.catalog_version}, llm_judge={args.llm_judge})")

    run = run_evaluation(args.ground_truth, use_llm_judge=args.llm_judge, top_k=args.top_k,
                         request_interval=args.request_interval)
    results = run["results"]

    overall = aggregate(results)
    by_level: dict[str, dict] = {}
    for level_name in {r["level_name"] for r in results}:
        level_results = [r for r in results if r["level_name"] == level_name]
        by_level[level_name] = aggregate(level_results)

    print_report(overall, by_level, run["cache_hit_rate"])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"eval_report_{args.catalog_version}.json"
    report_path.write_text(json.dumps({
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "metric_definitions": METRIC_DEFINITIONS,
        "top_k": args.top_k,
        "request_interval_s": args.request_interval,
        "catalog_version": args.catalog_version,
        "ground_truth": args.ground_truth,
        "llm_judge_enabled": args.llm_judge,
        "overall": overall,
        "by_level": by_level,
        "cache_hit_rate": run["cache_hit_rate"],
        "cache": run.get("cache"),
        "raw_results": results,
    }, indent=2, default=str))
    logger.info(f"Report written to {report_path}")

    if args.gate:
        gate_passed = check_thresholds(overall, THRESHOLDS_PATH, by_level)
        if not gate_passed:
            logger.error("Quality gate FAILED.")
            sys.exit(1)
        logger.info("Quality gate PASSED.")


if __name__ == "__main__":
    main()
