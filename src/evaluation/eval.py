import os
import sys
import json
import httpx
from loguru import logger

BACKEND_URL = "http://localhost:8000"
GROUND_TRUTH_PATH = "src/evaluation/ground_truth.json"
TOP_K = 5
# This gate has always checked Hit Rate@5, despite its former name and log
# message saying "precision". The value is unchanged.
HIT_RATE_THRESHOLD = 0.70

# Only needed if the backend has API_KEY set (see config/settings.py).
_API_KEY = os.getenv("BACKEND_API_KEY", "")
REQUEST_HEADERS = {"X-API-Key": _API_KEY} if _API_KEY else {}


# ── Load Ground Truth ─────────────────────────────────────
def load_ground_truth() -> list[dict]:
    with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Backend Query ─────────────────────────────────────────
def query_backend(query: str, limit: int = TOP_K) -> dict:
    response = httpx.post(
        f"{BACKEND_URL}/api/v1/ask",
        json={"q": query, "limit": limit},
        headers=REQUEST_HEADERS,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


# Metrics are undefined (None) when a case has no relevant products or no
# keywords; undefined values are excluded from averages, not counted as 0.
def average(values: list[float | None]) -> float | None:
    defined = [v for v in values if v is not None]
    return sum(defined) / len(defined) if defined else None


def format_metric(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


# ── Precision @ K ─────────────────────────────────────────
def compute_precision_at_k(
    retrieved_ids: list[str],
    expected_ids: list[str],
    k: int = TOP_K,
) -> float | None:
    if not expected_ids:
        return None
    return len(set(retrieved_ids[:k]) & set(expected_ids)) / k

# ── Hit Rate @ K ──────────────────────────────────────────
def compute_hit_rate_at_k(
    retrieved_ids: list[str],
    expected_ids: list[str],
    k: int = TOP_K,
) -> float | None:
    if not expected_ids:
        return None
    retrieved_top_k = set(retrieved_ids[:k])
    return 1.0 if any(eid in retrieved_top_k for eid in expected_ids) else 0.0


# ── Lexical Coverage (keyword overlap, NOT faithfulness) ──
def compute_faithfulness(
    answer: str,
    ideal_keywords: list[str],
) -> float | None:
    """Share of expected keywords found verbatim in the answer. The function
    and result key keep their original name for compatibility."""
    answer_lower = answer.lower()
    matched = sum(
        1 for keyword in ideal_keywords
        if keyword.lower() in answer_lower
    )
    return matched / len(ideal_keywords) if ideal_keywords else None


# ── Terminal Table ────────────────────────────────────────
def print_results_table(results: list[dict]) -> None:
    print("\n" + "=" * 100)
    print(f"{'QUERY':<40} {'PRECISION@5':>12} {'HIT RATE@5':>12} {'LEX COVERAGE':>14} {'SOURCE':>10}")
    print("=" * 100)
    for r in results:
        query_short = r["query"][:38] + ".." if len(r["query"]) > 38 else r["query"]
        print(
            f"{query_short:<40} "
            f"{format_metric(r['precision_at_k'], 2):>12} "
            f"{format_metric(r['hit_rate_at_k'], 2):>12} "
            f"{format_metric(r['faithfulness'], 2):>14} "
            f"{r['source']:>10}"
        )
    print("=" * 100)


# ── Summary Report ────────────────────────────────────────
def print_summary(results: list[dict]) -> float | None:
    """Prints averages and returns the average hit rate, which is the gate."""
    avg_precision = average([r["precision_at_k"] for r in results])
    avg_hit_rate = average([r["hit_rate_at_k"] for r in results])
    avg_faithfulness = average([r["faithfulness"] for r in results])
    total_cache_hits = sum(1 for r in results if r["source"] == "cache")

    print(f"\n{'EVALUATION SUMMARY':^100}")
    print("-" * 100)
    print(f"  Total Queries Evaluated  : {len(results)}")
    print(f"  Average Precision @ {TOP_K}   : {format_metric(avg_precision, 4)}")
    print(f"  Average Hit Rate @ {TOP_K}    : {format_metric(avg_hit_rate, 4)}")
    print(f"  Average Lexical Coverage : {format_metric(avg_faithfulness, 4)}")
    print(f"  Cache Hits               : {total_cache_hits}/{len(results)}")
    print(f"  Hit Rate Threshold       : {HIT_RATE_THRESHOLD}")
    status = "PASSED" if avg_hit_rate is not None and avg_hit_rate >= HIT_RATE_THRESHOLD else "FAILED"
    print(f"  CI/CD Gate Status        : {status}")
    print("-" * 100)

    return avg_hit_rate


# ── Main Evaluation Loop ──────────────────────────────────
def main() -> None:
    logger.info("Starting evaluation suite.")
    ground_truth = load_ground_truth()
    results = []

    for idx, test_case in enumerate(ground_truth):
        query = test_case["query"]
        expected_ids = [str(eid) for eid in test_case["expected_product_ids"]]
        ideal_keywords = test_case["ideal_response_keywords"]

        logger.info(f"[{idx + 1}/{len(ground_truth)}] Evaluating: '{query}'")

        try:
            response_data = query_backend(query)

            retrieved_ids = [
                str(p["id"])
                for p in response_data.get("retrieved_products", [])
            ]

            answer = response_data.get("answer", "")
            source = response_data.get("source", "unknown")

            precision = compute_precision_at_k(retrieved_ids, expected_ids)
            hit_rate = compute_hit_rate_at_k(retrieved_ids, expected_ids)
            faithfulness = compute_faithfulness(answer, ideal_keywords)

            results.append({
                "query": query,
                "precision_at_k": precision,
                "hit_rate_at_k": hit_rate,
                "faithfulness": faithfulness,
                "source": source,
                "retrieved_ids": retrieved_ids,
                "expected_ids": expected_ids,
            })

        except Exception as e:
            logger.error(f"Query failed: '{query}' — {e}")
            results.append({
                "query": query,
                "precision_at_k": 0.0,
                "hit_rate_at_k": 0.0,
                "faithfulness": 0.0,
                "source": "error",
                "retrieved_ids": [],
                "expected_ids": expected_ids,
            })

    print_results_table(results)
    avg_hit_rate = print_summary(results)

    if avg_hit_rate is None or avg_hit_rate < HIT_RATE_THRESHOLD:
        logger.error(f"Hit Rate@{TOP_K} {format_metric(avg_hit_rate, 4)} below threshold {HIT_RATE_THRESHOLD}. CI/CD gate FAILED.")
        sys.exit(1)

    logger.info("Evaluation complete. All gates passed.")


if __name__ == "__main__":
    main()