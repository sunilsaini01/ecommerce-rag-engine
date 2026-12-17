"""Retrieval benchmark on the large catalogs, scored with human ratings.

    python -m src.evaluation.retrieval_benchmark --dataset wands
    python -m src.evaluation.retrieval_benchmark --dataset electronics

Compares meaning search (dense), keyword search (sparse) and the fusion of both
that the API serves (hybrid), through the API's own retrieval code. It only
reads from Qdrant and never calls the LLM.

Two measures, because the ratings cover the catalogs very differently:

* Catalog search: the whole catalog is searched. An unrated product counts as
  not relevant, so thin ratings push scores down; `rated_at_10` says how thin.
* Rated-only ranking (electronics): only the products rated for the query are
  ranked, so nothing unrated can interfere. Random order already scores high on
  so few products, so read it against `random`.
"""

import argparse
import asyncio
import csv
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from qdrant_client.models import Filter, HasIdCondition

from src.backend.services.catalogs import PRICE_AWARE_COLLECTIONS
from src.backend.services.price_query import add_price_limits
from src.backend.services.search import CANDIDATE_DEPTH, ProductSearchService, build_product_filter, retrieval_config
from src.evaluation.eval_v2 import hit_rate_at_k, mrr, percentile, recall_at_k
from src.ingestion import download_electronics, download_wands
from src.ingestion.collection import ELECTRONICS_COLLECTION, WANDS_COLLECTION
from src.ingestion.pipeline import COMPLETE, FULL, read_marker, write_json
from src.ingestion.points import resolve_point_id

REPORTS_DIR = Path("data/reports")
# Gains published with each dataset.
WANDS_GAINS = {"Exact": 1.0, "Partial": 0.5, "Irrelevant": 0.0}
ESCI_GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
EXACT = 1.0
# An electronics query needs this many rated products, one of them exact.
MIN_RATED = 5
METHODS = ("dense", "sparse", "hybrid")
BOOTSTRAP_SAMPLES = 2000
METRIC_DEFINITIONS = {
    "ndcg_at_10": "Graded NDCG over the human ratings; unrated products gain 0.",
    "hit_at_5": "Share of queries with an exact match in the top 5. Queries without any exact match are excluded.",
    "mrr_at_10": "1 / rank of the first exact match in the top 10, else 0. Same exclusion.",
    "recall_at_10": "Exact matches in the top 10 / all exact matches. Below 1 by design when a query has more than 10.",
    "rated_at_10": "Share of the top 10 that has a human rating for the query.",
    "best_possible_ndcg_at_10": "NDCG@10 if the hybrid candidates were put in perfect order: the ceiling for a reranker.",
    "rated_only_ndcg_at_10": "NDCG@10 when only the rated products are ranked. Queries whose ratings are all equal are excluded.",
}


class BenchmarkError(RuntimeError):
    pass


@dataclass(frozen=True)
class Case:
    query_id: str
    query: str
    gains: dict[str, float]  # product ID -> gain, for every rated product

    @property
    def exact(self) -> set[str]:
        return {product_id for product_id, gain in self.gains.items() if gain == EXACT}


# ── Human ratings ──────────────────────────────────────────
def load_wands(data_dir: Path) -> tuple[list[Case], str]:
    for name in ("query.csv", "label.csv"):
        path = data_dir / name
        if not path.is_file() or download_wands.sha256_file(path) != download_wands.FILES[name][1]:
            raise BenchmarkError(f"{path} is missing or changed. Run `python -m src.ingestion.download_wands`.")

    def rows(name: str):
        with open(data_dir / name, encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f, delimiter="\t")

    gains: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows("label.csv"):
        rated, gain = gains[row["query_id"]], WANDS_GAINS[row["label"]]
        # Some pairs were rated more than once. Where ratings disagree, keep the lowest.
        rated[row["product_id"]] = min(gain, rated.get(row["product_id"], gain))
    cases = [Case(row["query_id"], row["query"], gains[row["query_id"]]) for row in rows("query.csv")]
    return [case for case in cases if any(case.gains.values())], download_wands.REVISION


def load_electronics(data_dir: Path) -> tuple[list[Case], str]:
    manifest = download_electronics.read_manifest(data_dir)
    if manifest is None:
        raise BenchmarkError(f"No complete catalog in {data_dir}. Run `python -m src.ingestion.download_electronics`.")
    queries: dict[str, str] = {}
    gains: dict[str, dict[str, float]] = defaultdict(dict)
    for row in download_electronics.read_jsonl(data_dir / download_electronics.JUDGMENTS_NAME):
        query_id = str(row["query_id"])
        queries[query_id] = row["query"]
        gains[query_id][row["product_id"]] = ESCI_GAINS[row["esci_label"]]
    cases = [Case(query_id, query, gains[query_id]) for query_id, query in queries.items()]
    return [case for case in cases if len(case.gains) >= MIN_RATED and case.exact], manifest["revision"]


# dataset -> (loader, default directory, collection, also rank rated products only)
DATASETS = {
    "wands": (load_wands, download_wands.DEFAULT_DATA_DIR, WANDS_COLLECTION, False),
    "electronics": (load_electronics, download_electronics.DEFAULT_DATA_DIR, ELECTRONICS_COLLECTION, True),
}


# ── Metrics ────────────────────────────────────────────────
def _dcg(gains: list[float], k: int) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains[:k], start=1))


def graded_ndcg(ranking: list[str], gains: dict[str, float], k: int) -> float | None:
    ideal = _dcg(sorted(gains.values(), reverse=True), k)
    return _dcg([gains.get(product_id, 0.0) for product_id in ranking], k) / ideal if ideal else None


def best_possible_ndcg(candidates: list[str], gains: dict[str, float], k: int) -> float | None:
    return graded_ndcg(sorted(candidates, key=lambda i: -gains.get(i, 0.0)), gains, k)


def rated_only_ndcg(ranking: list[str], gains: dict[str, float], k: int) -> float | None:
    """Products the method did not return are tied for last place, so each gets
    their average gain. An empty ranking is therefore exactly random order."""
    if len(set(gains.values())) < 2:
        return None
    rest = [gain for product_id, gain in gains.items() if product_id not in ranking]
    ordered = [gains[product_id] for product_id in ranking]
    if rest:
        ordered += [sum(rest) / len(rest)] * len(rest)
    return _dcg(ordered, k) / _dcg(sorted(gains.values(), reverse=True), k)


def score(ranking: list[str], case: Case) -> dict[str, float | None]:
    exact, top = case.exact, ranking[:10]
    return {
        "ndcg_at_10": graded_ndcg(ranking, case.gains, 10),
        "hit_at_5": hit_rate_at_k(ranking, exact, 5),
        "mrr_at_10": mrr(ranking, exact, 10),
        "recall_at_10": recall_at_k(ranking, exact, 10),
        "rated_at_10": sum(product_id in case.gains for product_id in top) / len(top) if top else None,
    }


def average(values: list[float | None]) -> dict[str, Any]:
    defined = [value for value in values if value is not None]
    return {"mean": round(sum(defined) / len(defined), 4) if defined else None, "queries": len(defined)}


def paired_difference(a: list[float | None], b: list[float | None]) -> dict[str, Any]:
    """Mean of a - b per query, with a 95% bootstrap interval. An interval that
    contains 0 means this many queries cannot tell the two apart."""
    differences = np.array([x - y for x, y in zip(a, b, strict=True) if x is not None and y is not None])
    if not len(differences):
        return {"mean": None, "ci95": None}
    rng = np.random.default_rng(42)
    means = [rng.choice(differences, len(differences)).mean() for _ in range(BOOTSTRAP_SAMPLES)]
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(differences.mean()), 4), "ci95": [round(float(low), 4), round(float(high), 4)]}


# ── Retrieval ──────────────────────────────────────────────
async def rankings(service: ProductSearchService, vectors: tuple, collection: str,
                   query_filter: Filter | None) -> dict[str, list[str]]:
    """Every candidate, best first, per method. Calls the native fusion directly
    so a failure stops the benchmark instead of switching to the fallback."""
    dense_vector, sparse_vector = vectors
    dense = await service._dense_query(dense_vector, CANDIDATE_DEPTH, query_filter, collection)
    sparse = await service._sparse_query(sparse_vector, CANDIDATE_DEPTH, query_filter, collection)
    hybrid = await service._native_fusion_search(
        dense_vector, sparse_vector, 2 * CANDIDATE_DEPTH, query_filter, collection,
    )
    return {
        "dense": [hit["payload"]["id"] for hit in dense],
        "sparse": [hit["payload"]["id"] for hit in sparse],
        "hybrid": [hit["id"] for hit in hybrid],
    }


async def evaluate_case(service: ProductSearchService, case: Case, collection: str, rated_only: bool) -> dict[str, Any]:
    vectors = await service._vectorize_query(case.query)
    # The limits /search and /ask read from the question ("under $25").
    limits = add_price_limits(case.query, None, collection)
    found = await rankings(service, vectors, collection, build_product_filter(limits))
    row = {
        "query_id": case.query_id, "query": case.query, "rated": len(case.gains), "exact": len(case.exact),
        "price_limited": limits is not None,
        "methods": {method: score(found[method], case) for method in METHODS},
        "best_possible_ndcg_at_10": best_possible_ndcg(found["hybrid"], case.gains, 10),
        "top_10": found["hybrid"][:10],
    }
    if rated_only:
        only = Filter(must=[HasIdCondition(has_id=[resolve_point_id(product_id) for product_id in case.gains])])
        ranked = await rankings(service, vectors, collection, only)
        row["rated_only"] = {method: rated_only_ndcg(ranked[method], case.gains, 10) for method in METHODS}
        row["rated_only"]["random"] = rated_only_ndcg([], case.gains, 10)
    return row


def summarize(rows: list[dict[str, Any]], rated_only: bool) -> dict[str, Any]:
    def column(method: str, metric: str) -> list[float | None]:
        return [row["methods"][method][metric] for row in rows]

    metrics = rows[0]["methods"]["hybrid"]
    summary = {
        "catalog_search": {m: {metric: average(column(m, metric)) for metric in metrics} for m in METHODS},
        "hybrid_minus": {
            other: {metric: paired_difference(column("hybrid", metric), column(other, metric))
                    for metric in ("ndcg_at_10", "hit_at_5", "mrr_at_10")}
            for other in ("dense", "sparse")
        },
        "best_possible_ndcg_at_10": average([row["best_possible_ndcg_at_10"] for row in rows]),
        "price_limited_queries": sum(row["price_limited"] for row in rows),
    }
    if rated_only:
        values = {method: [row["rated_only"][method] for row in rows] for method in (*METHODS, "random")}
        summary["rated_only_ndcg_at_10"] = {method: average(column) for method, column in values.items()}
        summary["rated_only_hybrid_minus"] = {
            other: paired_difference(values["hybrid"], values[other]) for other in ("dense", "sparse", "random")
        }
    return summary


# ── Run ────────────────────────────────────────────────────
def check_marker(marker: dict[str, Any] | None, dataset: str, revision: str, points: int) -> None:
    """Scores only mean something for the complete catalog the ratings belong to."""
    expected = {"dataset": dataset, "revision": revision, "scope": FULL, "status": COMPLETE, "points": points}
    wrong = [f"{key} is {(marker or {}).get(key)!r}, expected {value!r}"
             for key, value in expected.items() if (marker or {}).get(key) != value]
    if wrong:
        raise BenchmarkError(f"The collection does not hold the complete {dataset} catalog: {'; '.join(wrong)}.")


async def run(dataset: str, data_dir: Path | None = None, max_queries: int | None = None) -> dict[str, Any]:
    # Thousands of queries must not be sent to LangSmith from a developer's .env.
    os.environ["LANGSMITH_TRACING"] = "false"
    loader, default_dir, collection, rated_only = DATASETS[dataset]
    cases, revision = loader(data_dir or default_dir)
    total, cases = len(cases), cases[:max_queries]

    service = ProductSearchService()
    try:
        await service._verify_schema(collection)
        marker = read_marker(await service.client.get_collection(collection))
        check_marker(marker, dataset, revision, (await service.client.count(collection, exact=True)).count)
        rows = []
        for number, case in enumerate(cases, start=1):
            rows.append(await evaluate_case(service, case, collection, rated_only))
            if number % 100 == 0:
                logger.info(f"{number}/{len(cases)} queries")
    finally:
        await service.close()

    return {
        "dataset": dataset, "collection": collection, "marker": marker,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "retrieval": {**retrieval_config(), "price_limits_from_query": collection in PRICE_AWARE_COLLECTIONS},
        "queries": len(cases), "queries_available": total, "partial_run": len(cases) < total,
        "rated_products_per_query_median": percentile([len(case.gains) for case in cases], 0.5),
        "metric_definitions": METRIC_DEFINITIONS,
        "summary": summarize(rows, rated_only),
        "rows": rows,
    }


def print_summary(report: dict[str, Any]) -> None:
    summary = report["summary"]
    print(f"\n{report['dataset']}: {report['queries']} queries" + (" (PARTIAL RUN)" if report["partial_run"] else ""))
    metrics = list(summary["catalog_search"]["hybrid"])
    print(f"{'':10}" + "".join(f"{metric:>14}" for metric in metrics))
    for method in METHODS:
        values = summary["catalog_search"][method]
        print(f"{method:10}" + "".join(f"{values[metric]['mean']!s:>14}" for metric in metrics))
    print(f"best possible ndcg_at_10 from the hybrid candidates: {summary['best_possible_ndcg_at_10']['mean']}")
    for other, differences in summary["hybrid_minus"].items():
        print(f"hybrid - {other}: " + ", ".join(
            f"{metric} {d['mean']} {d['ci95']}" for metric, d in differences.items()))
    if "rated_only_ndcg_at_10" in summary:
        ranked = summary["rated_only_ndcg_at_10"]
        print(f"rated products only, ndcg_at_10 over {ranked['hybrid']['queries']} queries: "
              + ", ".join(f"{method} {value['mean']}" for method, value in ranked.items()))
        for other, d in summary["rated_only_hybrid_minus"].items():
            print(f"  hybrid - {other}: {d['mean']} {d['ci95']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--max-queries", type=int, help="Quick check on the first N queries; not a benchmark result.")
    args = parser.parse_args()
    if args.max_queries is not None and args.max_queries < 1:
        parser.error("--max-queries must be at least 1")
    try:
        report = asyncio.run(run(args.dataset, args.data_dir, args.max_queries))
    except BenchmarkError as exc:
        logger.error(str(exc))
        sys.exit(1)
    path = REPORTS_DIR / f"retrieval_{args.dataset}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    write_json(path, report)
    print_summary(report)
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
