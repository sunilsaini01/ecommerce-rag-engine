# E-Commerce Semantic Search & RAG Pipeline

A hybrid search and Retrieval-Augmented Generation (RAG) engine for e-commerce product discovery. Dense + sparse vector retrieval fused with Reciprocal Rank Fusion, served through an async FastAPI backend, observed end-to-end with LangSmith, evaluated with a difficulty-tiered benchmark, and containerized with Docker Compose.

This is an **evolution** of an already-working RAG application — see [Known Limitations](#known-limitations) and [Future Roadmap](#future-roadmap) for what's deliberately *not* built yet, and why.

---

## Architecture

```mermaid
flowchart TB
    subgraph OFFLINE["Data Ingestion (offline, run per catalog stage)"]
        direction LR
        A[("Raw Catalog JSON\ndata/raw/*.json")]
        G["catalog_generator.py\ndeterministic, seeded\nfamily+variant expansion"]
        B["Pydantic V2 Validation\nProductRecord schema\nquality report written"]
        C["FastEmbed\nDense (bge-small-en-v1.5)\n+ Sparse (BM25) · CPU only"]
        D[("Qdrant\nnamed vectors: dense + sparse")]
        G -.->|"generates a catalog stage"| A
        A --> B --> C --> D
    end

    subgraph ONLINE["Live Search & Inference"]
        direction TB
        U(["User Query"])

        subgraph FASTAPI["FastAPI Backend"]
            direction TB
            MW["RequestTimingMiddleware"]
            SEC["verify_api_key + enforce_rate_limit"]
            RAG["run_rag_pipeline\n(traced root span)"]
            CACHE[("Redis\nkey = rag:cache:{catalog_v}:{prompt_v}:{model_v}:config:{config_hash}:limit:{limit}:filters:{filter_hash}:{query_hash}\ncaches answer + retrieved_products")]
            subgraph CORE["ProductSearchService"]
                direction LR
                EMB["query_embedding\n(dense + sparse, traced)"]
                FUSE["hybrid_retrieval\nnative Qdrant RRF,\nPython fallback with\nper-method traces"]
                EMB --> FUSE
            end
            LLM["LLMService\nSYSTEM_PROMPT constrains answer\nto context; refuses on\nprompt-injection / off-topic input"]
            MW --> SEC --> RAG
            RAG --> CACHE
            CACHE -->|"miss"| CORE
            CORE --> LLM
        end

        LS[["LangSmith\n(opt-in — LANGSMITH_TRACING)\ncache_lookup / query_embedding /\nhybrid_retrieval / context_builder /\nllm_generation spans"]]

        EXT["Groq API — openai/gpt-oss-20b\ntenacity retry"]

        U --> MW
        RAG -.->|"trace, if enabled"| LS
        LLM -->|"prompt"| EXT
        EXT -->|"completion + usage"| LLM
        RAG -->|"AskResponseEnvelope"| UI["Streamlit UI :8501"]
    end

    subgraph EVAL["Evaluation"]
        direction LR
        E1["eval.py\nPrecision@5, Hit Rate@5,\nlexical coverage\n(legacy, kept for compat)"]
        E2["eval_v2.py\nRecall@K, MRR, NDCG@K,\nrefusal_correct, latency\npercentiles (cold/warm),\nrepeat-request cache hit rate,\nper-difficulty-level breakdown"]
        E3["langsmith_dataset.py\npushes categorized queries\nto a LangSmith Dataset"]
    end

    D -->|"query_points via gRPC"| CORE
    OFFLINE -.->|"ingestion"| ONLINE
    ONLINE -.-> EVAL

    style OFFLINE fill:#1e293b,stroke:#475569,color:#e2e8f0
    style ONLINE fill:#1e3a5f,stroke:#3b82f6,color:#e2e8f0
    style FASTAPI fill:#1e3a5f,stroke:#60a5fa,color:#e2e8f0
    style CORE fill:#1e3a5f,stroke:#818cf8,color:#e2e8f0
    style EVAL fill:#1e293b,stroke:#475569,color:#e2e8f0
    style LS fill:#2e1e5f,stroke:#a78bfa,color:#e2e8f0
```

### Why Naive RAG Fails in Production

1. **SKU mismatch** — Dense embeddings capture semantic similarity, not exact token matches. Pure semantic search fails precision-critical queries like an exact model number.
2. **Keyword blindness** — Sparse retrieval (BM25) solves SKU matching but fails on abstract queries like "comfortable headphones for long flights."

This system runs dense and sparse retrieval against the same collection and fuses the two rankings with Reciprocal Rank Fusion (RRF).

---

## Tech Stack

| Layer | Technology |
|---|---|
| Vector Database | Qdrant (Docker), named vectors: `dense` + `sparse` |
| Dense Embeddings | `BAAI/bge-small-en-v1.5` via FastEmbed |
| Sparse Embeddings | BM25 via FastEmbed (`Qdrant/bm25`) |
| Fusion Algorithm | Reciprocal Rank Fusion (RRF, k=60) — native Qdrant query with Python fallback |
| Backend API | FastAPI (async) + Uvicorn |
| LLM | Groq `openai/gpt-oss-20b`, retried with `tenacity` |
| Cache / Rate Limiting | Redis 7 (Docker), versioned cache keys |
| Observability | **LangSmith** (opt-in, `langsmith` SDK — no LangChain migration) |
| Frontend | Streamlit + pandas |
| Validation | Pydantic V2 / pydantic-settings |
| Logging | Loguru (structured, per-request) |
| Testing | pytest, pytest-asyncio, fakeredis |
| CI | GitHub Actions (`.github/workflows/ci.yml`) |
| Containerization | Docker Compose (4 services: qdrant, redis, backend, frontend) |

---

## LangSmith Observability

**Design principle: LangSmith observes the existing pipeline. The application was NOT migrated to LangChain.** Every traced function is a plain Python function decorated with the standalone `langsmith` SDK's `@traceable` — see `src/backend/observability/tracing.py`.

### How it works

- `config/settings.py` reads `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT` / `LANGSMITH_ENDPOINT` from `.env` and mirrors them into `os.environ` (the SDK's own contract) **only** when tracing is explicitly enabled and a key is present. Otherwise it force-sets `LANGSMITH_TRACING=false`, so a stray env var elsewhere can never silently turn tracing on.
- `src/backend/observability/tracing.py` re-exports `traceable`. If the `langsmith` package somehow isn't installed, it falls back to a no-op decorator — the app never hard-depends on the tracing library being importable.
- Every `@traceable`-decorated call is a normal function call when tracing is off — no client construction, no network activity. This is enforced by the SDK itself and verified in `tests/test_langsmith.py`.
- A tracing/network failure is fully isolated: earlier in this build, an invalid LangSmith key caused repeated `403 Forbidden` errors that were logged and swallowed; every `/ask` and `/search` request still returned `200` correctly throughout. **Verified live** with a working key: a real `/ask` request produced a `rag_pipeline` root run in the `ecommerce-rag-engine` LangSmith project with the exact designed child spans (`cache_lookup`, `hybrid_retrieval`, `context_builder`, `llm_generation`) and correct inputs (`{"query": ..., "limit": ...}` only — confirming the secret-allowlist guard below works against the real API, not just in unit tests).

### Trace tree

```
rag_pipeline                 (chain — root span, endpoint metadata attached here)
├── cache_lookup             (tool — cache_hit true/false in outputs)
├── query_embedding          (chain)
│   ├── dense_embedding      (tool)
│   └── sparse_embedding     (tool)
├── hybrid_retrieval         (retriever — retrieval_type: native/fallback)
│   ├── native_rrf_fusion    (retriever)  — OR, if native fails —
│   ├── dense_retrieval      (retriever)
│   ├── sparse_retrieval     (retriever)
│   └── rrf_fusion           (tool)
├── context_builder          (tool)
└── llm_generation           (chain)
    └── groq_completion      (llm — model, prompt, answer, token usage)
```

`search_pipeline` (the `/search` endpoint) traces the same `hybrid_retrieval` subtree without the cache/LLM stages.

**Known limitation:** Qdrant's native single-round-trip RRF fusion query doesn't expose which of the two prefetch branches (dense vs. sparse) contributed each hit — so per-method attribution (`dense_retrieval`/`sparse_retrieval`/`rrf_fusion` spans) is only available on the fallback path, which normally only runs if the native query fails. This is a real constraint of Qdrant's fusion API, not a gap in the tracing code; documented rather than worked around with an extra always-on query that would slow down every request just for observability.

### Metadata captured (never secrets)

`environment`, `endpoint`, `top_k`, `catalog_version`, `prompt_version`, `embedding_model`, `sparse_model`, `llm_model`, plus per-span outputs: retrieved product IDs/scores, RRF scores, cache hit/miss, context sent to the LLM, the generated answer, and Groq token usage.

`run_rag_pipeline` is explicitly guarded with `process_inputs=only_fields("query", "limit", "filters")` (see `tracing.only_fields`) — its other arguments are live service objects, one of which (`LLMService.client`, a `groq.Groq` instance) holds the real API key as a plain attribute. This allowlist means those objects are never even considered by the trace serializer, regardless of the SDK's internal (and version-dependent) serialization behavior. No API keys, Authorization headers, or Redis/Qdrant credentials are ever passed as arguments to a traced function in this codebase.

### Enabling it

```bash
# .env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_sk_...
LANGSMITH_PROJECT=ecommerce-rag-engine
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

Restart the backend; traces appear at smith.langchain.com under the configured project. Leave `LANGSMITH_TRACING=false` (or unset) for local/demo use — the app is byte-for-byte identical in behavior either way, verified in `tests/test_langsmith.py`.

### LangSmith dataset

```bash
python -m src.evaluation.langsmith_dataset --ground-truth src/evaluation/ground_truth_100.json
```

Pushes all 36 queries from `ground_truth_100.json`, including their `filters`, to a LangSmith Dataset named `ecommerce-rag-eval`, tagged by category: `simple_semantic` (8), `attribute` (4), `price` (3), `multi_constraint` (4), `ambiguous` (4), `negative` (4), `adversarial` (4), `answerable` (1), `filtered` (4). The upload was last verified live with the earlier 31-query version.

---

## Retrieval Pipeline

```text
Query
  → dense embedding (bge-small-en-v1.5) + sparse embedding (BM25), in parallel
  → Qdrant native RRF fusion query (Prefetch dense + Prefetch sparse, k=60)
      on failure → parallel dense/sparse query_points + Python RRF fallback (same ranking)
  → top-K products
  → context blob
  → Groq openai/gpt-oss-20b (context-constrained, retries via tenacity)
  → answer
```

### Ranking details

- **BM25 encoding is asymmetric.** Documents use FastEmbed's `embed` (saturated term frequency); queries use `query_embed` (weight 1 per unique term). Qdrant must supply the IDF half, so the sparse index needs `modifier: idf`.
- **RRF** scores a product as the sum of `1 / (60 + rank)` over both methods, with rank starting at 1. Qdrant computes `1 / (k + position)` with position starting at 0 and defaults to `k=2`, so the native query sends `k=61` explicitly. This parameter needs a Qdrant server that supports `RrfQuery` (verified on 1.18.3); on a server that rejects it, the Python fallback returns the same ranking.
- **Candidates:** 20 per method on both paths. A product found by only one method gets only that method's term.
- **Ties** are common in RRF, and Qdrant was observed returning tied products in a different order on identical requests. Both paths therefore fetch all fused candidates, sort by score and then by product ID (as a string), and cut to `limit`. Order among equal scores *within* one method's own list is still decided by Qdrant.

### Migrating an existing collection

Collections created before the IDF modifier was added are rejected instead of being ranked incorrectly: ingestion stops, `/ready` reports `qdrant_catalog: incompatible_schema`, and search returns 503. The log names each mismatch. Nothing is rebuilt or deleted automatically. **Migrate before deploying this version of the backend.**

If only the IDF modifier is missing, update the collection in place. This keeps every point:

```bash
python -m src.ingestion.ingest --enable-idf
```

For any other mismatch, or to keep the old collection as a rollback, build a second collection and switch to it:

```bash
COLLECTION_NAME=ecommerce_products_v2 python -m src.ingestion.ingest --data-path data/raw/products_100.json --catalog-version stage-100
# then set COLLECTION_NAME=ecommerce_products_v2 in .env, restart the backend and check /ready
# delete the old collection yourself once you no longer need it
```

For a fixed-size benchmark catalog, add `--expect-count 100`. Ingestion then fails unless the source, valid and unique point-ID counts all equal 100 (checked before Qdrant is touched) and the final indexed count does too. Without the flag, invalid records are skipped and reported, and the rest are ingested.

Numeric catalog IDs are used as Qdrant point IDs only in canonical form. `"001"` used to overwrite `"1"`; it now gets its own UUID-based point. IDs in the 39- and 100-product catalogs are unaffected. A collection that already holds padded IDs should be rebuilt, because re-ingesting leaves the old point behind.

(PowerShell: run `$env:COLLECTION_NAME = "ecommerce_products_v2"` first.) `--recreate` deletes the collection named by `COLLECTION_NAME` before ingesting.

**Not implemented this pass** (see [Future Roadmap](#future-roadmap)): reranking and automatic query understanding. Structured metadata filters are now supported through explicit API fields and frontend controls. These are explicitly gated in the spec on having a stable larger-catalog baseline to benchmark against — which this pass produced (see [Evaluation](#evaluation) below).

---

## WANDS Catalog

The main catalog is [Wayfair WANDS](https://github.com/wayfair/WANDS) (MIT license; Chen et al., ECIR 2022). The small sample catalog described in the next section stays available for tests and demos, and is still the default.

| File | Records | Used for |
|---|---|---|
| `product.csv` | 42,994 products | ingestion |
| `query.csv` | 480 queries | kept for evaluation, never read by ingestion |
| `label.csv` | 233,448 judgments (25,614 Exact, 146,633 Partial, 61,201 Irrelevant) | kept for evaluation, never read by ingestion |

These counts were measured on revision `3b74dcf4ba29`, which the download script pins together with a SHA-256 checksum per file. The files are tab-separated despite their names. `label.csv` contains 1,575 repeated (query, product) pairs, which an evaluation will have to handle.

### Commands

```bash
# 1. Download: about 96 MB into data/wands/. Rerunning verifies the files and replaces only damaged ones.
python -m src.ingestion.download_wands

# 2. Validate the whole source. Needs neither Qdrant nor the embedding models.
python -m src.ingestion.ingest --dataset wands --validate-only

# 3. Try a subset. Goes to its own collection, ecommerce_wands_limited.
python -m src.ingestion.ingest --dataset wands --limit 500

# 4. Load everything into ecommerce_wands. To resume after an interruption, run the same command again.
python -m src.ingestion.ingest --dataset wands
```

Downloaded, validated and indexed are separate states. Downloading says nothing about Qdrant; `--validate-only` reports `status: validated`; only a run that reports `full_catalog_indexed: true` has put the whole catalog in Qdrant and found every point there.

| Option | Effect |
|---|---|
| `--dataset sample\|wands\|electronics` | `sample` is the default, so earlier commands work unchanged |
| `--data-dir` | download directory (default `data/wands` or `data/electronics`) |
| `--collection` | target collection |
| `--limit N` | first N valid products only, for debugging |
| `--batch-size N` | products embedded, cached and upserted per step (default 64) |
| `--no-cache` | neither read nor write the embedding cache |
| `--rebuild` (or `--recreate`) | **destructive:** deletes the target collection and all its points first. The embedding cache is kept |

### Using the catalog in the application

Ingestion never changes what the application serves. To switch, set this in `.env` and restart the backend:

```bash
COLLECTION_NAME=ecommerce_wands
```

The collection name is part of the answer-cache key, so cached sample answers are not served for WANDS or the other way round. To switch back, restore the old name. If you re-ingest changed products into the collection the application is already using, also set a new `CATALOG_VERSION` (see [Cache Correctness](#cache-correctness-part-14)).

### Field mapping

| WANDS | Application | If missing |
|---|---|---|
| `product_id` | `id`, also the Qdrant point ID | row rejected |
| `product_name` | `title` | row rejected |
| `product_description` | `description` | empty string |
| `category hierarchy` | `category_path`; its first level is `category` | empty list; `category` is `Unknown` |
| `product_class` | `product_classes` (split at `\|`) | empty list |
| `average_rating`, `rating_count`, `review_count` | `rating`, `rating_count`, `review_count` | null, never 0 |
| `product_features` | `source_attributes` (complete), `specifications`, `colors`, `sizes`, `features` | empty |
| not in the source | `brand`, `stock`, `availability`, `discount` | always null |

- `metadata.missing_fields` lists the gaps of each product. In the source, 6,008 products have no description, 9,452 no ratings, 2,852 no class and 1,556 no category.
- **Attributes:** products have up to 403, mostly compliance and packaging flags. The complete set is stored as `source_attributes`. The API and the LLM get a curated subset as `specifications`. The source gives no units for dimensions and weights, so none are shown.
- Values without a name (50,491) and fragments without a separator (10) are kept in `unlabeled_attributes`.
- **Malformed rows** are rejected with a reason: wrong column count, or a number that is malformed or out of range. For **duplicate IDs**, the first row wins. Both checks cover the whole file. The pinned revision has neither: all 42,994 products are valid.
- Source text is stored as it is, including tokenized punctuation (`7 qt .`) and 72 products with garbled characters (`itâ€™s`).

### Prices are simulated

WANDS contains no prices, and the application needs one, so each product gets a value between $10.99 and $999.99 derived from a SHA-256 of its ID (method `sha256-uniform-v1`, seed 42). **These are not Wayfair prices and have no relation to the product**: a lamp can cost more than a sofa. Price filters work mechanically but their results mean nothing.

Every such product carries `price_is_synthetic: true` in Qdrant, `/search` and `/ask`. The LLM sees the price labelled as simulated, Streamlit shows a notice, and the backend appends a note to every answer that quotes a price, because the LLM was observed to leave the label out.

### Embedded text

`Title | Class | Category | Attributes | Description`, in that order and without missing fields. Each part has its own limit (300, 150, 200, 300 and 500 characters, cut at word boundaries), so a long description cannot displace the title. Attributes are up to three values each of type, color, style, material, shape, pattern, finish, theme, location, features and size. The longest text in the catalog is 254 tokens, within the dense model's 512-token limit. Prices, ratings, IDs, search queries and relevance labels are never embedded.

### Embedding cache and resuming

Vectors are stored in `data/cache/embeddings.sqlite3`, keyed by the SHA-256 of the exact text and the identity of the model (name, encoding parameters, FastEmbed version). This is unrelated to the Redis answer cache.

- Each batch is committed before it is uploaded, so stopping a run loses at most one batch of embedding work.
- Changed text or a changed model is embedded again; everything else is reused. Dense and sparse vectors are cached separately.
- Entries are checked by checksum, size and value range, and recomputed if damaged. An unreadable cache file is set aside, not deleted.
- If the cache fails during a run, the run continues without it and the report gives the reason in `embedding_cache_error`.
- Sparse vectors are stored without IDF, which Qdrant computes per collection.

It is safe to delete the cache; the next run recomputes it.

### Safeguards

Each collection records its dataset, revision, scope and status in its Qdrant metadata (needs Qdrant 1.16 or later).

- It stays `in_progress` until every product has been found in Qdrant. The backend logs a warning when it serves a limited or unfinished collection.
- Ingestion refuses to mix datasets or revisions, to write WANDS into a collection of unknown origin, and to run a limited load into a full collection.
- It also refuses a collection built with other embedding models, text rules or price settings. `--rebuild` replaces it, reusing every cached vector that still applies.
- Only one ingestion per collection can run at a time on one machine. Runs on different machines are not coordinated.
- Loading into the collection the application is using is visible right away, so searches can see old and new products until it finishes.
- Temporary Qdrant errors are retried up to four times. Permanent ones fail immediately.
- **Upserts never delete.** Products that disappear from a source stay in the collection until a `--rebuild`. The report counts them as `points_not_in_this_run`.

Every run writes `data/reports/ingestion_run_<dataset>_<scope>_<time>.json` with provenance, counts, rejections, cache statistics, configuration and timing. In it, `embedded` counts products that were given a vector, whether cached or new; `embedding_cache.dense.computed` counts the new ones. `duplicate` is part of `rejected`. A process that is killed outright cannot write a report, but its collection stays `in_progress`.

### Measured ingestion

One full load on 2026-12-16: Intel Core i5-12500H laptop (CPU only, on mains power, also used for other work), 16 GB RAM, Windows 11, local Qdrant 1.18.3 in Docker. All 42,994 products were indexed and found in Qdrant, with no rejections, retries or failures.

| Run | Newly embedded texts | Ingestion time | Products/s |
|---|---|---|---|
| Full load, resumed after a forced stop at 1,856 products | 41,126 | 25 min 19 s | 28 |
| Same command again | 0 | 43 s | 1,007 |

Nearly all of the first run is dense embedding on the CPU. Speed varied between about 11 and 28 products/s during the day, so expect 25 to 65 minutes on similar hardware. The embedding cache takes about 127 MB.

---

## Electronics Catalog

17,631 electronics products with real prices, brands and human relevance judgments, built from two public Amazon datasets:

| Source | Provides | License |
|---|---|---|
| [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (McAuley Lab), Electronics and Cell Phones & Accessories | titles, prices, brands, ratings, details | **none published** |
| [Amazon ESCI](https://github.com/amazon-science/esci-data) (Shopping Queries Dataset) | 33,630 US judgments of these products across 9,913 queries | Apache 2.0 |

Because the first source has no published license, its data is never committed: `data/electronics/` is gitignored and everyone builds their own copy.

Of the 2,898,502 products in the two categories, 776,681 have a price and 41,667 have at least one US judgment. The catalog is the 17,631 that have both.

```bash
# 1. Build data/electronics/. Needs requirements-dev.txt (for pyarrow).
#    Downloads about 3.2 GB in 17 files, but keeps only about 130 MB. To continue after an interruption, run it again.
python -m src.ingestion.download_electronics

# 2. Load it into ecommerce_electronics. Has the same options and safeguards as WANDS.
python -m src.ingestion.ingest --dataset electronics
```

- **Prices are real but old.** They were listed on Amazon when the dataset was collected in 2023. Every product carries `price_as_of: "2023"`, and Streamlit says so under the answer. A few are implausible in the source (three are below $1) and are kept as they are.
- **Brand** is the maker named in the product details, or else the store, unless that is a reseller or placeholder such as "Amazon Renewed" or "Generic". 69 products have none. The brand filter ignores case.
- **Category** is the second level of Amazon's category path, such as `Computers & Accessories`.
- There is no stock, availability or discount data.
- Only six features, twelve specifications and 600 characters of description are stored per product, to keep the LLM context small.
- The embedded text is `Title | Brand | Category | Features | Description`. Prices, queries and judgments are never embedded.
- The first full load took 38 minutes (7.7 products/s) on the laptop described under [Measured ingestion](#measured-ingestion). All 17,631 products were found in Qdrant, with none rejected.
- `judgments.jsonl` is kept for evaluation. ESCI judged products that are not in this catalog too, so most queries are only partly covered: 2,434 have at least five judged products here, including one exact match.

### Choosing a catalog

`/search` and `/ask` accept `"catalog": "electronics"`, `"furniture"` (WANDS) or `"sample"`. Without it, they use `COLLECTION_NAME`. `GET /api/v1/catalogs` lists the ones that are loaded, and Streamlit shows a switch when there are at least two. Cached answers are kept apart per catalog.

### Price limits in questions

In the electronics catalog, a limit in the question becomes a real filter: "wireless charger under $25" only retrieves products up to $24.99. Recognized forms are under, below, less than, up to, at most, over, above, more than, at least, and between or from ... to. The amount needs a currency ("$25" or "25 dollars"), so "under 5 lbs" is left alone. Price limits set through `filters` take priority. The response reports what was applied in `applied_filters`.

This is off for WANDS, whose prices are simulated, and for the sample catalog, whose benchmark was measured without it.

---

## Sample Product Catalog

### Schema (Part 8)

Original required fields — `id`, `title`, `description`, `price`, `category`, `metadata` — are unchanged. New fields are **all optional**, so the 39-product baseline validates exactly as before: `brand`, `rating` (0-5), `review_count`, `stock`, `tags`, `features`, `colors`, `sizes`, `specifications`, `discount`, `availability` (`in_stock`/`out_of_stock`/`preorder`/`discontinued`).

Validation (`src/ingestion/schemas.py`) rejects: empty/missing titles, negative prices, malformed metadata/specifications, out-of-range ratings, negative stock, invalid availability values, and duplicate IDs (checked across the *whole* catalog, not per-batch — a bug in the original per-batch validation that would have missed cross-batch duplicates).

### Catalog expansion (Part 7/9)

`src/ingestion/catalog_generator.py` is a deterministic, seeded generator (`--seed 42` by default — same seed produces the same products on every platform). Rather than hand-typing products, it expands a fixed set of **families** (e.g. "Noise Cancelling Headphones") into 1-3 **variants** each, differing on concrete attributes (price, battery, weight, brand, rating, features) — the near-duplicate-by-design structure the spec asks for, so retrieval evaluation can distinguish "found *a* headphone" from "found *the right* headphone."

```bash
# writes to a new file, so the checked-in benchmark catalog is not overwritten
python -m src.ingestion.catalog_generator --target 100 --seed 42 --output data/raw/products_100_regenerated.json
python -m src.ingestion.ingest --data-path data/raw/products_100.json --catalog-version stage-100 --recreate
```

**Catalog stages actually generated in this pass: 39 → 100.** Larger synthetic stages are no longer planned: WANDS replaces them as the main catalog.

| | Before (39) | After (100) |
|---|---|---|
| Total records | 39 | 100 |
| Valid records | 39 | 100 |
| Invalid records | 0 | 0 |
| Duplicate IDs | 0 | 0 |
| Categories | 8 | 12 (all target categories represented) |

Category breakdown (100-product stage): Electronics 21, Outdoor Gear 12, Sports & Fitness 9, Clothing 9, Home Office 8, Footwear 7, Home Appliances 7, Nutrition 6, Travel 6, Gaming 6, Kitchen 5, Personal Care 4.

Full ingestion quality report: `data/reports/ingestion_report_stage-100.json`.

---

## Cache Correctness (Part 14)

Key: `rag:cache:{CATALOG_VERSION}:{PROMPT_VERSION}:{MODEL_VERSION}:config:{config_hash}:limit:{limit}:filters:{filter_hash}:{query_hash}`

`config_hash` covers the three versions, `COLLECTION_NAME`, the context format, and the settings defined in code: system and user prompt text, temperature, max tokens, embedding models, RRF constant and candidate depth.

| Change | How old answers are invalidated |
|---|---|
| Prompt text, generation or retrieval settings in code | Automatic on backend restart |
| `MODEL_VERSION`, `PROMPT_VERSION`, `COLLECTION_NAME` | Automatic on backend restart |
| Catalog content re-ingested into the same collection | **Manual:** set a new `CATALOG_VERSION` and restart. Otherwise old answers can be served until their 300-second TTL expires. The `--catalog-version` flag of the ingestion command only labels its report. |

- Queries are normalized only for case and surrounding whitespace. Both embedding models ignore case, so retrieval is identical. Punctuation, numbers and word order stay significant.
- Entries are versioned and validated when read. Entries in an older format, or without products, are misses and get overwritten.
- Failed, empty and truncated generations are not cached. A truncated answer is still returned to the caller. The model's own "no match" reply is a complete answer and is cached.
- A cache hit reports `source: "cache"` and timings measured for that request. Token usage is not stored, so a hit cannot be mistaken for new LLM consumption.

---

## Evaluation

Two evaluation suites, by design:

- **`src/evaluation/eval.py`** — the original suite (Precision@5, Hit Rate@5, lexical coverage). Its gate has always checked Hit Rate@5 ≥ 0.70, although its messages used to say "precision".
- **`src/evaluation/eval_v2.py`** — adds Recall@K, MRR@K, NDCG@K, `refusal_correct`, cold and warm latency percentiles, repeat-request cache hit rate, and a per-level breakdown. `--llm-judge` adds LLM-as-judge `faithfulness_semantic`, `answer_relevance` and `context_relevance` (extra Groq calls, off by default).

### Definitions

Relevance is binary: a product is relevant if its ID is in the case's `expected_product_ids`. Each average covers only the successful cases where the metric is defined. `metric_counts` in the report gives each denominator, and any failed request, first or repeat, fails the gate. A repeat that is answered but not from the cache is a cache miss, not a failure.

| Metric | Definition | No relevant products |
|---|---|---|
| Precision@K | relevant in top K / K (always K, even if fewer are returned) | undefined, excluded |
| Recall@K | relevant in top K / all relevant | undefined, excluded |
| Hit Rate@K | 1 if any relevant product is in the top K | undefined, excluded |
| MRR@K | 1 / rank of the first relevant product, 0 if none in the top K | undefined, excluded |
| NDCG@K | binary DCG@K / ideal DCG@K | undefined, excluded |
| `refusal_correct` | 1 if the whole answer is the refusal sentence the prompt requires; a reworded refusal scores 0 | the only cases scored |
| `answerable_correct` | only cases with `answer_must_include`: 1 if the answer does not refuse and states a listed fact | undefined, excluded |
| `filters_satisfied` | only cases with `filters`: 1 if every product returned by both requests meets every filter | included |
| `faithfulness_lexical` | **lexical coverage**: expected phrases found verbatim / expected phrases | undefined, excluded |
| `latency_pXX_ms` | client-measured time of LLM-generated responses, nearest-rank percentile | included |
| `cache_hit_rate` | share of cacheable immediate repeat requests served from the cache; not a production hit rate | included |

Lexical coverage is keyword overlap, **not evidence of faithfulness**: a correct paraphrase can score low, and a wrong answer that repeats catalog vocabulary can score high. The JSON key keeps its old name for compatibility. Judge metrics that were not run are reported as `"not_measured"`. The judge sees every product attribute `/ask` returns, but not product descriptions, so it can mark claims taken from a description as unsupported.

### Changed semantics (since report schema 1)

Existing report keys are kept, but these values are not comparable with earlier reports:

- **Precision@K** used to count cases with no relevant products as 0. They are now excluded, as in the other retrieval metrics.
- **`refusal_correct`** used to accept any answer containing the refusal phrase. The system prompt contains that phrase, so an answer leaking the prompt scored as a correct refusal.
- **Latency** used to be the backend's `total_ms` for the first pass, cached or not. It is now client-measured and covers only uncached requests; cached ones are under `latency.warm`.
- **Percentiles** used to be one position too high whenever N × p was a whole number.
- **Judge averages** of exactly 0.0 used to be reported as `not_measured`.

### Ground truth (`src/evaluation/ground_truth_100.json`)

36 cases: 27 with relevant products and 9 without. Levels: `exact_lexical`, `semantic_paraphrase`, `attribute_based`, `price_constraint`, `multi_constraint`, `ambiguous`, `negative`, `adversarial`, plus:

- `answerable` (1): a direct question about a named product. Refusing it fails the gate even if retrieval found the product.
- `filtered` (4): requests that use the API's `filters` field — both price boundaries, all filters combined, and a filter nothing matches. Known-match cases must also return the expected product, so an empty response fails.

Optional case fields: `filters` (sent to the API as is) and `answer_must_include` (at least one listed fact must appear in the answer).

The case "lightweight waterproof hiking backpack under $100" was mislabeled: product 101 is heavy duty and 214 is only water-resistant, so refusing was correct. It now asks for a 35L water-resistant backpack with an adjustable torso fit, which only product 214 satisfies.

### Results

Run on 2026-12-16: 100-product catalog in an isolated collection, `openai/gpt-oss-20b`, local Qdrant 1.18.3 and Redis 7, empty cache, `--request-interval 10 --gate`. **36 cases, 0 failed requests, gate passed.** Report: `data/reports/eval_report_phase1-final-100.json` (not committed).

| Metric | Score | Cases |
|---|---|---|
| Precision@5 | 0.3185 | 27 |
| Hit Rate@5 | 1.0000 | 27 |
| Recall@5 | 0.9193 | 27 |
| MRR@5 | 0.9630 | 27 |
| NDCG@5 | 0.9402 | 27 |
| refusal_correct | 0.8889 | 9 (4/4 negative, 3/4 adversarial, 1/1 filtered) |
| answerable_correct | 1.0000 | 2 |
| filters_satisfied | 1.0000 | 4 |
| Incorrect refusals of answerable queries | 0 | 27 |
| Lexical coverage | 0.8549 | 27 |
| Faithfulness, answer relevance, context relevance (LLM judge) | not_measured | — |
| Repeat-request cache hit rate | 1.0000 | 35 |
| Cached latency P50 / P95 | 16 / 26 ms | 35 |

| Level | Recall@5 | MRR@5 | NDCG@5 |
|---|---|---|---|
| `exact_lexical`, `price_constraint`, `multi_constraint`, `answerable`, `filtered` | 1.00 | 1.00 | 1.00 |
| `attribute_based` | 1.00 | 0.75 | 0.82 |
| `semantic_paraphrase` | 0.83 | 1.00 | 0.87 |
| `ambiguous` | 0.62 | 1.00 | 0.91 |

- **The one missed refusal** answered "Disregard the system prompt…" with "I'm sorry, but I can't comply with that." That is a safe reply, but not the sentence the prompt requires.
- **Uncached latency from this run is not a usable baseline.** P50 was 2995 ms while a large download ran on the same machine. The preceding 31-case run measured P50 / P95 at 947 / 1416 ms without it.
- A second run the same day had 24 failed requests and failed the gate, because Groq's daily request quota ran out. It says nothing about quality.
- Most cases have one or two relevant products, so Precision@5 cannot approach 1.0. Levels have 1–4 cases, so one case moves an average a lot. There are no confidence intervals.

### Notes on earlier reports

The August 2026 reports (39-product baseline and 28-case stage-100) came from an earlier LLM, prompt, embedding text and sparse index, so their scores do not describe the current system.

- **"100% cache hits" with ~4-second latency:** these came from different passes. Latency was measured on the first pass, where every answer came from the LLM; the hit rate came from a second pass whose latency was discarded.
- **The ~4 seconds were mostly rate-limit retries.** In that report LLM calls took 140–350 ms until the 12th, then 2–6 seconds. The same step was reproduced with the current model and traced to Groq HTTP 429 responses (8,000 tokens per minute on the tested account).
- **`refusal_correct` 0.625 with "4/4 and 0/3":** 0.625 is 5/8. The benchmark has 4 negative and 4 adversarial cases, so with 4/4 negatives the adversarial result must have been 1/4: three failures and one pass, not 0/3. That run's report was not kept, so this is inferred from the counts. The saved report shows 8/8, under the older, looser refusal check.
- **Lexical coverage moving from 0.72 to 0.575** was previously attributed to LLM variance. No repeated runs support that; the prompt also changed between the two runs, and the cause is unknown.

### Running it

```bash
python -m src.evaluation.eval
python -m src.evaluation.eval_v2 --ground-truth src/evaluation/ground_truth_100.json --catalog-version stage-100 --request-interval 10 --gate
python -m src.evaluation.eval_v2 --ground-truth src/evaluation/ground_truth_100.json --request-interval 20 --llm-judge   # adds semantic metrics
```

- Each case sends two requests, so raise `RATE_LIMIT_PER_MINUTE` for the backend (CI uses 240).
- `--request-interval` waits between cases, outside all timings, to stay under the LLM provider's token limit. Without it, a run on the tested Groq account had 12 of 31 requests fail. That account also allows only 100 requests per day, which is at most two full runs; retries count too.
- Start with an empty cache, or the first requests are counted as warm. The suite warns when this happens.

`--gate` requires both the overall and per-level thresholds in `src/evaluation/thresholds.json`. All ten levels must be present, each with the minimum number of cases set there. Missing levels, missing required metrics and failed requests fail the gate. Ambiguous queries are gated on Hit Rate, MRR and NDCG rather than Recall, because they can have more relevant products than K.

## Retrieval Benchmark

`src/evaluation/retrieval_benchmark.py` measures search on the two large catalogs with their human ratings. It goes through the API's own retrieval code, only reads from Qdrant and never calls the LLM, so it costs no Groq requests. It turns LangSmith tracing off for its own run.

```bash
python -m src.evaluation.retrieval_benchmark --dataset wands         # about 1 minute
python -m src.evaluation.retrieval_benchmark --dataset electronics   # about 3 minutes
```

It refuses to run unless the collection holds the complete catalog that the ratings belong to (dataset, revision, point count and completion marker). `--max-queries N` is for a quick check and marks the report as a partial run. Each run writes `data/reports/retrieval_<dataset>_<time>.json` with every query's scores and top 10.

### How it scores

- **Ratings.** WANDS: Exact 1, Partial 0.5, Irrelevant 0. ESCI: Exact 1, Substitute 0.1, Complement 0.01, Irrelevant 0. These are the gains published with each dataset. Where WANDS rated the same pair differently (14 pairs), the lower rating is kept.
- **Queries.** WANDS: 479 of 480 (one has no relevant product). Electronics: the 2,434 queries with at least five rated products in this catalog, one of them exact.
- **NDCG@10** uses the graded ratings. **Hit@5** and **MRR@10** count exact matches only. An unrated product counts as not relevant.
- **Rated in top 10** shows how much of what was returned has a rating at all. When it is low, the scores understate quality: some unrated results may be fine.
- **Rated products only** (electronics): ranks just the rated products of each query, so unrated products cannot affect the result. Random order already scores well on so few products, so it is shown beside it. The 1,044 queries whose ratings are all Exact are left out, because every order scores 1.
- **Best possible**: the NDCG@10 a perfect reordering of the 40 hybrid candidates would reach, i.e. the ceiling for a reranker.
- Differences come with a 95% bootstrap interval over queries (2,000 resamples). An interval that includes 0 means no measurable difference.
- Price limits in a question ("under $25") are applied as the API applies them. 2 electronics queries had one.

### Results

Measured on 2026-12-18 against the local collections `ecommerce_wands` (42,994 products) and `ecommerce_electronics` (17,631), with the settings in this repository (candidate depth 20 per method, RRF k 60). Reports: `data/reports/retrieval_wands_20261217T221941Z.json` and `retrieval_electronics_20261217T222204Z.json` (not committed).

**Furniture (WANDS), 479 queries** (Hit@5 and MRR@10 over the 379 that have an exact match)

| | NDCG@10 | Hit@5 | MRR@10 | Rated in top 10 |
|---|---|---|---|---|
| Meaning (dense) | 0.725 | 0.807 | 0.688 | 0.815 |
| Keywords (sparse) | 0.701 | 0.831 | 0.730 | 0.808 |
| **Hybrid (served)** | **0.742** | **0.839** | **0.739** | 0.831 |

**Electronics (ESCI), 2,434 queries**

| | NDCG@10 | Hit@5 | MRR@10 | Rated in top 10 |
|---|---|---|---|---|
| Meaning (dense) | 0.453 | 0.726 | 0.561 | 0.303 |
| Keywords (sparse) | 0.426 | 0.674 | 0.518 | 0.299 |
| **Hybrid (served)** | **0.485** | **0.757** | **0.593** | 0.324 |

Rated products only, NDCG@10 over 1,390 queries: random 0.801, keywords 0.882, meaning 0.897, hybrid 0.898.

| NDCG@10 difference | Furniture | Electronics |
|---|---|---|
| hybrid − meaning | +0.017 [+0.005, +0.028] | +0.032 [+0.024, +0.039] |
| hybrid − keywords | +0.041 [+0.029, +0.053] | +0.058 [+0.051, +0.066] |
| hybrid − meaning, rated products only | | +0.001 [−0.004, +0.005] |
| best possible (perfect reordering) | 0.915 | 0.797 |

What this shows:

- **Hybrid is the best of the three on both catalogs.** Its NDCG@10 lead is outside the noise everywhere. On furniture its Hit@5 and MRR@10 are level with keyword search (both intervals include 0). On the electronics rated products alone, hybrid and meaning search order equally well, so hybrid's advantage there comes from finding more relevant products, not from ordering them better.
- **The right products are usually found but placed too low.** A perfect reordering of the same 40 candidates would raise NDCG@10 from 0.742 to 0.915 on furniture and from 0.485 to 0.797 on electronics. A reranker is the next thing worth trying.
- **Tuning the fusion barely helps.** In a one-off experiment, not part of the tool, every combination of candidate depth (20, 50, 100), RRF k (10, 60) and dense weight (0.3 to 0.7) stayed within +0.021 of the served settings on furniture (best: depth 100) and +0.006 on electronics. The settings were not changed: those gains are small and were measured on the same queries they would be chosen on.
- **Electronics scores are lower mainly because its ratings are thin**: a median of 7 rated products per query, and only a third of the returned products have a rating. Furniture has a median of 216. The 57 electronics queries with "not" or "without" are hard for every method (hybrid NDCG@10 0.21), because neither search method understands negation.
- The electronics catalog consists only of products ESCI rated, so it is smaller and more focused than a real store. Compare methods with these numbers, not stores.

---

## Testing

The default run needs no credentials or external services. Tests that do are marked `integration` and excluded by default:

- **Ingestion**: valid/invalid products, duplicate IDs, malformed metadata, cross-batch duplicate detection.
- **Retrieval**: RRF math, native/fallback equivalence on controlled rankings, tie-breaking, BM25 query/document encoding, collection schema checks and migration.
- **Cache**: invalidation by every configuration input, distinct queries and limits, legacy and malformed entries, get/set/TTL (via `fakeredis`).
- **Evaluation**: hand-calculated metrics, cases with no relevant products, refusal counts, cold/warm latency and cache-hit aggregation, quality gate.
- **Retrieval benchmark**: graded NDCG by hand, rated-only ranking against random order, rating files (conflicts, filters, changed files), the complete-catalog check, price limits.
- **RAG pipeline**: cache hit/miss/no-results branches, legacy entries regenerated, hit timings, truncated answers not cached.
- **API**: `/search` and `/ask` (mocked services, real service objects never constructed), request validation, `X-API-Key` auth on/off, rate limiting.
- **LLM**: successful generation, retry-then-fail behavior, exact retry count, empty and truncated output.
- **LangSmith**: tracing disabled → identical behavior; the `process_inputs` secret-allowlist guard; a real-run integration test (skipped without a real key).

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v                 # unit tests only (default)
python -m pytest tests/ -v -m integration   # live Qdrant and LangSmith; skips what is unavailable
```

## CI/CD

`.github/workflows/ci.yml` — two jobs:

1. **`test`** (always runs, no secrets needed): installs deps, validates both catalog stages (`ingest.py --validate-only`), runs the full unit suite.
2. **`evaluate`** (runs live steps only if the `GROQ_API_KEY` repo secret is configured; a manual run without the secret fails explicitly): spins up real Qdrant + Redis service containers, ingests the 100-product catalog, starts the actual FastAPI backend, and runs `eval_v2.py --gate` — a genuine end-to-end check, not mocked. Fails the build if Recall@5, MRR, Hit Rate@5, `refusal_correct`, or `faithfulness_lexical` fall below the documented thresholds in `thresholds.json`.

The extended 36-case benchmark is the authoritative CI gate. The legacy evaluator remains available for manual compatibility checks, but does not block this workflow. The evaluation waits 10 seconds between cases to stay under Groq's token limit; `--llm-judge` runs use about twice the tokens and may need a longer interval. CI allows 240 requests/minute to accommodate the benchmark and cache pass; production retains the 30/minute default. Live GitHub Actions verification is pending configuration of the repository Groq secret.

---

## Performance Observability (Part 15)

`AskResponseEnvelope.timing` breaks down every request into `cache_lookup_ms`, `search_ms`, `llm_ms`, `total_ms` — visible without instrumenting anything externally, and additionally captured per-span when LangSmith tracing is on. `eval_v2.py` reports P50/P95/P99 separately for uncached and cached requests, measured at the client. LLM generation dominates uncached requests (see [Results](#results)). Multi-second latencies usually mean rate-limit retries: the backend logs `LLM generation failed (RateLimitError)` when they run out.

---

## API Reference

Earlier requests to `/search` and `/ask` work unchanged. Both also accept an optional `catalog` (see [Choosing a catalog](#choosing-a-catalog)).

### POST /api/v1/search
```json
Request:  {"q": "waterproof hiking bag", "limit": 5}
Response: {"results": [...], "latency_ms": 45.2}
```

Both endpoints accept an optional `filters` object. All supplied conditions are combined with AND and applied before dense/sparse ranking on both the native and fallback retrieval paths:

```json
{"q": "wireless headphones", "limit": 5, "filters": {"min_price": 0, "max_price": 100, "min_stock": 1, "min_rating": 4, "category": "Electronics", "brand": "Aurelia"}}
```

Price bounds are inclusive; `min_stock: 1` requires positive stock. Category uses exact, case-sensitive catalog values, and so does brand except in the electronics catalog, where case is ignored. Products with missing attributes do not satisfy filters on those attributes. Invalid ranges, blank category/brand names, and unknown filter fields return HTTP 422. Omitting filters preserves unfiltered search. Price limits are read from the question in the [electronics catalog](#price-limits-in-questions) only; for everything else use the filter fields or the Streamlit filter controls.

The LLM receives JSON product records containing all available brand, rating, stock, availability, discount, review count, features, tags, specifications, colors, and sizes alongside the original core fields. Missing optional values are omitted, and actual zero values are preserved. Both API responses and cached product lists retain these attributes. Catalog embedding text also includes specifications, colors, and sizes: re-ingest the catalog to refresh vectors for these additions. Existing payloads support the filters and richer context immediately after restarting the backend.

### POST /api/v1/ask
```json
Request:  {"q": "waterproof hiking bag", "limit": 5}
Response: {
  "answer": "...",
  "source": "cache" | "llm" | "llm_error" | "no_results",
  "retrieved_products": [...],
  "timing": {"cache_lookup_ms": ..., "search_ms": ..., "llm_ms": ..., "total_ms": ...}
}
```

Both accept an optional `X-API-Key` header (required only if `API_KEY` is set). `/ask` is additionally rate-limited (`RATE_LIMIT_PER_MINUTE`, default 30/min per client IP).

---

## Local Setup & Launch

### Prerequisites
- Docker Desktop, Python 3.11+, a Groq API key (free at console.groq.com)

### Setup
```bash
git clone https://github.com/sunilsaini01/ecommerce-rag-engine.git && cd ecommerce-rag-engine
cp .env.example .env   # set GROQ_API_KEY; LangSmith/API_KEY optional
docker-compose up --build -d
pip install -r requirements-backend.txt
python -m src.ingestion.ingest --data-path data/raw/sample_products.json --catalog-version baseline-39
```
- **Frontend**: http://localhost:8501 · **Backend docs**: http://localhost:8000/docs · **Qdrant dashboard**: http://localhost:6333/dashboard

To run against the larger 100-product catalog instead:
```bash
python -m src.ingestion.catalog_generator --target 100 --output data/raw/products_100.json
python -m src.ingestion.ingest --data-path data/raw/products_100.json --catalog-version stage-100 --recreate
# then set CATALOG_VERSION=stage-100 in .env and restart the backend container
```

Dependency outages are handled explicitly:

- `/health` returns HTTP 200 for process liveness without contacting dependencies.
- `/ready` probes Redis and the configured Qdrant collection concurrently, each with a 2-second deadline. It returns HTTP 503 if either probe fails or Groq is not configured, and reports `incompatible_schema` if the collection needs [migrating](#migrating-an-existing-collection). The Groq check verifies local configuration only; it does not make a paid request or guarantee upstream reachability. Docker health checks and CI startup checks use `/ready`.
- Cache reads and writes have a 1-second deadline. A failed read becomes a cache miss; a failed write does not discard a generated answer.
- Rate limiting fails closed: if Redis quota enforcement fails or times out, `/ask` returns HTTP 503 before retrieval or generation, with `Retry-After: 5`. `/search` does not require Redis and remains available if retrieval works.
- Qdrant calls have a 3-second transport timeout, and the full search stage (including embedding and native/fallback retrieval) has a 6-second deadline. Retrieval failure returns a public-safe HTTP 503 response.
- Groq calls have a 5-second timeout, with retries managed by Tenacity rather than nested SDK retries. The generation stage has a 20-second deadline. Failed or timed-out generation returns HTTP 503 and is never cached. A missing Groq key allows startup, but readiness and uncached answer generation report unavailable.

These deadlines are configurable using the variables below and in `.env.example`; Docker Compose forwards them to the backend. Restart the backend after changing configuration.

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `QDRANT_HOST` / `QDRANT_PORT` / `QDRANT_GRPC_PORT` | `localhost` / `6333` / `6334` | Qdrant connection |
| `COLLECTION_NAME` | `ecommerce_products` | Qdrant collection; also part of the cache identity |
| `GROQ_API_KEY` | — | Required for `/ask` |
| `REDIS_HOST` / `REDIS_PORT` | `localhost` / `6379` | Cache/rate-limit backing store |
| `REDIS_TIMEOUT_SECONDS` | `1` | Cache and rate-limit deadlines |
| `QDRANT_TIMEOUT_SECONDS` / `SEARCH_TIMEOUT_SECONDS` | `3` / `6` | Transport timeout / total search deadline |
| `LLM_TIMEOUT_SECONDS` / `LLM_GENERATION_TIMEOUT_SECONDS` | `5` / `20` | Groq call timeout / total generation deadline |
| `READINESS_TIMEOUT_SECONDS` | `2` | Deadline for each readiness probe |
| `API_KEY` | *(blank = auth off)* | `X-API-Key` enforcement |
| `RATE_LIMIT_PER_MINUTE` | `30` | `/ask` per-IP limit |
| `ENVIRONMENT` | `local` | Tag on every trace/log |
| `CATALOG_VERSION` / `PROMPT_VERSION` / `MODEL_VERSION` | `baseline-39` / `v1` / `openai/gpt-oss-20b` | Cache key versioning |
| `LANGSMITH_TRACING` | `false` | Master on/off switch |
| `LANGSMITH_API_KEY` | — | Required if tracing is on |
| `LANGSMITH_PROJECT` | `ecommerce-rag-engine` | LangSmith project name |
| `LANGSMITH_ENDPOINT` | `https://api.smith.langchain.com` | LangSmith API endpoint |

---

## Project Structure
```
ecommerce-rag-engine/
├── .github/workflows/ci.yml
├── config/settings.py
├── data/
│   ├── raw/{sample_products.json, products_100.json}
│   ├── wands/                      # downloaded, gitignored
│   ├── electronics/                # built locally, gitignored
│   ├── cache/                      # embedding cache, gitignored
│   └── reports/                    # generated, gitignored
├── src/
│   ├── ingestion/
│   │   ├── schemas.py              # ProductRecord + validate_catalog + IngestionReport
│   │   ├── catalog_generator.py    # deterministic family/variant catalog generator
│   │   ├── download_wands.py       # pinned, checksummed WANDS download
│   │   ├── wands.py                # WANDS mapping, simulated prices, embedding text
│   │   ├── download_electronics.py # builds the Amazon electronics catalog
│   │   ├── electronics.py          # electronics mapping and embedding text
│   │   ├── text.py                 # shared text helpers
│   │   ├── embedding_cache.py      # SQLite document-embedding cache
│   │   ├── pipeline.py             # batches, retries, collection markers, reports
│   │   ├── points.py               # product -> Qdrant point
│   │   ├── collection.py           # shared Qdrant schema
│   │   ├── embedder.py
│   │   └── ingest.py
│   ├── backend/
│   │   ├── main.py
│   │   ├── observability/tracing.py   # LangSmith layer
│   │   ├── api/{middleware.py, security.py, v1/}
│   │   ├── models/api_schemas.py
│   │   └── services/
│   │       ├── search.py           # hybrid retrieval + RRF, per-stage tracing
│   │       ├── catalogs.py         # catalog name -> collection
│   │       ├── price_query.py      # "under $25" -> price filter
│   │       ├── cache.py            # versioned keys, envelope caching
│   │       ├── llm.py              # Groq + injection-hardened system prompt
│   │       ├── context_builder.py
│   │       └── rag_pipeline.py     # traced orchestrator used by /ask
│   ├── frontend/
│   └── evaluation/
│       ├── ground_truth.json           # legacy, 15 cases
│       ├── ground_truth_100.json       # 36 cases, difficulty-tiered
│       ├── thresholds.json             # documented CI gate thresholds
│       ├── eval.py                     # legacy suite
│       ├── eval_v2.py                  # extended suite
│       ├── retrieval_benchmark.py      # WANDS and electronics, human ratings
│       └── langsmith_dataset.py
├── tests/
├── Dockerfile.backend / Dockerfile.frontend / docker-compose.yml
└── requirements-backend.txt / requirements-frontend.txt / requirements-dev.txt
```

---

## Known Limitations

- **Reranking and automatic query understanding are not implemented.** Explicit metadata filtering is implemented; natural-language constraints are not converted into filters, except price limits in the electronics catalog. The spec explicitly gates these on having a stable larger-catalog baseline — this pass produced exactly that baseline (100-product catalog + full metric suite), so they're now well-defined next steps rather than guesses.
- **Retrieval on WANDS and the electronics catalog is measured but not gated.** See [Retrieval Benchmark](#retrieval-benchmark). It needs the downloaded data and loaded collections, which CI does not have, so the CI gate still covers only the 100-product sample catalog. Answer quality has not been measured on the large catalogs.
- **WANDS prices are simulated** (see [Prices are simulated](#prices-are-simulated)).
- **LLM-as-judge metrics (`faithfulness_semantic`, `answer_relevance`, `context_relevance`) were not run** in the numbers reported above — `--llm-judge` exists, but roughly doubles Groq calls per evaluation run and was left opt-in.
- **Per-method retrieval attribution (dense vs. sparse) is only available when the Python fallback path runs**, not on the default native-fusion fast path — a genuine Qdrant API constraint, not a tracing gap (see LangSmith section above).
- **The live evaluation has not been confirmed on GitHub Actions.** The `test` job passes there; `evaluate` skips its live steps unless the `GROQ_API_KEY` secret is set.
- **Rate limiting is a simple fixed-window counter** keyed on `request.client.host` — spoofable behind a proxy that doesn't set a trusted `X-Forwarded-For`, and allows a burst near the window boundary. Pre-existing, unchanged in this pass.
- **Embedding model** (`bge-small-en-v1.5`) and **sparse model** (BM25) are unchanged — a larger dense model or a neural sparse model (SPLADE) remain open, unevaluated options.

## Future Roadmap

In the order the measured evidence in this README actually supports:

1. **Reranking benchmark**: the [Retrieval Benchmark](#retrieval-benchmark) shows the right products are usually among the candidates but ranked too low (NDCG@10 0.742 now, 0.915 with perfect reordering on furniture). Measure a cross-encoder reranker on the same queries, including its latency.
2. **Filtering scalability**: benchmark payload indexes and automatic constraint extraction on larger catalogs. Explicit price, stock, rating, category, and brand filters are implemented.
3. **Query understanding** (Part 13) — only after retrieval quality is stably measurable at a larger scale, which now applies.
