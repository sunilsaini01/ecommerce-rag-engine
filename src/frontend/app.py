import os
import requests
import streamlit as st
from components.answer import answer_markdown
from components.catalogs import describe_price_limits, fetch_catalogs, select_catalog
from components.diagnostics import SYNTHETIC_PRICE_NOTICE, has_synthetic_prices, price_period, render_diagnostics

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
BACKEND_API_KEY = os.getenv("BACKEND_API_KEY", "")
REQUEST_HEADERS = {"X-API-Key": BACKEND_API_KEY} if BACKEND_API_KEY else {}


# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="E-Commerce Search Engine",
    page_icon="🛍️",
    layout="wide",
)

# ── Header ────────────────────────────────────────────────
st.title("🛍️ E-Commerce Semantic Search")
st.caption("Powered by Hybrid Dense + Sparse Retrieval · Reciprocal Rank Fusion · LLM Generation")
st.divider()

# ── Session State Init ────────────────────────────────────
if "last_answer" not in st.session_state:
    st.session_state.last_answer = None
if "last_source" not in st.session_state:
    st.session_state.last_source = None
if "last_timing" not in st.session_state:
    st.session_state.last_timing = {}
if "last_products" not in st.session_state:
    st.session_state.last_products = []
if "last_filters" not in st.session_state:
    st.session_state.last_filters = None

# ── Search Input ──────────────────────────────────────────
catalog = select_catalog(fetch_catalogs(BACKEND_URL, REQUEST_HEADERS))
has_stock_data = catalog not in ("furniture", "electronics")

query = st.text_input(
    label="Ask about a product",
    placeholder="e.g. waterproof hiking bag, wireless charger under $25...",
    max_chars=200,
)

filters = {}
with st.expander("Product filters"):
    col1, col2 = st.columns(2)
    with col1:
        min_price = st.number_input("Minimum price ($)", min_value=0.0, value=0.0)
        use_max_price = st.checkbox("Set maximum price")
        max_price = st.number_input("Maximum price ($)", min_value=0.0, value=100.0, disabled=not use_max_price)
        category = st.text_input("Category (exact catalog name)", max_chars=100)
    with col2:
        min_rating = st.number_input("Minimum rating", min_value=0.0, max_value=5.0, value=0.0, step=0.5)
        in_stock = st.checkbox(
            "In stock only", disabled=not has_stock_data,
            help=None if has_stock_data else "This catalog has no stock information.",
        )
        brand = st.text_input("Brand", max_chars=100)
    if min_price > 0:
        filters["min_price"] = min_price
    if use_max_price:
        filters["max_price"] = max_price
    if min_rating > 0:
        filters["min_rating"] = min_rating
    if in_stock and has_stock_data:
        filters["min_stock"] = 1
    if category.strip():
        filters["category"] = category.strip()
    if brand.strip():
        filters["brand"] = brand.strip()

invalid_price_range = use_max_price and min_price > max_price
if invalid_price_range:
    st.warning("Minimum price must not exceed maximum price.")
search_clicked = st.button("Search", type="primary", disabled=invalid_price_range)

# ── Query Execution ───────────────────────────────────────
if search_clicked and query.strip():
    with st.spinner("Searching..."):
        try:
            response = requests.post(
                f"{BACKEND_URL}/api/v1/ask",
                json={"q": query.strip(), "limit": 5, "filters": filters, "catalog": catalog},
                headers=REQUEST_HEADERS,
                timeout=30,
            )
            if response.status_code == 503:
                detail = response.json().get("detail", "Search is temporarily unavailable. Please try again shortly.")
                raise requests.exceptions.HTTPError(detail, response=response)
            response.raise_for_status()
            data = response.json()

            st.session_state.last_answer = data.get("answer", "")
            st.session_state.last_source = data.get("source", "llm")
            st.session_state.last_timing = data.get("timing", {})
            st.session_state.last_products = data.get("retrieved_products", [])
            # Only limits the user did not set by hand need explaining.
            price_set = "min_price" in filters or "max_price" in filters
            st.session_state.last_filters = None if price_set else data.get("applied_filters")

        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to backend. Make sure the FastAPI server is running.")
        except requests.exceptions.Timeout:
            st.error("Request timed out. The LLM may be under load.")
        except requests.exceptions.HTTPError as exc:
            st.error(str(exc))
        except Exception as e:
            st.error(f"Unexpected error: {e}")

elif search_clicked and not query.strip():
    st.warning("Please enter a search query.")

# ── Answer Display ────────────────────────────────────────
if st.session_state.last_answer:
    st.subheader("💬 Answer")

    source_badge = {
        "cache": "⚡ Served from Cache",
        "llm": "🤖 Generated by LLM",
        "llm_error": "⚠️ LLM Generation Failed",
        "no_results": "❌ No Results Found",
    }.get(st.session_state.last_source, "")

    st.caption(source_badge)

    if price_limits := describe_price_limits(st.session_state.last_filters):
        st.info(f"Price limit read from your question: {price_limits}")

    if has_synthetic_prices(st.session_state.last_products):
        st.warning(SYNTHETIC_PRICE_NOTICE)
    elif period := price_period(st.session_state.last_products):
        st.caption(f"Prices were listed on Amazon in {period} and may have changed since.")

    with st.container(border=True):
        st.markdown(answer_markdown(st.session_state.last_answer))

# ── Diagnostics Sidebar ───────────────────────────────────
if st.session_state.last_timing:
    render_diagnostics(
        timing=st.session_state.last_timing,
        retrieved_products=st.session_state.last_products,
    )
