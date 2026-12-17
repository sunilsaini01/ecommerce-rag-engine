import requests
import streamlit as st

LABELS = {"electronics": "Electronics", "furniture": "Furniture & home", "sample": "Sample products"}


@st.cache_data(ttl=60, show_spinner=False)
def _request_catalogs(backend_url: str, headers: dict) -> list[dict]:
    response = requests.get(f"{backend_url}/api/v1/catalogs", headers=headers, timeout=5)
    response.raise_for_status()
    return response.json()["catalogs"]


def fetch_catalogs(backend_url: str, headers: dict) -> list[dict]:
    """Loaded catalogs; empty when the backend can't say, so that the page
    still works with its default catalog. Failures are not cached."""
    try:
        return _request_catalogs(backend_url, headers)
    except (requests.exceptions.RequestException, ValueError, KeyError):
        return []


def select_catalog(catalogs: list[dict]) -> str | None:
    """The chosen catalog, or None to use the backend's default."""
    names = [catalog["name"] for catalog in catalogs]
    default = next((catalog["name"] for catalog in catalogs if catalog["is_default"]), None)
    if default is None or len(names) < 2:
        return default
    return st.radio(
        "Catalog", names, index=names.index(default), format_func=lambda name: LABELS.get(name, name), horizontal=True,
    )


def describe_price_limits(filters: dict | None) -> str | None:
    low, high = ((filters or {}).get(name) for name in ("min_price", "max_price"))
    if low is not None and high is not None:
        text = f"${low:,.2f} to ${high:,.2f}"
    elif high is not None:
        text = f"up to ${high:,.2f}"
    elif low is not None:
        text = f"from ${low:,.2f}"
    else:
        return None
    return text.replace("$", "\\$")  # a plain "$" pair would start a formula
