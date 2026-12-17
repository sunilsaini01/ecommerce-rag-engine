"""Reads price limits out of a question: "wireless charger under $25".

Only amounts with a currency ("$25", "25 dollars") count, because "under 5 lbs"
and "over 10 hours" are not prices.
"""

import re

from src.backend.models.api_schemas import ProductFilters
from src.backend.services.catalogs import PRICE_AWARE_COLLECTIONS

_NUMBER = r"(\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
_CURRENCY = r"\s*(?:dollars?|usd|bucks)"
# Two groups: "$25" or "25 dollars". The lookahead keeps "$2" out of "$2k".
_AMOUNT = rf"(?:\$\s*{_NUMBER}(?![\d,.]*[\w])|{_NUMBER}{_CURRENCY}\b)"
_STRICT_MAX = rf"\b(?:under|below|less than|cheaper than)\s+{_AMOUNT}"
_MAX = rf"\b(?:up to|at most|no more than|not more than|max(?:imum)?(?: of)?|within)\s+{_AMOUNT}"
_STRICT_MIN = rf"\b(?:over|above|(?<!no )(?<!not )more than)\s+{_AMOUNT}"
_MIN = rf"\b(?:at least|no less than|not less than|min(?:imum)?(?: of)?)\s+{_AMOUNT}"
_BETWEEN = rf"\b(?:between|from)\s+\$?\s*{_NUMBER}{_CURRENCY}?\s*(?:and|to|-)\s*{_AMOUNT}"
_CENT = 0.01


def _find(pattern: str, query: str) -> list[float] | None:
    match = re.search(pattern, query, re.IGNORECASE)
    return [float(group.replace(",", "")) for group in match.groups() if group] if match else None


def price_limits(query: str) -> tuple[float | None, float | None]:
    """(minimum, maximum), both inclusive; None where the query sets no limit."""
    if between := _find(_BETWEEN, query):
        low, high = between
        return (low, high) if low <= high else (None, None)
    low = high = None
    if found := _find(_MAX, query):
        high = found[0]
    elif found := _find(_STRICT_MAX, query):
        high = round(max(found[0] - _CENT, 0), 2)
    if found := _find(_MIN, query):
        low = found[0]
    elif found := _find(_STRICT_MIN, query):
        low = round(found[0] + _CENT, 2)
    return (None, None) if low is not None and high is not None and low > high else (low, high)


def add_price_limits(query: str, filters: ProductFilters | None, collection: str) -> ProductFilters | None:
    """`filters` plus the limits in the query. Limits the caller set win."""
    if collection not in PRICE_AWARE_COLLECTIONS:
        return filters
    if filters and (filters.min_price is not None or filters.max_price is not None):
        return filters
    low, high = price_limits(query)
    if low is None and high is None:
        return filters
    return (filters or ProductFilters()).model_copy(update={"min_price": low, "max_price": high})
