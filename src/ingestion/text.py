"""Text helpers shared by the catalog mappers."""

import re


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def truncate(text: str, limit: int) -> str:
    """At most `limit` characters, cut at a word boundary where possible."""
    if len(text) <= limit:
        return text
    head, _, partial = text[:limit + 1].rpartition(" ")
    return head if head else partial[:limit]


def brand_key(brand: str) -> str:
    """Form used to store and filter brands: sources mix "Samsung" and "SAMSUNG"."""
    return normalize(brand).casefold()
