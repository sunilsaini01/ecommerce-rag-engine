import json

from src.backend.models.api_schemas import ProductAttributes
from src.backend.observability.tracing import traceable

# Bump when the context layout below changes: it is part of the answer-cache
# identity (see cache.py).
CONTEXT_FORMAT_VERSION = "v3"

SYNTHETIC_PRICE_NOTE = "simulated demo price, not a real price"
SYNTHETIC_PRICE_ANSWER_NOTE = (
    "Note: prices in this catalog are simulated for demonstration and are not real retail prices."
)


def disclose_synthetic_prices(answer: str, products: list[dict]) -> str:
    """Append the note when an answer quotes a generated price. Done in code
    because the LLM was observed to drop the label it sees in the context.
    Answers without a price, such as refusals, stay exactly as generated."""
    prices = [p["price"] for p in products if p.get("price_is_synthetic")]
    if not prices or not ("$" in answer or any(f"{price:.2f}" in answer for price in prices)):
        return answer
    return f"{answer.rstrip()}\n\n{SYNTHETIC_PRICE_ANSWER_NOTE}"


@traceable(name="context_builder", run_type="tool")
def build_context(products: list[dict]) -> dict:
    """Assembles the verified-context blob handed to the LLM. Traced on its
    own so a LangSmith trace can answer 'what context was sent to the LLM'
    without having to cross-reference the retrieval span."""
    lines = []
    for product in products:
        fields = {key: product[key] for key in (
            "id", "title", "category", "price", "description", *ProductAttributes.model_fields,
        ) if key in product and product[key] is not None and product[key] != [] and product[key] != {}}
        # The flag becomes part of the price itself, so the LLM can't quote a
        # generated price without seeing that it is one. Products with real
        # prices get exactly the same context as before.
        if fields.pop("price_is_synthetic", False):
            fields["price"] = f"{fields['price']} ({SYNTHETIC_PRICE_NOTE})"
        lines.append(json.dumps(fields, ensure_ascii=False))
    context = "\n".join(lines)
    return {"context": context, "product_count": len(products)}
