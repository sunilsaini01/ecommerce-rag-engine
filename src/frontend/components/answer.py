import re


def answer_markdown(answer: str) -> str:
    """The LLM answers in Markdown, often with a table. Streamlit would render
    the text between two dollar signs as a formula, so they are escaped. Line
    break tags, the only HTML the LLM tends to use, become separators; any
    other HTML is shown as text because unsafe HTML stays disabled."""
    answer = re.sub(r"\s*<br\s*/?>\s*", " ", answer, flags=re.IGNORECASE)
    return re.sub(r"(?<!\\)\$", r"\\$", answer)
