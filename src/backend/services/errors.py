class DependencyUnavailable(Exception):
    """Public-safe dependency error; underlying connection details stay private."""

    def __init__(self, service: str):
        self.service = service
        super().__init__(f"{service} is temporarily unavailable. Please try again shortly.")


class CatalogNotLoaded(DependencyUnavailable):
    """The collection behind the requested catalog does not exist."""

    def __init__(self) -> None:
        super().__init__("Product search service")
        self.args = ("This catalog has not been loaded yet. Run its ingestion command first (see README).",)
