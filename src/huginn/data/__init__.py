"""Training data sources, independent of tokenization and model training."""

from collections.abc import Iterator, Mapping
from typing import Protocol


class TextSource(Protocol):
    """A source of text documents and stable, source-specific provenance.

    Implementations need not inherit from this protocol. They validate external
    records before yielding strings and propagate retrieval errors to the caller.
    """

    def iter_texts(self) -> Iterator[str]:
        """Yield documents lazily, preserving order, newlines, and empty text."""
        ...

    @property
    def provenance(self) -> Mapping[str, str]:
        """Return JSON-safe source fields; keys must not reuse training fields."""
        ...
