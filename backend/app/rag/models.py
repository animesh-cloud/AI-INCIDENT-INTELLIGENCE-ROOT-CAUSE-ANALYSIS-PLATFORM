"""Plain data models shared by the RAG pipeline stages."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Page:
    """Text of one page (PDF) or the whole file (TXT/MD, page_number=1)."""

    page_number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A retrievable piece of a document, with the metadata needed for citations."""

    text: str
    document_name: str
    page_number: int
    chunk_index: int
    section: str | None = None
    metadata: dict = field(default_factory=dict)
