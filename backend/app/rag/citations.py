"""Citation building and verification.

`build_citations` turns retrieved chunks into numbered, traceable sources.
`format_context` renders them as the numbered context block an LLM answers from.
`check_citations` verifies an answer only cites sources that were actually
retrieved, so a fabricated "[7]" is detected rather than trusted.
"""

import re
from dataclasses import dataclass

from app.vectorstore.knowledge_store import SearchHit

SNIPPET_CHARS = 300
_MARKER = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Citation:
    number: int  # the [n] marker used in answers
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    section: str | None
    snippet: str
    score: float

    @property
    def label(self) -> str:
        where = f"p.{self.page_number}" + (f", {self.section}" if self.section else "")
        return f"[{self.number}] {self.document_name} ({where})"


def build_citations(hits: list[SearchHit]) -> list[Citation]:
    """Number hits 1..n in rank order."""
    out = []
    for n, h in enumerate(hits, start=1):
        snippet = " ".join(h.text.split())
        if len(snippet) > SNIPPET_CHARS:
            snippet = snippet[: SNIPPET_CHARS - 1].rstrip() + "…"
        out.append(
            Citation(n, h.id, h.document_id, h.document_name, h.page_number, h.section, snippet, h.score)
        )
    return out


def format_context(hits: list[SearchHit]) -> str:
    """Numbered context block: each chunk prefixed with its [n] marker and location."""
    blocks = []
    for c, h in zip(build_citations(hits), hits):
        blocks.append(f"{c.label}\n{h.text}")
    return "\n\n".join(blocks)


@dataclass(frozen=True)
class CitationCheck:
    cited: list[int]  # valid markers used in the answer
    invalid: list[int]  # markers that don't match any retrieved source
    uncited_sources: list[int]  # retrieved sources the answer never used

    @property
    def ok(self) -> bool:
        return not self.invalid


def check_citations(answer: str, citations: list[Citation]) -> CitationCheck:
    valid = {c.number for c in citations}
    used = sorted({int(m) for m in _MARKER.findall(answer)})
    return CitationCheck(
        cited=[n for n in used if n in valid],
        invalid=[n for n in used if n not in valid],
        uncited_sources=sorted(valid - set(used)),
    )
