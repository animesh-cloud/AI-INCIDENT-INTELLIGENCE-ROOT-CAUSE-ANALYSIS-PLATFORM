"""Split extracted pages into overlapping, citation-ready chunks.

Chunks never cross page boundaries, so every chunk has an exact page number.
Within a page the text is split recursively on paragraph, line, sentence and
word boundaries, and the current section heading (Markdown '#' or numbered /
ALL-CAPS headings) is carried along as metadata.
"""

import re

from app.rag.models import Chunk, Page

DEFAULT_CHUNK_SIZE = 800  # characters
DEFAULT_OVERLAP = 120

_SEPARATORS = ["\n\n", "\n", ". ", " "]
_HEADING = re.compile(
    r"^(?:#{1,6}\s+(?P<md>.+)"
    r"|(?P<num>\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80})"
    r"|(?P<caps>[A-Z][A-Z0-9 /&\-]{3,80}))$"
)


def _heading_of(line: str) -> str | None:
    m = _HEADING.match(line.strip())
    if not m:
        return None
    return (m.group("md") or m.group("num") or m.group("caps")).strip()


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    """Recursively split text into pieces no longer than `size`."""
    if len(text) <= size:
        return [text]
    if not seps:  # no separator left: hard split
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    pieces: list[str] = []
    current = ""
    for i, part in enumerate(parts):
        part = part + (sep if i < len(parts) - 1 else "")
        if len(part) > size:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(_split(part, size, rest))
        elif len(current) + len(part) <= size:
            current += part
        else:
            pieces.append(current)
            current = part
    if current:
        pieces.append(current)
    return pieces


def _with_overlap(pieces: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(pieces) < 2:
        return pieces
    out = [pieces[0]]
    for prev, cur in zip(pieces, pieces[1:]):
        tail = prev[-overlap:]
        # start the overlap at a word boundary so we don't begin mid-word
        space = tail.find(" ")
        tail = tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail
        out.append(tail + cur)
    return out


def chunk_pages(
    pages: list[Page],
    document_name: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    extra_metadata: dict | None = None,
) -> list[Chunk]:
    """Turn pages into chunks with document / page / section metadata."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Need chunk_size > 0 and 0 <= overlap < chunk_size")

    chunks: list[Chunk] = []
    section: str | None = None
    for page in pages:
        # Split by section so each chunk keeps the heading it sits under.
        blocks: list[tuple[str | None, str]] = []
        buf: list[str] = []
        block_section = section
        for line in page.text.split("\n"):
            heading = _heading_of(line)
            if heading and buf and "".join(buf).strip():
                blocks.append((block_section, "\n".join(buf)))
                buf = []
            if heading:
                section = block_section = heading
            buf.append(line)
        if "".join(buf).strip():
            blocks.append((block_section, "\n".join(buf)))

        for block_section, block_text in blocks:
            pieces = _split(block_text.strip(), chunk_size - overlap, _SEPARATORS)
            for piece in _with_overlap([p.strip() for p in pieces if p.strip()], overlap):
                chunks.append(
                    Chunk(
                        text=piece,
                        document_name=document_name,
                        page_number=page.page_number,
                        chunk_index=len(chunks),
                        section=block_section,
                        metadata=dict(extra_metadata or {}),
                    )
                )
    return chunks
