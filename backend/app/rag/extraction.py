"""Text extraction from uploaded documents (PDF, TXT, Markdown)."""

import logging
import re
from pathlib import Path

from pypdf import PdfReader

from app.rag.models import Page

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".log"}  # .log is read as plain text (structured log parsing is Phase 3)
# Explicit so the stored MIME type does not depend on the OS's mimetypes database
# (e.g. Windows has no mapping for .log).
MIME_TYPES = {".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown", ".log": "text/plain"}


class ExtractionError(Exception):
    """The file could not be read or contains no extractable text."""


def clean_text(text: str) -> str:
    """Normalise extracted text without destroying structure.

    Strips NULs, unifies line endings, removes trailing spaces, collapses runs
    of blank lines, and re-joins words hyphenated across line breaks.
    """
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "connec-\ntion" -> "connection"
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(path: Path) -> list[Page]:
    """Return cleaned, non-empty pages for a supported file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    if not path.is_file():
        raise ExtractionError(f"File not found: {path}")

    if suffix == ".pdf":
        pages = _extract_pdf(path)
    else:
        raw = path.read_bytes().decode("utf-8", errors="replace")
        pages = [Page(page_number=1, text=clean_text(raw))]

    pages = [p for p in pages if p.text]
    if not pages:
        raise ExtractionError(
            f"No extractable text in {path.name} (scanned PDFs need OCR, which is not supported)."
        )
    logger.info("Extracted %d page(s) from %s", len(pages), path.name)
    return pages


def _extract_pdf(path: Path) -> list[Page]:
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ExtractionError(f"{path.name} is encrypted.")
        return [
            Page(page_number=i, text=clean_text(page.extract_text() or ""))
            for i, page in enumerate(reader.pages, start=1)
        ]
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"Could not read PDF {path.name}: {exc}") from exc
