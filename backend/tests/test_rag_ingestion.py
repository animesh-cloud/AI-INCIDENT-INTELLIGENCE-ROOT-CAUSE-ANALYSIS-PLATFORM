import pytest

from app.rag.chunking import chunk_pages
from app.rag.extraction import ExtractionError, clean_text, extract_pages
from app.rag.models import Page


def test_clean_text_normalises():
    raw = "connec-\ntion   pool\r\n\r\n\r\n\r\nnext  \n"
    assert clean_text(raw) == "connection pool\n\nnext"


def test_extract_txt(tmp_path):
    f = tmp_path / "guide.txt"
    f.write_text("Pool exhaustion\n\nIncrease max_connections.", encoding="utf-8")
    pages = extract_pages(f)
    assert len(pages) == 1 and pages[0].page_number == 1
    assert "max_connections" in pages[0].text


def test_extract_rejects_unsupported_and_empty(tmp_path):
    bad = tmp_path / "x.exe"
    bad.write_bytes(b"x")
    with pytest.raises(ExtractionError):
        extract_pages(bad)
    empty = tmp_path / "e.txt"
    empty.write_text("   \n ")
    with pytest.raises(ExtractionError):
        extract_pages(empty)


def test_extract_pdf(tmp_path):
    from pypdf import PdfWriter

    # A blank PDF has no text -> clear error rather than silent empty result.
    w = PdfWriter()
    w.add_blank_page(200, 200)
    f = tmp_path / "blank.pdf"
    with f.open("wb") as fh:
        w.write(fh)
    with pytest.raises(ExtractionError, match="No extractable text"):
        extract_pages(f)


def test_chunks_respect_size_and_keep_metadata():
    text = "# Database\n" + " ".join(f"Sentence number {i}." for i in range(200))
    chunks = chunk_pages([Page(3, text)], "db.md", chunk_size=300, overlap=50)
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.page_number == 3 and c.document_name == "db.md" for c in chunks)
    assert all(c.section == "Database" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_overlap_repeats_text_between_chunks():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_pages([Page(1, text)], "a.txt", chunk_size=200, overlap=40)
    assert chunks[1].text.split()[0] in chunks[0].text


def test_section_tracking_across_headings_and_pages():
    pages = [
        Page(1, "# Intro\nHello there.\n\n# Pooling\nPools limit connections."),
        Page(2, "More pooling detail continues here."),
    ]
    chunks = chunk_pages(pages, "d.md")
    assert [(c.page_number, c.section) for c in chunks] == [
        (1, "Intro"),
        (1, "Pooling"),
        (2, "Pooling"),
    ]


def test_invalid_params():
    with pytest.raises(ValueError):
        chunk_pages([Page(1, "x")], "a", chunk_size=100, overlap=100)


def test_log_files_are_read_as_plain_text(tmp_path):
    f = tmp_path / "app.log"
    f.write_text("2026-03-14T14:21:07Z ERROR Connection is not available\n2026-03-14T14:21:08Z INFO retry", encoding="utf-8")
    (page,) = extract_pages(f)
    assert "Connection is not available" in page.text and page.page_number == 1
