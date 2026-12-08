from app.rag.citations import build_citations, check_citations, format_context
from app.vectorstore.knowledge_store import SearchHit


def hit(i, text="Pool exhausted.", page=3, section="Pooling"):
    return SearchHit(f"c{i}", 0.5, text, "doc1", "db.md", page, i, section, {})


def test_numbered_in_rank_order_with_metadata():
    cites = build_citations([hit(0), hit(1, page=9, section=None)])
    assert [c.number for c in cites] == [1, 2]
    assert cites[0].label == "[1] db.md (p.3, Pooling)"
    assert cites[1].label == "[2] db.md (p.9)"
    assert cites[0].chunk_id == "c0" and cites[0].document_id == "doc1"


def test_snippet_truncated():
    c = build_citations([hit(0, text="word " * 200)])[0]
    assert len(c.snippet) <= 300 and c.snippet.endswith("…")


def test_context_block_has_markers_and_text():
    ctx = format_context([hit(0, "AAA"), hit(1, "BBB")])
    assert ctx.startswith("[1] db.md") and "AAA" in ctx and "[2] db.md" in ctx and "BBB" in ctx


def test_check_detects_fabricated_and_unused_sources():
    cites = build_citations([hit(0), hit(1), hit(2)])
    chk = check_citations("Pool exhausted [1]. Also see [7] and [1].", cites)
    assert chk.cited == [1] and chk.invalid == [7] and chk.uncited_sources == [2, 3]
    assert not chk.ok


def test_check_clean_answer():
    chk = check_citations("Cause is X [1][2].", build_citations([hit(0), hit(1)]))
    assert chk.ok and chk.cited == [1, 2]
