"""Unit tests for the RAG v2 features (fast: no model loading)."""
from finintel.rag.documents import Chunk, Document
from finintel.rag.index import Hit
from finintel.rag.pipeline import claim_supported, verify_citations
from finintel.rag.query import detect_ambiguity, is_comparison, rewrite


def test_ambiguity_rules():
    assert detect_ambiguity(rewrite("What is the outlook for the airline?"))["candidates"] == ["DAL", "UAL", "AAL"]
    assert detect_ambiguity(rewrite("What is its current recommendation?")) is not None
    # named issuer, comparative sector question, or procedural question -> no clarification
    assert detect_ambiguity(rewrite("What is the outlook for Delta Air Lines?")) is None
    assert detect_ambiguity(rewrite("Which airline is our preferred credit?")) is None
    assert detect_ambiguity(rewrite("What is the cure period for an active limit breach?")) is None


def test_comparison_detection():
    assert is_comparison(rewrite("Compare the fiscal 2025 cash of Ford and Boeing."))
    assert not is_comparison(rewrite("What was Ford's fiscal 2025 cash?"))


def _hit(text: str) -> Hit:
    d = Document("d", "T", "f", "x", "2026-01-01")
    return Hit(Chunk("c", d, "p.1", "T | p.1\n" + text), 1.0)


def test_claim_supported_requires_exact_numbers():
    p = "Long-term debt: FY2024 $13.55bn; FY2025 $11.94bn."
    assert claim_supported("Long-term debt FY2025 $11.94bn", p)
    assert not claim_supported("Long-term debt FY2025 $14.94bn", p)


def test_verify_citations_drops_uncited_and_unsupported():
    hits = [_hit("Cash was $4.31bn at fiscal 2025 year-end.")]
    text = "Cash was $4.31bn at fiscal 2025 year-end [1]. Cash was $9.99bn at year-end [1]. The outlook is great."
    kept, used, stats = verify_citations(text, hits)
    assert "$4.31bn" in kept and "$9.99bn" not in kept and "outlook" not in kept
    assert stats == {"sentences": 3, "uncited": 1, "unsupported": 1, "verified": 1} and used == [1]


def test_span_relevance_is_chunking_invariant():
    from finintel.genai_eval.benchmark import span_relevant
    d = Document("deepdive-x", "T", "f", "x", "2026-01-01")
    e = {"doc_id": "deepdive-x", "version": None, "span": "Cash: FY2024 $3.07bn; FY2025 $4.31bn."}
    assert span_relevant(Chunk("a", d, "p.2", "T | p.2\nRevenue: FY2025 $63.36bn. Cash: FY2024 $3.07bn; FY2025 $4.31bn."), e)
    assert not span_relevant(Chunk("b", d, "p.2", "T | p.2\nRevenue: FY2025 $63.36bn."), e)
