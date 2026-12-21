"""Retrieval and chunking behave as documented."""
from rag_eval.bm25 import BM25Index
from rag_eval.corpus import Page, chunk_pages
from rag_eval.text import tokens


def pages():
    return [
        Page("a", "Doc A", "http://x/a.pdf", 1,
             "The library issues books to students who show their identity card. "
             "Books may be kept for fourteen days."),
        Page("a", "Doc A", "http://x/a.pdf", 2,
             "The attendance requirement is a minimum of seventy five percent of classes. "
             "Students below the minimum are detained from examinations."),
        Page("b", "Doc B", "http://x/b.pdf", 1,
             "A late fee of five hundred rupees per day is charged after the deadline. "
             "Unpaid fees lead to the name being struck off the rolls."),
    ]


def test_bm25_ranks_the_matching_page_first():
    passages = chunk_pages(pages(), target_words=40)
    idx = BM25Index(passages)
    hits = idx.search("how many days can I keep library books", k=3)
    assert hits and hits[0][1].page == 1 and hits[0][1].doc == "a"


def test_search_returns_nothing_for_an_unknown_question():
    idx = BM25Index(chunk_pages(pages(), target_words=40))
    assert idx.search("what is the price of a vegetarian thali", k=3) == []


def test_coverage_penalises_words_the_corpus_never_uses():
    idx = BM25Index(chunk_pages(pages(), target_words=40))
    passages = chunk_pages(pages(), target_words=40)
    on_topic = idx.coverage(tokens("attendance requirement minimum"), passages[1])
    off_topic = idx.coverage(tokens("cryptocurrency tuition payment"), passages[1])
    assert on_topic > off_topic


def test_chunks_never_cross_a_page_boundary():
    passages = chunk_pages(pages(), target_words=20)
    for p in passages:
        page = next(x for x in pages() if x.doc == p.doc and x.page == p.page)
        assert all(s in page.text for s in [p.text.split(".")[0]])


def test_chunking_is_deterministic():
    a = chunk_pages(pages(), target_words=25)
    b = chunk_pages(pages(), target_words=25)
    assert [(p.ref, p.text) for p in a] == [(p.ref, p.text) for p in b]
