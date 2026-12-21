"""The runner wires a system to the eval set and records what happened."""
from rag_eval.corpus import Page, chunk_pages
from rag_eval.evalset import Item
from rag_eval.runner import run
from rag_eval.systems import BM25AnswerAll, BM25Extractive, Response, System

PAGES = [
    Page("a", "Doc A", "http://x/a.pdf", 1, "A late fee of five hundred rupees per day is charged."),
    Page("a", "Doc A", "http://x/a.pdf", 2, "The library keeps a quiet reading room for students."),
]
ITEMS = [
    Item(id="q1", split="dev", question="What is the late fee per day?", answerable=True,
         doc="a", gold_page=1, gold_quote="five hundred rupees per day", answer_key=["five hundred"]),
    Item(id="q2", split="test", question="How much is the parking permit?", answerable=False,
         absent_terms=["parking"]),
]


def test_extractive_system_answers_the_answerable_question():
    passages = chunk_pages(PAGES)
    records = run(BM25Extractive(passages, min_score=0.0, min_coverage=0.4), ITEMS, k=2)
    first = records[0]
    assert first.abstained is False
    assert first.citations[0] == ("a", 1)
    assert first.strict() is True
    assert first.meta["ms"] >= 0


def test_extractive_system_refuses_the_unanswerable_question():
    passages = chunk_pages(PAGES)
    records = run(BM25Extractive(passages, min_score=0.0, min_coverage=0.4), ITEMS, k=2)
    assert records[1].abstained is True


def test_ungated_system_answers_whenever_retrieval_returns_anything():
    """Without the gate the system answers from whatever it retrieved; it still
    refuses when nothing matched at all, because there is no passage to quote."""
    passages = chunk_pages(PAGES)
    records = run(BM25AnswerAll(passages), ITEMS, k=2)
    assert records[0].abstained is False
    assert records[1].abstained is True


def test_runner_does_not_leak_the_answer_into_the_system():
    seen = []

    class Spy(System):
        name = "spy"

        def answer(self, question):
            seen.append(question)
            return Response("", True, [], [])

    run(Spy(), ITEMS, k=2)
    assert seen == [i.question for i in ITEMS]
