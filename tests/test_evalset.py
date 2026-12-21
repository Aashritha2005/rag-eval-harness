"""The provenance check must actually fail when the set is wrong."""
from rag_eval.corpus import Page
from rag_eval.evalset import Item, verify


def corpus():
    return [
        Page("a", "Doc A", "http://x/a.pdf", 1, "Books may be kept for fourteen days."),
        Page("a", "Doc A", "http://x/a.pdf", 2, "A late fee of five hundred rupees per day applies."),
    ]


def good_item():
    return Item(id="a-1", split="dev", question="How long may books be kept?", answerable=True,
                doc="a", gold_page=1, gold_quote="kept for fourteen days", answer_key=["fourteen"])


def test_a_correct_item_has_no_problems():
    assert verify([good_item()], corpus()) == []


def test_a_quote_moved_to_the_wrong_page_is_caught():
    bad = good_item()
    bad.gold_page = 2
    problems = verify([bad], corpus())
    assert any("gold_quote not found" in p for p in problems)


def test_an_answer_key_that_is_not_on_the_page_is_caught():
    bad = good_item()
    bad.answer_key = ["twenty"]
    assert any("answer_key" in p for p in verify([bad], corpus()))


def test_an_absent_term_that_is_actually_present_is_caught():
    bad = Item(id="a-2", split="test", question="What is the late fee?", answerable=False,
               absent_terms=["late fee"])
    problems = verify([bad], corpus())
    assert any("does appear in the corpus" in p for p in problems)


def test_unanswerable_item_must_not_name_a_gold_page():
    bad = Item(id="a-3", split="test", question="What is the parking fee?", answerable=False,
               doc="a", gold_page=2, absent_terms=["parking"])
    assert any("must not name a gold page" in p for p in verify([bad], corpus()))


def test_duplicate_ids_are_caught():
    assert any("duplicate" in p for p in verify([good_item(), good_item()], corpus()))


def test_split_must_be_dev_or_test():
    bad = good_item()
    bad.split = "train"
    assert any("split must be" in p for p in verify([bad], corpus()))
