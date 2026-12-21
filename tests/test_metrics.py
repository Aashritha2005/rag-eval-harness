"""Metric arithmetic checked against hand-computed values.

These are the tests that matter most: if a metric is wrong, every number in the
README is wrong, and nobody would notice from reading the report.
"""
from rag_eval.metrics import Record, summarise


def rec(**kw):
    base = dict(
        item_id="x", split="dev", answerable=True, question="q", doc="doc", gold_page=3,
        answer="", abstained=False, retrieved=[], citations=[], context="", answer_key=[],
    )
    base.update(kw)
    return Record(**base)


def test_page_hit_and_mrr_use_the_gold_page():
    r = rec(retrieved=[("doc", 1), ("doc", 3), ("doc", 3)])
    assert r.page_hit_at(1) is False
    assert r.page_hit_at(3) is True
    assert r.rr_at(3) == 0.5          # first gold page is at rank 2
    assert r.rr_at(1) == 0.0


def test_mrr_is_zero_when_gold_page_is_missing():
    assert rec(retrieved=[("other", 9)]).rr_at(5) == 0.0


def test_answer_keys_must_all_appear_and_match_across_punctuation():
    r = rec(answer="The minimum is 75% of the classes.", answer_key=["75"])
    assert r.has_keys() is True
    r2 = rec(answer="You need 75 per cent.", answer_key=["75%"])
    assert r2.has_keys() is True      # "%" and spacing are normalised away
    r3 = rec(answer="You need 65 per cent.", answer_key=["75"])
    assert r3.has_keys() is False


def test_strict_requires_answer_page_and_keys():
    good = rec(answer="2.0", answer_key=["2.0"], citations=[("doc", 3)])
    assert good.strict() is True
    wrong_page = rec(answer="2.0", answer_key=["2.0"], citations=[("doc", 4)])
    assert wrong_page.strict() is False
    refused = rec(abstained=True, answer="couldn't find", answer_key=["2.0"])
    assert refused.strict() is False


def test_faithfulness_counts_answer_words_missing_from_context():
    assert rec(answer="fees are waived", context="fees are waived").faithfulness() == 1.0
    r2 = rec(answer="fees are waived and refunded", context="fees are waived")
    assert 0.0 < r2.faithfulness() < 1.0
    assert rec(answer="fees are waived entirely", context="fees are waived").faithfulness() < 1.0
    assert rec(abstained=True).faithfulness() == 1.0


def test_summary_rates():
    records = [
        rec(item_id="a", answer="75", answer_key=["75"], citations=[("doc", 3)],
            retrieved=[("doc", 3)]),
        rec(item_id="b", abstained=True, answer="nope", answer_key=["75"],
            retrieved=[("doc", 1)]),
        rec(item_id="c", answerable=False, doc=None, gold_page=None, abstained=True,
            answer="nope"),
        rec(item_id="d", answerable=False, doc=None, gold_page=None, abstained=False,
            answer="a made up price"),
    ]
    s = summarise(records, ks=(1,))
    assert s["n_answerable"] == 2 and s["n_unanswerable"] == 2
    assert s["page_hit@1"] == 0.5
    assert s["answered_rate"] == 0.5
    assert s["strict_accuracy"] == 0.5
    assert s["correct_refusal_rate"] == 0.5
    assert s["false_answer_rate"] == 0.5
    assert s["end_to_end"] == 0.5      # 1 strict answer + 1 correct refusal, of 4


def test_summary_on_empty_input_does_not_divide_by_zero():
    s = summarise([], ks=(1, 3, 5))
    assert s["page_hit@1"] == 0.0
    assert s["end_to_end"] == 0.0
