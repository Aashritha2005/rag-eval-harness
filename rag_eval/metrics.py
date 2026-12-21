"""Metric definitions. Every metric here is computed from a record, so a metric
can be checked by hand against one line of the report.

Retrieval (answerable questions only)
  page_hit@k   at least one retrieved passage comes from the gold page
  mrr@k        1/rank of the first gold-page passage, 0 if none in top k

Answering
  answered     the system produced an answer instead of abstaining
  strict       answered, cites the gold page, and contains every answer key
  partial      answered and contains every answer key (page ignored)
  faithful     share of the answer's content tokens that appear in the
               retrieved context (1.0 for extractive answers by construction)

Abstention (unanswerable questions)
  correct_refusal   abstained on a question the handbooks do not answer
  false_refusal     abstained on a question they do answer
  false_answer      answered an unanswerable question (a hallucination risk)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .text import content_tokens, normalize


@dataclass
class Record:
    item_id: str
    split: str
    answerable: bool
    question: str
    doc: str | None
    gold_page: int | None
    answer: str
    abstained: bool
    retrieved: list[tuple[str, int]]
    citations: list[tuple[str, int]]
    context: str
    answer_key: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # ---- retrieval ----
    def page_hit_at(self, k: int) -> bool:
        return self.doc is not None and (self.doc, self.gold_page) in self.retrieved[:k]

    def rr_at(self, k: int) -> float:
        for rank, ref in enumerate(self.retrieved[:k], start=1):
            if self.doc is not None and ref == (self.doc, self.gold_page):
                return 1.0 / rank
        return 0.0

    # ---- answering ----
    def has_keys(self) -> bool:
        if not self.answer_key:
            return False
        text = normalize(self.answer)
        return all(normalize(k) in text for k in self.answer_key)

    def cites_gold(self) -> bool:
        return self.doc is not None and any(c == (self.doc, self.gold_page) for c in self.citations)

    def strict(self) -> bool:
        return (not self.abstained) and self.has_keys() and self.cites_gold()

    def partial(self) -> bool:
        return (not self.abstained) and self.has_keys()

    def faithfulness(self) -> float:
        if self.abstained:
            return 1.0
        toks = content_tokens(self.answer)
        if not toks:
            return 1.0
        ctx = set(content_tokens(self.context))
        return sum(1 for t in toks if t in ctx) / len(toks)


def summarise(records: list[Record], ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    ans = [r for r in records if r.answerable]
    unans = [r for r in records if not r.answerable]
    out: dict = {"n_total": len(records), "n_answerable": len(ans), "n_unanswerable": len(unans)}

    for k in ks:
        out[f"page_hit@{k}"] = _rate([r.page_hit_at(k) for r in ans])
        out[f"mrr@{k}"] = (sum(r.rr_at(k) for r in ans) / len(ans)) if ans else 0.0

    out["answered_rate"] = _rate([not r.abstained for r in ans])
    out["strict_accuracy"] = _rate([r.strict() for r in ans])
    answered = [r for r in ans if not r.abstained]
    out["strict_accuracy_when_answered"] = _rate([r.strict() for r in answered])
    out["partial_accuracy"] = _rate([r.partial() for r in ans])
    out["faithfulness"] = (sum(r.faithfulness() for r in answered) / len(answered)) if answered else 0.0
    out["false_refusal_rate"] = _rate([r.abstained for r in ans])

    out["correct_refusal_rate"] = _rate([r.abstained for r in unans])
    out["false_answer_rate"] = _rate([not r.abstained for r in unans])

    # end to end: right answer with the right page, or a correct refusal
    good = [r.strict() for r in ans] + [r.abstained for r in unans]
    out["end_to_end"] = _rate(good)
    return out


def _rate(flags: list[bool]) -> float:
    return (sum(1 for f in flags if f) / len(flags)) if flags else 0.0
