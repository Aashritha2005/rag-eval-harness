"""The evaluation set and its provenance check.

Every answerable item names the handbook, the physical PDF page and a verbatim
quote from that page. ``verify`` re-reads the corpus and fails if a quote is not
on its stated page, so the set cannot drift away from the documents it claims to
be testing. Every unanswerable item names terms that must be absent from the
whole corpus, which is what makes "should refuse" a checkable claim.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .corpus import Page
from .text import normalize

DEFAULT_SET = Path(__file__).resolve().parents[1] / "data" / "evalset" / "evalset.jsonl"


@dataclass
class Item:
    id: str
    split: str
    question: str
    answerable: bool
    doc: str | None = None
    gold_page: int | None = None
    gold_quote: str | None = None
    answer_key: list[str] = field(default_factory=list)
    absent_terms: list[str] = field(default_factory=list)
    note: str = ""


def load_items(path: Path | str = DEFAULT_SET) -> list[Item]:
    items = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            items.append(
                Item(
                    id=r["id"],
                    split=r["split"],
                    question=r["question"],
                    answerable=bool(r["answerable"]),
                    doc=r.get("doc"),
                    gold_page=r.get("gold_page"),
                    gold_quote=r.get("gold_quote"),
                    answer_key=r.get("answer_key", []),
                    absent_terms=r.get("absent_terms", []),
                    note=r.get("note", ""),
                )
            )
    return items


def verify(items: list[Item], pages: list[Page]) -> list[str]:
    """Return a list of problems. An empty list means the set is trustworthy."""
    problems: list[str] = []
    by_ref = {(p.doc, p.page): normalize(p.text) for p in pages}
    corpus_norm = "\n".join(normalize(p.text) for p in pages)

    ids = [i.id for i in items]
    dupes = {x for x in ids if ids.count(x) > 1}
    if dupes:
        problems.append(f"duplicate item ids: {sorted(dupes)}")

    for it in items:
        if it.split not in ("dev", "test"):
            problems.append(f"{it.id}: split must be dev or test, got {it.split!r}")
        if it.answerable:
            if it.doc is None or it.gold_page is None:
                problems.append(f"{it.id}: answerable item needs doc and gold_page")
                continue
            page_text = by_ref.get((it.doc, it.gold_page))
            if page_text is None:
                problems.append(f"{it.id}: no page {it.doc}:p{it.gold_page} in the corpus")
                continue
            if not it.gold_quote:
                problems.append(f"{it.id}: answerable item needs a gold_quote")
            elif normalize(it.gold_quote) not in page_text:
                problems.append(
                    f"{it.id}: gold_quote not found on {it.doc}:p{it.gold_page}"
                )
            if not it.answer_key:
                problems.append(f"{it.id}: answerable item needs at least one answer_key")
            for k in it.answer_key:
                if normalize(k) not in page_text:
                    problems.append(f"{it.id}: answer_key {k!r} is not on the gold page")
        else:
            if it.doc or it.gold_page:
                problems.append(f"{it.id}: unanswerable item must not name a gold page")
            if not it.absent_terms:
                problems.append(f"{it.id}: unanswerable item needs absent_terms")
            for term in it.absent_terms:
                if normalize(term) in corpus_norm:
                    problems.append(f"{it.id}: absent_term {term!r} does appear in the corpus")
    return problems
