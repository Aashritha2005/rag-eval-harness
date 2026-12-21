"""Turn records into a report a person can read without reading code."""
from __future__ import annotations

from .metrics import Record, summarise

METRIC_LABELS = [
    ("page_hit@1", "retrieval: gold page in top 1"),
    ("page_hit@3", "retrieval: gold page in top 3"),
    ("page_hit@5", "retrieval: gold page in top 5"),
    ("mrr@5", "retrieval: MRR@5"),
    ("answered_rate", "answered (answerable questions)"),
    ("strict_accuracy", "answer + page correct, all answerable"),
    ("strict_accuracy_when_answered", "answer + page correct, of those answered"),
    ("partial_accuracy", "answer correct, page ignored"),
    ("faithfulness", "faithfulness to retrieved context"),
    ("false_refusal_rate", "wrongly refused an answerable question"),
    ("correct_refusal_rate", "correctly refused an unanswerable question"),
    ("false_answer_rate", "answered an unanswerable question"),
    ("end_to_end", "end to end (right answer+page, or correct refusal)"),
]


def summary_lines(summary: dict, title: str) -> list[str]:
    out = [f"{title}", "-" * len(title)]
    out.append(f"  questions: {summary['n_total']} "
               f"({summary['n_answerable']} answerable, {summary['n_unanswerable']} unanswerable)")
    for key, label in METRIC_LABELS:
        if key in summary:
            out.append(f"  {label:48s} {summary[key] * 100:5.1f}%")
    return out


def item_table(records: list[Record], split: str) -> list[str]:
    rows = []
    for r in records:
        if r.split != split:
            continue
        if r.abstained:
            verdict = "refused"
        elif r.answerable:
            verdict = "PASS" if r.strict() else ("partial" if r.partial() else "WRONG")
        else:
            verdict = "HALLUC"
        gold = f"{r.doc}:p{r.gold_page}" if r.doc else "-"
        cited = f"{r.citations[0][0]}:p{r.citations[0][1]}" if r.citations else "-"
        rows.append(
            f"  {r.item_id:9s} {verdict:8s} gold={gold:14s} cited={cited:14s} {r.question[:64]}"
        )
    return rows


def failures(records: list[Record], split: str) -> list[str]:
    out = []
    for r in records:
        if r.split != split:
            continue
        bad = (r.answerable and not r.strict()) or (not r.answerable and not r.abstained)
        if not bad:
            continue
        out.append(f"  [{r.item_id}] {r.question}")
        out.append(f"      answer: {r.answer[:180]}")
        if r.meta:
            out.append(f"      meta: {r.meta}")
    return out


def report(records: list[Record], ks=(1, 3, 5)) -> str:
    lines: list[str] = []
    for split in ("dev", "test"):
        part = [r for r in records if r.split == split]
        if not part:
            continue
        lines.extend(summary_lines(summarise(part, ks), f"{split} split"))
        lines.append("")
        lines.extend(item_table(records, split))
        lines.append("")
        fails = failures(records, split)
        if fails:
            lines.append(f"  misses in {split}:")
            lines.extend(fails)
            lines.append("")
    lines.extend(summary_lines(summarise(records, ks), "all questions"))
    return "\n".join(lines)
