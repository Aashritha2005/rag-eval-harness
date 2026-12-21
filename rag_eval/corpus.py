"""Load the committed page corpus and split it into retrieval passages.

A page row is what a reader sees in a PDF viewer: physical page number, the
handbook it came from and the public URL it was downloaded from. Passages keep
that provenance so every retrieved answer can be traced back to a page.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .text import sentences

DEFAULT_PAGES = Path(__file__).resolve().parents[1] / "data" / "corpus" / "pages.jsonl"


@dataclass(frozen=True)
class Page:
    doc: str
    doc_title: str
    source_url: str
    page: int
    text: str


@dataclass(frozen=True)
class Passage:
    doc: str
    doc_title: str
    page: int
    index: int
    text: str

    @property
    def ref(self) -> str:
        return f"{self.doc}:p{self.page}#{self.index}"


def load_pages(path: Path | str = DEFAULT_PAGES) -> list[Page]:
    pages = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            pages.append(
                Page(
                    doc=r["doc"],
                    doc_title=r["doc_title"],
                    source_url=r["source_url"],
                    page=int(r["page"]),
                    text=r["text"],
                )
            )
    return pages


def chunk_pages(pages: list[Page], target_words: int = 110) -> list[Passage]:
    """Pack whole sentences into passages of roughly `target_words`, never
    crossing a page boundary (a passage must have exactly one page number)."""
    out: list[Passage] = []
    for p in pages:
        sents = sentences(p.text) or ([p.text] if p.text.strip() else [])
        buf: list[str] = []
        words = 0
        idx = 0
        for s in sents:
            n = len(s.split())
            if buf and words + n > target_words:
                out.append(Passage(p.doc, p.doc_title, p.page, idx, " ".join(buf)))
                idx += 1
                buf, words = [], 0
            buf.append(s)
            words += n
            if words >= target_words * 2:  # a runaway sentence list, flush
                out.append(Passage(p.doc, p.doc_title, p.page, idx, " ".join(buf)))
                idx += 1
                buf, words = [], 0
        if buf:
            out.append(Passage(p.doc, p.doc_title, p.page, idx, " ".join(buf)))
    return out
