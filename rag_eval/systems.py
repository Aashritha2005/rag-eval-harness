"""Systems under test.

Each system answers a question from the handbook corpus and says whether it
found support for an answer. A system never sees the expected answer: the
runner hands it only the question text.

- ``bm25-extractive``  retrieval + extractive answer + an abstention gate.
  Mirrors the Campus Policy Finder's retrieval-only path (no embedding model),
  so it runs anywhere with zero downloads.
- ``bm25-answer-all``  the same retrieval with the gate removed. Included to
  measure what the gate is worth: more answers, more wrong ones.
- ``policyfinder-http``  calls a running Campus Policy Finder over HTTP, so the
  harness can score the real FastAPI service rather than a copy of it.
- ``ollama``  a local generative model (free, offline) answering from the same
  retrieved context. This is the only system whose answers can be unfaithful,
  which is what the faithfulness metric is for.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from .bm25 import BM25Index
from .corpus import Passage
from .text import tokens

NOT_FOUND = "I couldn't find this in the documents."


@dataclass
class Response:
    answer: str
    abstained: bool
    citations: list[tuple[str, int]] = field(default_factory=list)
    retrieved: list[tuple[str, int]] = field(default_factory=list)
    context: str = ""          # the text the answer was drawn from
    meta: dict = field(default_factory=dict)


class System:
    name = "system"
    description = ""

    def answer(self, question: str) -> Response:  # pragma: no cover - interface
        raise NotImplementedError


def _best_sentences(text: str, query_tokens: list[str], n: int = 2) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text)
    q = set(query_tokens)
    scored = [(len(q & set(tokens(s))), -i, s) for i, s in enumerate(parts) if s.strip()]
    if not scored:
        return text[:400]
    top = sorted(scored, reverse=True)[:n]
    return " ".join(s for _, _, s in sorted(top, key=lambda x: -x[1]))


class BM25Extractive(System):
    """BM25 retrieval, extractive answer, abstention gate.

    The gate is deliberately simple and inspectable: the top passage must clear
    both a minimum BM25 score and a minimum share of the question's idf weight
    (``coverage``). Both thresholds are tuned on the dev split only.
    """

    name = "bm25-extractive"

    def __init__(self, passages: list[Passage], min_score: float = 4.0,
                 min_coverage: float = 0.5, gated: bool = True, k: int = 5):
        self.index = BM25Index(passages)
        self.min_score = min_score
        self.min_coverage = min_coverage
        self.gated = gated
        self.k = k
        self.description = (
            f"BM25 over {len(passages)} passages, extractive answer, "
            + (f"gate: score>={min_score:g} and coverage>={min_coverage:.2f}"
               if gated else "no abstention gate")
        )

    def answer(self, question: str) -> Response:
        q = tokens(question)
        hits = self.index.search(question, k=self.k)
        retrieved = [(p.doc, p.page) for _, p in hits]
        if not hits:
            return Response(NOT_FOUND, True, [], retrieved)
        best_score, best = hits[0]
        coverage = self.index.coverage(q, best)
        supported = best_score >= self.min_score and coverage >= self.min_coverage
        meta = {"top_score": round(best_score, 3), "top_coverage": round(coverage, 3)}
        if self.gated and not supported:
            return Response(NOT_FOUND, True, [], retrieved, context=best.text, meta=meta)
        cites = [(p.doc, p.page) for _, p in hits[:3]]
        return Response(
            answer=_best_sentences(best.text, q),
            abstained=False,
            citations=cites,
            retrieved=retrieved,
            context=" ".join(p.text for _, p in hits[:3]),
            meta=meta,
        )


class BM25AnswerAll(BM25Extractive):
    name = "bm25-answer-all"

    def __init__(self, passages: list[Passage], k: int = 5):
        super().__init__(passages, gated=False, k=k)


class PolicyFinderHTTP(System):
    """Score the real Campus Policy Finder service.

    Start it first:
        cd Enterprise-AI-Knowledge-Assistant/backend && uvicorn app.main:app
    """

    name = "policyfinder-http"

    # The service cites documents by title, the eval set uses short ids.
    DOC_KEYWORDS = {"goenka": "gdgu", "oakton": "oakton", "evansville": "evansville"}

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.description = f"Campus Policy Finder FastAPI service at {self.base_url}"

    @classmethod
    def doc_id(cls, title: str) -> str:
        low = (title or "").lower()
        for key, doc in cls.DOC_KEYWORDS.items():
            if key in low:
                return doc
        return low

    def available(self) -> tuple[bool, str]:
        try:
            urllib.request.urlopen(self.base_url + "/health", timeout=5).read()
            return True, "ok"
        except Exception:
            try:
                urllib.request.urlopen(self.base_url + "/docs", timeout=5).read()
                return True, "ok"
            except Exception as exc:  # noqa: BLE001
                return False, f"{type(exc).__name__}: {exc}"

    def answer(self, question: str) -> Response:
        url = self.base_url + "/ask?q=" + urllib.parse.quote(question)
        with urllib.request.urlopen(url, timeout=self.timeout) as r:
            payload = json.loads(r.read())
        cites = [(self.doc_id(c.get("document", "")), int(c.get("page", 0)))
                 for c in payload.get("citations", [])]
        found = bool(payload.get("found"))
        return Response(
            answer=payload.get("answer", NOT_FOUND),
            abstained=not found,
            citations=cites if found else [],
            retrieved=cites,
            context=" ".join(c.get("snippet", "") for c in payload.get("citations", [])),
            meta={"confidence": payload.get("confidence")},
        )


class OllamaRag(System):
    """Local generative answering over BM25-retrieved context (free, offline).

    Requires Ollama running with a pulled model, e.g. ``ollama pull qwen2.5:7b``.
    """

    name = "ollama"

    PROMPT = (
        "Answer the question using only the passages below. "
        "If the passages do not contain the answer, reply exactly: I couldn't find this in the documents.\n\n"
        "{context}\n\nQuestion: {question}\nAnswer:"
    )

    def __init__(self, passages: list[Passage], model: str = "qwen2.5:7b",
                 base_url: str = "http://127.0.0.1:11434", k: int = 5):
        self.index = BM25Index(passages)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.k = k
        self.description = f"BM25 retrieval + local {model} generation over top-{k} passages"

    def available(self) -> tuple[bool, str]:
        try:
            with urllib.request.urlopen(self.base_url + "/api/tags", timeout=5) as r:
                tags = json.loads(r.read())
            names = [m.get("name", "") for m in tags.get("models", [])]
            if any(n.startswith(self.model.split(":")[0]) for n in names):
                return True, "ok"
            return False, f"model {self.model} not pulled; available: {names}"
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"

    def answer(self, question: str) -> Response:
        hits = self.index.search(question, k=self.k)
        retrieved = [(p.doc, p.page) for _, p in hits]
        context = "\n\n".join(f"[{p.doc} p.{p.page}] {p.text}" for _, p in hits)
        body = json.dumps(
            {"model": self.model, "prompt": self.PROMPT.format(context=context, question=question),
             "stream": False, "options": {"temperature": 0}}
        ).encode()
        req = urllib.request.Request(self.base_url + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            text = json.loads(r.read()).get("response", "").strip()
        abstained = text.strip().rstrip(".").lower().startswith("i couldn't find this")
        return Response(
            answer=text,
            abstained=abstained,
            citations=[] if abstained else [(p.doc, p.page) for _, p in hits[:3]],
            retrieved=retrieved,
            context=context,
        )
