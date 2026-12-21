"""BM25 ranking, written out so the harness has no retrieval dependency."""
from __future__ import annotations

import math
from collections import Counter

from .corpus import Passage
from .text import tokens


class BM25Index:
    def __init__(self, passages: list[Passage], k1: float = 1.4, b: float = 0.75):
        self.passages = passages
        self.k1, self.b = k1, b
        self.term_freqs = [Counter(tokens(p.text)) for p in passages]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for tf in self.term_freqs:
            df.update(tf.keys())
        n = len(passages)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        # Weight given to a question word the corpus has never seen: the highest
        # possible idf. It can never be covered, so a question about something
        # outside the corpus scores low on coverage instead of being excused.
        self.idf_unseen = math.log(1 + (n + 0.5) / 0.5)

    def score(self, query_tokens: list[str], i: int) -> float:
        tf, dl = self.term_freqs[i], self.lengths[i]
        s = 0.0
        for t in set(query_tokens):
            f = tf.get(t, 0)
            if f:
                s += self.idf[t] * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / max(self.avg_len, 1e-9))
                )
        return s

    def scores(self, query_tokens: list[str]) -> list[float]:
        return [self.score(query_tokens, i) for i in range(len(self.passages))]

    def search(self, query: str, k: int = 5) -> list[tuple[float, Passage]]:
        q = tokens(query)
        if not q:
            return []
        scored = [(self.score(q, i), i) for i in range(len(self.passages))]
        scored.sort(key=lambda x: (-x[0], self.passages[x[1]].ref))
        return [(s, self.passages[i]) for s, i in scored[:k] if s > 0]

    def coverage(self, query_tokens: list[str], passage: Passage) -> float:
        """Share of the question's idf weight that the passage contains."""
        have = set(tokens(passage.text))
        uniq = set(query_tokens)
        total = sum(self.idf.get(t, self.idf_unseen) for t in uniq) or 1.0
        got = sum(self.idf.get(t, self.idf_unseen) for t in uniq if t in have)
        return got / total
