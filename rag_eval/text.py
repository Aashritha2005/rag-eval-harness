"""Text handling shared by retrieval, answering and scoring.

Everything here is deterministic and dependency-free so a run can be
reproduced exactly on any machine.
"""
from __future__ import annotations

import re

STOP = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being do does did
can could should would may might must will shall i me my we our you your it its this that these those there their
what which who whom whose when where why how about into than then so such not no any all some each per also have
has had get got tell please give list explain describe many much long often""".split()
)

_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_KEEP = set("abcdefghijklmnopqrstuvwxyz0123456789., ")


def normalize(text: str) -> str:
    """Lowercase and strip everything but letters, digits, '.' and ',' - used for
    quote and answer-key matching so curly quotes, dashes, percent signs and line
    breaks in the source PDF cannot cause a false mismatch."""
    out = []
    for ch in text.lower():
        out.append(ch if ch in _KEEP else " ")
    return re.sub(r"\s+", " ", "".join(out)).strip()


def stem(word: str) -> str:
    for suf in ("ations", "ation", "ingly", "ings", "ing", "edly", "ied", "ies", "ed", "es", "s", "ly"):
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)] + ("y" if suf in ("ied", "ies") else "")
    return word


def tokens(text: str) -> list[str]:
    """Content tokens: lowercased, stopwords removed, lightly stemmed."""
    return [stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in STOP and len(t) > 1]


def sentences(text: str, min_chars: int = 25) -> list[str]:
    parts = [re.sub(r"\s+", " ", p).strip() for p in _SENT_SPLIT.split(text)]
    return [p for p in parts if len(p) >= min_chars]


def content_tokens(text: str) -> list[str]:
    """Tokens that carry meaning for the faithfulness check: stopwords dropped,
    short function words dropped, numbers kept (a wrong number is a wrong answer)."""
    return [t for t in tokens(text) if len(t) > 2 or t.isdigit()]
