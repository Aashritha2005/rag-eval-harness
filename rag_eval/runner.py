"""Run an evaluation set through a system and collect records."""
from __future__ import annotations

import time

from .evalset import Item
from .metrics import Record
from .systems import System


def run(system: System, items: list[Item], k: int = 5, progress=None) -> list[Record]:
    records = []
    for it in items:
        t0 = time.perf_counter()
        resp = system.answer(it.question)
        elapsed = (time.perf_counter() - t0) * 1000
        meta = dict(resp.meta)
        meta["ms"] = round(elapsed, 1)
        records.append(
            Record(
                item_id=it.id,
                split=it.split,
                answerable=it.answerable,
                question=it.question,
                doc=it.doc,
                gold_page=it.gold_page,
                answer=resp.answer,
                abstained=resp.abstained,
                retrieved=resp.retrieved[:k],
                citations=resp.citations,
                context=resp.context,
                answer_key=it.answer_key,
                meta=meta,
            )
        )
        if progress:
            progress(it, records[-1])
    return records
