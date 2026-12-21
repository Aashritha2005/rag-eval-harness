"""Command line entry point: ``python -m rag_eval <command>``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .corpus import DEFAULT_PAGES, chunk_pages, load_pages
from .evalset import DEFAULT_SET, load_items, verify
from .metrics import summarise
from .report import report
from .runner import run
from .systems import BM25AnswerAll, BM25Extractive, OllamaRag, PolicyFinderHTTP

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = ROOT / "config" / "thresholds.json"


def _thresholds() -> dict:
    if THRESHOLDS.exists():
        return json.loads(THRESHOLDS.read_text())
    return {"min_score": 4.0, "min_coverage": 0.5}


def _build(name: str, k: int):
    pages = load_pages(DEFAULT_PAGES)
    passages = chunk_pages(pages)
    t = _thresholds()
    if name == "bm25-extractive":
        return BM25Extractive(passages, min_score=t["min_score"], min_coverage=t["min_coverage"], k=k), passages
    if name == "bm25-answer-all":
        return BM25AnswerAll(passages, k=k), passages
    if name == "policyfinder-http":
        return PolicyFinderHTTP(), passages
    if name == "ollama":
        return OllamaRag(passages, k=k), passages
    raise SystemExit(f"unknown system {name!r}")


def cmd_verify(args) -> int:
    pages = load_pages(args.pages)
    items = load_items(args.set)
    problems = verify(items, pages)
    print(f"checked {len(items)} items against {len(pages)} pages")
    if problems:
        for p in problems:
            print("  FAIL", p)
        return 1
    dev = sum(1 for i in items if i.split == "dev")
    print("  OK - all quotes on their stated pages, all absent terms truly absent")
    print(f"  {dev} dev items, {len(items) - dev} test items")
    return 0


def cmd_run(args) -> int:
    items = load_items(args.set)
    if args.split != "all":
        items = [i for i in items if i.split == args.split]
    system, passages = _build(args.system, args.k)
    if hasattr(system, "available"):
        ok, why = system.available()
        if not ok:
            print(f"system {system.name} is not available: {why}", file=sys.stderr)
            return 2
    print(f"system: {system.name} - {system.description}")
    print(f"corpus: {len(passages)} passages, k={args.k}, split={args.split}\n")
    records = run(system, items, k=args.k)
    print(report(records))
    if args.json:
        payload = {
            "system": system.name,
            "description": system.description,
            "k": args.k,
            "summaries": {
                s: summarise([r for r in records if s == "all" or r.split == s])
                for s in ("dev", "test", "all")
            },
            "records": [r.__dict__ for r in records],
        }
        Path(args.json).write_text(json.dumps(payload, indent=2, default=str))
        print(f"wrote {args.json}")
    return 0


def cmd_tune(args) -> int:
    """Sweep the abstention gate on the dev split only and store the winner.

    The test split is never read here, which is the point: the numbers reported
    on test are produced by thresholds chosen without looking at it.
    """
    items = [i for i in load_items(args.set) if i.split == "dev"]
    _, passages = _build("bm25-extractive", args.k)
    best = None
    grid = []
    for score in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
        for cov in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
            sys_ = BM25Extractive(passages, min_score=score, min_coverage=cov, k=args.k)
            s = summarise(run(sys_, items, k=args.k))
            grid.append((s["end_to_end"], s["strict_accuracy"], s["correct_refusal_rate"], score, cov))
            # end to end first; among ties prefer the setting that answers more
            # questions correctly rather than the one that refuses more
            key = (round(s["end_to_end"], 4), round(s["strict_accuracy"], 4))
            if best is None or key > best[0]:
                best = (key, score, cov, s)
    assert best
    _, score, cov, s = best
    THRESHOLDS.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLDS.write_text(json.dumps({"min_score": score, "min_coverage": cov}, indent=2) + "\n")
    print(f"best on dev: min_score={score} min_coverage={cov}")
    print(f"  dev end_to_end {s['end_to_end'] * 100:.1f}%, strict {s['strict_accuracy'] * 100:.1f}%")
    print(f"  wrote {THRESHOLDS.relative_to(ROOT)}")
    print("\n  dev grid (top 8 by end-to-end):")
    print("    e2e    strict  refusals  min_score  min_coverage")
    for e2e, strict, ref, score, cov in sorted(grid, key=lambda g: (-g[0], -g[1]))[:8]:
        print(f"    {e2e * 100:5.1f}% {strict * 100:5.1f}%  {ref * 100:6.1f}%   {score:7.1f}   {cov:.2f}")
    return 0


def cmd_compare(args) -> int:
    """Run several systems over the same questions and print one table."""
    items = load_items(args.set)
    if args.split != "all":
        items = [i for i in items if i.split == args.split]
    rows, names = [], []
    for name in args.systems:
        system, passages = _build(name, args.k)
        if hasattr(system, "available"):
            ok, why = system.available()
            if not ok:
                print(f"  skipping {name}: {why}", file=sys.stderr)
                continue
        recs = run(system, items, k=args.k)
        rows.append(summarise(recs))
        names.append(name)
    cols = [
        ("page_hit@1", "hit@1"), ("page_hit@5", "hit@5"), ("mrr@5", "MRR@5"),
        ("answered_rate", "answered"), ("strict_accuracy", "strict"),
        ("faithfulness", "faithful"), ("false_refusal_rate", "false refuse"),
        ("correct_refusal_rate", "correct refuse"), ("false_answer_rate", "false answer"),
        ("end_to_end", "end to end"),
    ]
    print("| metric | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for key, label in cols:
        print(f"| {label} | " + " | ".join(f"{r[key] * 100:.1f}%" for r in rows) + " |")
    return 0


def cmd_systems(args) -> int:
    for name, desc in [
        ("bm25-extractive", "BM25 + extractive answer + abstention gate (default, no downloads)"),
        ("bm25-answer-all", "same retrieval, gate removed (ablation)"),
        ("policyfinder-http", "the real Campus Policy Finder service over HTTP"),
        ("ollama", "BM25 + local Ollama generation (free, offline)"),
    ]:
        print(f"  {name:18s} {desc}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rag_eval", description="RAG evaluation harness for the Campus Policy Finder")
    ap.add_argument("--set", default=str(DEFAULT_SET))
    ap.add_argument("--pages", default=str(DEFAULT_PAGES))
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify", help="check the eval set against the corpus")
    v.set_defaults(func=cmd_verify)

    r = sub.add_parser("run", help="run the eval set through a system")
    r.add_argument("--system", default="bm25-extractive")
    r.add_argument("--k", type=int, default=5)
    r.add_argument("--split", default="all", choices=["dev", "test", "all"])
    r.add_argument("--json", default="")
    r.set_defaults(func=cmd_run)

    t = sub.add_parser("tune", help="choose abstention thresholds on the dev split")
    t.add_argument("--k", type=int, default=5)
    t.set_defaults(func=cmd_tune)

    c = sub.add_parser("compare", help="run several systems and print one table")
    c.add_argument("--systems", nargs="+", default=["bm25-extractive", "bm25-answer-all"])
    c.add_argument("--k", type=int, default=5)
    c.add_argument("--split", default="all", choices=["dev", "test", "all"])
    c.set_defaults(func=cmd_compare)

    s = sub.add_parser("systems", help="list the systems under test")
    s.set_defaults(func=cmd_systems)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
