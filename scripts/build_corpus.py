"""Rebuild data/corpus/pages.jsonl from the public handbook PDFs.

Run this only when you want to regenerate the committed corpus:

    python scripts/build_corpus.py            # uses PDFs in data/pdf/ if present, else downloads
    python scripts/build_corpus.py --check    # verify the committed corpus still matches the PDFs

Provenance: every row records the source URL, the local PDF filename and the
physical PDF page number (page 1 is the cover), which is what a reader sees in
a PDF viewer. Text is extracted with pypdf; no cleaning beyond whitespace
normalisation, so page text stays greppable against the original PDF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PDF_DIR = DATA / "pdf"
OUT = DATA / "corpus" / "pages.jsonl"


def extract_pages(pdf_path: Path, doc_id: str, title: str, url: str) -> list[dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    rows = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        rows.append(
            {
                "doc": doc_id,
                "doc_title": title,
                "source_url": url,
                "pdf_file": pdf_path.name,
                "page": i,
                "chars": len(text),
                "text": text,
            }
        )
    return rows


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "rag-eval-harness/1.0 (corpus builder)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        dest.write_bytes(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare committed corpus to freshly extracted text")
    args = ap.parse_args()

    sources = json.loads((DATA / "sources.json").read_text())
    rows: list[dict] = []
    for s in sources:
        pdf = PDF_DIR / s["file"]
        if not pdf.exists():
            if args.check:
                print(f"missing {pdf}; cannot check", file=sys.stderr)
                return 2
            download(s["url"], pdf)
        rows.extend(extract_pages(pdf, s["id"], s["title"], s["url"]))

    if args.check:
        committed = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
        fresh = {(r["doc"], r["page"]): r["text"] for r in rows}
        stale = [k for k, r in (( (r["doc"], r["page"]), r) for r in committed) if fresh.get(k) != r["text"]]
        print(f"{len(committed)} committed pages, {len(stale)} differ from the PDFs")
        return 1 if stale else 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()[:16]
    print(f"wrote {len(rows)} pages to {OUT.relative_to(ROOT)} (sha256:{digest})")
    for s in sources:
        n = sum(1 for r in rows if r["doc"] == s["id"])
        print(f"  {s['id']:11s} {n:4d} pages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
