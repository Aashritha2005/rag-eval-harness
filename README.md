# RAG Eval Harness

An evaluation harness for a retrieval-augmented question answering system over college handbooks. It measures the thing a demo cannot: whether the retrieved page was the right one, whether the answer is actually in it, and whether the system refuses when the handbooks do not cover the question.

Built to evaluate [Campus Policy Finder](https://github.com/Aashritha2005/Enterprise-AI-Knowledge-Assistant) — the FastAPI service that answers questions about college rules and cites the PDF page it used. The harness scores that service over HTTP, and ships a dependency-free baseline that mirrors its pipeline so the whole thing runs on a clean machine with no model download and no API key.

```
$ python -m rag_eval run
system: bm25-extractive - BM25 over 751 passages, extractive answer, gate: score>=0 and coverage>=0.45
corpus: 751 passages, k=5, split=all

all questions
-------------
  questions: 40 (30 answerable, 10 unanswerable)
  retrieval: gold page in top 1                     63.3%
  retrieval: gold page in top 5                     93.3%
  ...
  end to end (right answer+page, or correct refusal)  57.5%
```

## What it measures

| Metric | Question it answers |
|---|---|
| `page_hit@k` | Was the correct handbook page among the top k retrieved? |
| `mrr@k` | How high did the correct page rank? (mean reciprocal rank) |
| `answered` | Did the system answer instead of refusing? |
| `strict` | Did it answer, cite the correct page, and contain every required fact? |
| `partial` | Did it contain every required fact, ignoring which page it cited? |
| `faithful` | Share of the answer's content words that appear in the retrieved context |
| `false refuse` | Did it refuse a question the handbooks answer? |
| `correct refuse` | Did it refuse a question the handbooks do not answer? |
| `false answer` | Did it answer an unanswerable question (a hallucination risk)? |
| `end to end` | Right answer with the right page, or a correct refusal — one number for the whole pipeline |

Every metric is computed from a per-question record, so any number in the report can be checked against one line of it. `strict` is deliberately harsh: the answer must contain the specific fact (a number, a term) recorded in the eval set. A correct paraphrase without that fact counts as wrong. That is fair for extractive systems, which quote; for a generative system it undercounts, which is why `faithful` exists alongside it.

## The evaluation set

40 hand-written questions: 30 answerable, 10 not answerable from any of the three handbooks. Each answerable question records:

- the handbook and the **physical PDF page** the answer is on,
- a **verbatim quote** from that page,
- the **answer key** — the specific fact an answer must contain.

Each unanswerable question records terms that must be **absent from the whole corpus**, so "should refuse" is a checkable claim rather than an opinion.

`python -m rag_eval verify` re-reads the corpus and fails if any quote has drifted off its stated page, if an answer key is not on its page, or if an "absent" term actually appears:

```
$ python -m rag_eval verify
checked 40 items against 197 pages
  OK - all quotes on their stated pages, all absent terms truly absent
  20 dev items, 20 test items
```

Questions are split **20 dev / 20 test**. Thresholds are chosen on dev only (`python -m rag_eval tune`); the test split is never used for tuning.

## Results

All numbers below are from committed runs in [`reports/`](reports/), on the 40-question set at k=5.

### The baseline (BM25 retrieval + extractive answer + abstention gate)

| Metric | dev (20) | test (20) | all (40) |
|---|---|---|---|
| retrieval: gold page in top 1 | 60.0% | 66.7% | 63.3% |
| retrieval: gold page in top 5 | 93.3% | 93.3% | 93.3% |
| retrieval: MRR@5 | 71.9% | 75.8% | 73.8% |
| answered (of answerable) | 86.7% | 73.3% | 80.0% |
| strict (answer + page correct) | 53.3% | 53.3% | 53.3% |
| faithfulness | 100.0% | 100.0% | 100.0% |
| wrongly refused an answerable question | 13.3% | 26.7% | 20.0% |
| correctly refused an unanswerable question | 100.0% | 40.0% | 70.0% |
| answered an unanswerable question | 0.0% | 60.0% | 30.0% |
| **end to end** | **65.0%** | **50.0%** | **57.5%** |

### The same retrieval with the abstention gate removed (ablation)

| Metric | gated | ungated |
|---|---|---|
| strict | 53.3% | 56.7% |
| correct refuse | 70.0% | 0.0% |
| false answer | 30.0% | 100.0% |
| **end to end** | **57.5%** | **42.5%** |

The gate is worth 15 points end to end. Without it the system answers every question confidently, including all ten it cannot support.

### The real Campus Policy Finder, scored over HTTP

`--system policyfinder-http` runs the same 40 questions against the running FastAPI service.

| Metric | hybrid (its default) | keyword only (`RETRIEVAL_MODE=bm25`) |
|---|---|---|
| retrieval: gold page in top 1 | 63.3% | 20.0% |
| retrieval: gold page in top 3 | 76.7% | 33.3% |
| answered (of answerable) | 83.3% | 33.3% |
| strict | 53.3% | 23.3% |
| faithfulness | 99.4% | 98.6% |
| wrongly refused an answerable question | 16.7% | 66.7% |
| correctly refused an unanswerable question | 80.0% | 70.0% |
| **end to end** | **60.0%** | **35.0%** |

The service returns three citations per answer, so its retrieval metrics are measured over three results, not five.

## What the numbers say

**Retrieval is not the bottleneck.** The gold page is in the top 5 for 93% of answerable questions. The losses happen after retrieval: picking the right passage out of the page, and deciding whether to answer at all.

**The abstention gate is blunt.** It lifts end-to-end from 42.5% to 57.5%, but it still answers 3 of 10 unanswerable questions and refuses 1 in 5 answerable ones. Lexical overlap cannot tell "how much is a parking permit" (a fee the handbooks never mention) from a page of parking regulations that shares the same words. Every unanswerable question it got wrong is that shape: parking permit, gym membership fee, textbook buyback, cryptocurrency.

**The gate's thresholds do not transfer between retrieval modes.** The service scores 60% end to end in its default hybrid mode and 35% in keyword-only mode, where it refuses two thirds of answerable questions. Its constants (`MIN_COSINE`, `MIN_COVERAGE`) were chosen against the dense path; with `RETRIEVAL_MODE=bm25` they reject most valid answers. That is a deployment bug the harness finds in one run and a demo never would.

**Extractive answering cannot be unfaithful.** Faithfulness is 100% by construction for the baseline and 99.4% for the service, because both quote handbook text instead of generating. The metric is here for the generative path (`--system ollama`), where an answer can drift from its context.

## Run it

Requires Python 3.10+. Nothing else for the baseline.

```bash
python -m rag_eval verify                     # check the eval set against the corpus
python -m rag_eval tune                       # choose abstention thresholds on dev only
python -m rag_eval run                        # full report, dev and test
python -m rag_eval run --split test --json out.json
python -m rag_eval compare --systems bm25-extractive bm25-answer-all
python -m rag_eval systems                    # list systems under test
python -m pytest -q                           # 23 tests
```

Scoring the real service needs it running first:

```bash
git clone https://github.com/Aashritha2005/Enterprise-AI-Knowledge-Assistant
cd Enterprise-AI-Knowledge-Assistant/backend && pip install -r requirements.txt
uvicorn app.main:app --port 8000              # first request downloads the embedding model
python -m rag_eval run --system policyfinder-http
```

The generative path needs a local model, still free and offline:

```bash
ollama pull qwen2.5:7b
python -m rag_eval run --system ollama
```

Rebuilding the corpus from the source PDFs (only needed if a handbook changes):

```bash
python scripts/build_corpus.py            # downloads the PDFs and rewrites data/corpus/pages.jsonl
python scripts/build_corpus.py --check    # confirm the committed text still matches the PDFs
```

## Why Python

The system under test is a Python FastAPI service, and the metrics are arithmetic over its outputs. Keeping the harness in the same language means it can import the same corpus loader, call the service in-process or over HTTP, and run on a machine with nothing but Python — which is what makes `verify` and the whole suite runnable in CI in under a second.

The previous project in this portfolio (guardrails and red-team) was Java 17 + Maven, because the guardrails run inside a JVM service and belong there. For evaluation tooling, Python's cost is paid back in how quickly a metric can be added and checked against a hand-computed value.

## Honest caveats

- **40 questions is small.** One question is worth 2.5 points; treat differences under about 5 points as noise.
- **Test is a sanity check, not a clean benchmark.** Thresholds were tuned on dev only, but the eval set, the corpus and the baseline were designed together, so the test split is not a truly held-out set from an independent author.
- **Retrieval is measured at page level.** A page that contains the answer counts as a hit even if the retrieved passage was a different paragraph of it.
- **The answer key makes `strict` strict.** A correct answer phrased without the recorded fact counts as wrong.
- **Two unanswerable questions are genuinely hard** (parking permit, textbook buyback): the handbooks discuss both topics without giving the asked-for figure. That is the intended difficulty, not a broken item.
- **The handbooks belong to their institutions** (GD Goenka University, Oakton College, University of Evansville). Their text is committed here only so a run is reproducible; the source URLs and page numbers are recorded in every row of the corpus.

## Layout

```
rag_eval/
  corpus.py      pages -> passages, provenance kept
  bm25.py        BM25 ranking and question coverage
  systems.py     systems under test (baseline, ablation, HTTP service, Ollama)
  metrics.py     metric definitions, computed per question
  runner.py      eval set -> system -> records
  report.py      records -> readable report
  evalset.py     the eval set and its provenance check
  cli.py         verify / run / tune / compare / systems
data/
  corpus/pages.jsonl   197 handbook pages, one row per page
  evalset/evalset.jsonl   40 questions with provenance
  sources.json         the three handbooks and their public URLs
  pdf/                 source PDFs, downloaded on demand (not committed)
reports/          committed run outputs and their JSON records
config/thresholds.json   gate settings chosen on the dev split
tests/            23 tests, including hand-computed metric values
```

## Licence

MIT. The handbook text under `data/` is not covered by it.
