# Healthcare Research RAG over PubMed Central

Grounded question answering and summarization over PubMed Central Open Access literature. It uses hybrid retrieval (OpenSearch BM25 + Qdrant dense), reranking, and citation-required answers. All model inference goes through the [LLM Gateway](../01-llm-gateway/).

> Part of the Live Projects portfolio. See [SHARED_STANDARDS.md](../SHARED_STANDARDS.md) for conventions and the milestone definition of done.

## Re-measured on one desktop (2026-11-29)

Every before/after below was run on the same machine in one session (AMD Ryzen 7 9800X3D, RTX 5070 Ti 16 GB, Ollama 0.40.19); the "before" code is the original commit, checked out and run there. Details: [summary.md](docs/benchmarks/2026-11-29-xtrrage-rerun/summary.md).

| Metric | Before | After |
|---|---|---|
| NDCG@10, BM25 → hybrid + MedCPT (92 test questions) | 0.601 | **0.729** (CI +0.067 to +0.195) |
| Recall@5 | 0.728 | **0.891** |
| Answer accuracy, llama3.2, citation repair off → on | 82.6% | **85.9%** |
| Judge kappa vs 88 reference labels: one-word / claim-by-claim | - | **0.55 / 0.38** |
| Same-family judge: unfaithful answers caught | - | **0 of 4** |

The citation-repair gain is smaller than on the laptop (+3.3 vs +5.5 points) because llama3.2 left fewer answers uncited on this GPU and Ollama version.

## Overview

Researchers need answers they can check against the literature. This system ingests the
**PubMed Central Open Access** subset with PMCID normalization and deduplication, then
chunks articles by section. Retrieval is hybrid: BM25 in OpenSearch plus dense vectors in
Qdrant, followed by reranking. A LangGraph workflow produces **citation-required
answers**, and it abstains when the evidence is weak.

The service never calls a model provider directly. All chat and embedding calls go to
the **LLM Gateway (project 01)** through its OpenAI-compatible API, so routing, caching,
rate limits, and per-query cost and latency come from the gateway.

**Result:** on 92 held-out questions over 500 PMC articles, hybrid retrieval with MedCPT
reranking **raised NDCG@10 by 24% (0.592 → 0.734, paired 95% CI +0.08 to +0.21) against
BM25**. Answer accuracy rose from **82.6% to 88.0% (+5.4 points)** against the fair control,
BM25 top 5 through the same pipeline and prompt, and from 77.2% against the simpler M1
baseline. With N = 92 the answer-level gain is not statistically significant (CI −3.3 to
+15.2 points), so the claim this project makes is the retrieval gain. **95.3% of answers were
faithful to the retrieved passages** (81/85, CI 88.5-98.2) by reference labels that an LLM
produced sentence by sentence, blind to every automatic judge. Those labels also showed that
the one-word LLM judges overstated their own reliability (kappa 0.58, not 0.83) and that a
same-family judge misses its generator's errors (0 of 4). p95 latency is 0.86 s on an RTX
5070 Ti desktop (8.5 s on a 20 W laptop GPU) at $0 per query.
Details, caveats and confidence intervals are in [Evaluation & Results](#evaluation--results).

## Tech Stack

| Layer | Tools |
|---|---|
| API | FastAPI, Uvicorn |
| Orchestration | LangGraph (retrieve → rerank → gate → generate → verify → repair / abstain) |
| Sparse retrieval | OpenSearch 2.17 (BM25, English analyzer) |
| Dense retrieval | Qdrant 1.19 + `nomic-embed-text` embeddings via the gateway; RRF fusion |
| Reranking | `ncbi/MedCPT-Cross-Encoder` (PubMed-trained), fp16 on the GPU (`[rerank]` extra) |
| LLM inference | 01-llm-gateway (OpenAI-compatible) → Ollama `qwen2.5:7b-instruct` (default since 2026-10-19; `llama3.2` 3B before) |
| Data | PubMed Central Open Access (CC BY/CC0) via NCBI E-utilities + BioC API |
| Observability | Prometheus, Grafana, OpenTelemetry → Jaeger (shared with the gateway) |
| CI | GitHub Actions: lint, tests, compose smoke test, integration tests, retrieval gate |

## Architecture

| Component | Responsibility |
|---|---|
| **Ingestion** (`ingest.py`) | Search PMC per topic, fetch BioC full text, keep CC BY/CC0, normalize PMCIDs, dedupe, chunk by section |
| **Indexers** (`bm25.py`, `dense.py`, `indexing.py`) | Idempotent upserts to OpenSearch and Qdrant, with payload/keyword fields for metadata filters |
| **Retriever** (`hybrid.py`) | BM25 and dense in parallel, fused with reciprocal rank fusion; filters on section, topic, PMCID, year |
| **Reranker** (`rerank.py`) | MedCPT cross-encoder over the top 20 candidates; its best score drives abstention |
| **LangGraph flow** (`rag.py`) | retrieve → rerank → gate (abstain if weak) → generate with numbered citations → verify → one citation-repair turn |
| **API** (`main.py`) | `/ask`, `/summarize`, `/health`, `/ready`, `/metrics` |
| **Gateway client** (`gateway.py`) | OpenAI-compatible client for all chat and embedding calls; reads token usage and `x-gateway-cost-usd` |
| **Evaluation** (`rag_eval.py`) | Retrieval and answer metrics vs the BM25 baseline, dev-tuned threshold, bootstrap CIs, report |

```
  NCBI E-utilities + BioC ──► ingest (CC BY/CC0, PMCID normalize, dedupe, section chunks)
                                     │                         │
                                     ▼                         ▼
                             OpenSearch (BM25)        Qdrant (nomic-embed-text)
                                     └────── RRF hybrid ───────┘
                                                 │ top 20
  client ──► FastAPI /ask ──► LangGraph: retrieve ─► MedCPT rerank ─► gate ──(weak)──► abstain
                 │                                                     │ top 5
                 │                                              generate ─► verify ─► answer + citations
                 │                                                     ▲        │ uncited: repair once
                 ▼                                                     │        ▼
       /metrics ─► Prometheus ─► Grafana      embeddings + chat ──► 01-llm-gateway ─► Ollama (GPU)
       OTel spans ─────────────────────────────► Jaeger ◄────────── (same trace)
```

## Setup

### Prerequisites
- Python 3.11
- **01-llm-gateway running**, on `http://127.0.0.1:8000` by default, with a client API
  key. Ollama needs `qwen2.5:7b-instruct` (or `llama3.2`, see `CHAT_MODEL`) and
  `nomic-embed-text` pulled, and the gateway's `OLLAMA_MODELS` must list the chat model.
- Docker Desktop, for OpenSearch 2.17 and Qdrant 1.19 (`docker compose`). OpenSearch runs
  single-node with the security plugin disabled (local dev only) and a 512 MB heap. The
  search backends idle at about 1 GB of RAM.
- For reranking: `pip install -e ".[rerank]"`. On an NVIDIA GPU, install the CUDA build of
  torch first (see `pyproject.toml`). MedCPT used about 0.5 GB of VRAM next to `llama3.2`
  on a 6 GB card.
- Optional: GNU Make (see the Windows note below)

### Install
```bash
git clone <repo-url> 02-healthcare-rag && cd 02-healthcare-rag
py -3.11 -m venv .venv            # Windows; on macOS/Linux use: python3.11 -m venv .venv
source .venv/Scripts/activate     # Git Bash; PowerShell: .venv\Scripts\Activate.ps1; macOS/Linux: source .venv/bin/activate
make install                      # = pip install -e ".[dev]"
```

### Environment config
```bash
cp .env.example .env              # then fill in values; .env is git-ignored
```
Set `GATEWAY_BASE_URL` and `GATEWAY_API_KEY` to match the gateway. `GATEWAY_API_KEY`
must be one of the gateway's `GATEWAY_API_KEYS`. Set `OPENSEARCH_URL` and `QDRANT_URL`
to your local services. NCBI settings are optional but are good etiquette for bulk
downloads.

### Data: PubMed Central Open Access
`make ingest` (= `python -m healthcare_rag.ingest all --per-topic 50`) builds the corpus:

1. **Search:** NCBI E-utilities searches PMC for each of 10 clinical topics: type 2
   diabetes, hypertension, heart failure, atrial fibrillation, stroke, asthma, sepsis,
   tuberculosis, major depressive disorder and osteoporosis. Searches are by title,
   limited to the `"open access"[filter]`, published 2016–2023.
2. **Download:** full text comes from the NCBI BioC API, which labels each passage with
   its section. Only **CC BY / CC0** articles are kept (NC/ND licenses are skipped).
   PMCIDs are normalized (`123`, `pmc123` and `PMC0123` all become `PMC123`) and
   deduplicated across topics.
3. **Chunk:** chunks are section-aware (abstract, introduction, methods, results,
   discussion, conclusion). Paragraphs are packed to about 220 words (max 320) and never
   cross a section boundary. References, tables, figures and front matter are dropped,
   and passages that are exact duplicates anywhere in the corpus are removed.
4. **Index:** chunks are upserted into OpenSearch (BM25, English analyzer) keyed by
   `PMCID:position`. They are embedded with `nomic-embed-text` **through the gateway**
   and upserted into Qdrant under a deterministic UUID. Re-running embeds only chunks
   Qdrant doesn't have yet.

Raw files and chunks live under `DATA_DIR` (git-ignored). The PMCIDs, topics, years,
journals and licenses are recorded in [eval/pmc_manifest.json](eval/pmc_manifest.json),
so the exact corpus can be rebuilt.

**Current corpus (built 2026-10-03):** 500 articles (50 per topic), 8,369 chunks, and 3
duplicate chunks dropped. Indexing measured on the laptop described below, on AC power:
- BM25 upsert: 17 s (17 s on the RTX 5070 Ti desktop too).
- Embedding: 163 s (51 chunks/s, 2.95 M tokens, $0 on the local backend); 58 s
  (143 chunks/s) on the desktop, with the gateway rate limit off.
- A second run embedded 0 chunks and left both counts unchanged. The counts also
  survived a container restart.

## How to Run

> **Windows note:** `make` isn't installed on Windows by default. Install it with `choco install make`, or run the
> targets from **Git Bash**. You can also run the commands in the `Makefile` yourself
> (for example, `python -m pytest` instead of `make test`).

### Run everything in Docker
```bash
docker compose up -d --build          # API :8010, OpenSearch :9200, Qdrant :6333, Prometheus :9091, Grafana :3001
curl 127.0.0.1:8010/health            # liveness
curl 127.0.0.1:8010/ready             # 200 when OpenSearch and Qdrant are reachable, else 503
docker compose down                   # = make down (add -v to drop the indexes)
```
The app container reaches the gateway on the host through `host.docker.internal:8000`
(override with `GATEWAY_BASE_URL_DOCKER`). `/ready` reports the gateway's status but does
not require it. The image has no torch, so the container runs hybrid retrieval without the
reranker; run the API on the host for the full system. `make up-stack` also starts
01-llm-gateway's compose stack from `../01-llm-gateway`.

### Run the API on the host
```bash
# 1. Start the LLM Gateway (in ../01-llm-gateway): make run
make up                               # 2. OpenSearch + Qdrant in Docker
make ingest                           # 3. Download, chunk, embed and index 500 PMC articles
make dev                              # 4. API on http://127.0.0.1:8010 with auto-reload
```

### Reproduce the evaluation and the demo
```bash
make eval HARDWARE="<machine, GPU, power state>"   # retrieval + tuning + answers + docs/evaluation_report.md
python scripts/demo.py --markdown docs/demo.md     # scripted walkthrough of every endpoint
```
Check that a laptop is on AC power before measuring. `make eval` took about 1 hour on the
20 W laptop GPU and 8.4 minutes on an RTX 5070 Ti desktop.

### Run the M1 baseline
```bash
# Needs `make up` and the gateway on :8000, with GATEWAY_API_KEY set in .env
make eval-baseline HARDWARE="<your machine and power state>"
# = index eval/toy/corpus.json into OpenSearch, answer eval/toy/questions.json,
#   write eval/results/baseline_bm25.json (git-ignored) and docs/baseline_results.md
```

### Try it
```bash
# Ask a question. Optional filters: sections, topics, pmcids, year_min, year_max
curl -X POST http://127.0.0.1:8010/ask -H "Content-Type: application/json" \
  -d '{"question": "Why do some patients on lisinopril get a dry cough?"}'

# Summarize one indexed article
curl -X POST http://127.0.0.1:8010/summarize -H "Content-Type: application/json" \
  -d '{"pmcid": "PMC1234567"}'
```
`/ask` returns the answer, numbered citations (PMCID, section, link and snippet), per-stage
timings and token usage and cost. If the evidence is weak, it abstains with a fixed message
and a `reason`:
- `no_hits`: nothing was retrieved.
- `low_score`: the best reranker score is below `ABSTAIN_THRESHOLD`.
- `model_insufficient`: the model replied that the passages don't contain the answer.
- `uncited`: the answer cited none of the passages it was given.

To try it on the toy corpus before ingesting PMC (M3):
```bash
make index-toy && OPENSEARCH_INDEX=toy_chunks make dev
```

### Observability
- **Metrics:** `GET /metrics` (Prometheus). It exposes request latency by endpoint,
  latency per RAG stage (retrieve / rerank / generate / repair), answer outcomes
  (answered or the abstention reason), tokens, gateway-reported cost, citations per
  answer and the best reranker score.
- **Dashboard:** `docker compose up` also starts Prometheus on **:9091** and Grafana on
  **:3001**, with the *Healthcare RAG* dashboard provisioned (anonymous view). The ports
  differ from project 01's Prometheus/Grafana so both stacks can run side by side.
  Prometheus scrapes the API in compose, the API on the host (`make dev`), and the
  gateway's `/metrics`. That lets the dashboard put per-query cost and latency next to the
  gateway's upstream latency.
- **Traces:** set `OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318` to export to
  project 01's Jaeger (UI on :16686). The API creates a span per RAG stage, and its httpx
  calls carry `traceparent`. One trace therefore covers `/ask`, the embedding call, the
  rerank, and the generation inside the gateway (guardrails, cache, router, Ollama).
- **Alerts:** written down in [deploy/prometheus/alerts.yml](deploy/prometheus/alerts.yml)
  and evaluated by Prometheus:

  | Alert | Fires when |
  |---|---|
  | AskLatencyHigh | `/ask` p95 > 10 s for 5 min (measured test p95 on the 20 W laptop: 8.5 s with qwen2.5:7b, 7.6 s with llama3.2; 0.86 s with qwen2.5:7b on the RTX 5070 Ti desktop) |
  | AbstentionRateHigh | more than 50% of `/ask` requests abstain over 15 min |
  | UncitedAnswersHigh | more than 20% of answers are dropped for missing citations over 15 min |
  | BackendErrors | more than 5 gateway or search failures in 5 min |

![Grafana dashboard during 94 /ask requests](docs/grafana-dashboard.png)

*The dashboard during a live run of 94 `/ask` requests (dev questions, then 40 test
questions) against the full system.*

![One /ask trace across the RAG API and the LLM gateway](docs/jaeger-trace.png)

*One `/ask` trace in Jaeger, 54 spans over 2 services: retrieve (with the embedding call
through the gateway), rerank, then generation inside the gateway.*

### Lint and test
```bash
make lint     # ruff check + ruff format --check
make test     # pytest: 122 unit tests, no Docker or network needed
make coverage # the same with line coverage (63%; fails below 60%)
make test-integration  # tests marked `integration` (needs `make up`)
make format   # auto-fix lint and formatting
```

## Evaluation & Results

**Headline (test split; retrieval measured 2026-10-03, generator 2026-10-19):** Against
BM25, the full system raised **NDCG@10 from 0.592 to 0.734 (+24%, CI +0.08 to +0.21)** on 92
held-out PubMed Central questions. Answer accuracy was **88.0% vs 82.6%** for the same pipeline
on BM25 alone (+5.4 points, not significant at N = 92) and 77.2% for the M1 baseline. **95.3% of
answers were faithful to the passages** by LLM-produced reference labels (see below). It
declined **14 of 14** out-of-scope questions and 29 of 30 harder near-domain ones; the baselines
did about as well (14/14 and 30/30 or 28/30), so abstention does not separate the systems. End-to-end p50 / p95 latency
was 0.57 s / 0.86 s on an RTX 5070 Ti desktop (5.5 s / 8.5 s on a laptop GPU held to 20 W).

### Method
- **Corpus:** 500 CC BY/CC0 PMC OA articles, 8,369 chunks (see *Data* above).
- **Questions:** 159 in [eval/qa/questions.json](eval/qa/questions.json).
  - 139 are answerable: one passage per article, sampled with a fixed seed from results,
    abstract, discussion and conclusion sections
    ([scripts/sample_qa_passages.py](scripts/sample_qa_passages.py)). An LLM wrote each
    question and its reference answer keywords from that passage, paraphrasing rather
    than copying wording. That source chunk is the relevant chunk.
  - 20 are out of scope: medical questions the corpus does not cover.
  - The questions and labels are LLM-generated, not written by clinicians. Questions
    generated from a passage are easier to retrieve than real user questions, so absolute
    scores are optimistic; the comparisons between systems use the same questions.
- **Split:** dev = every third question (53). Dev was used only to pick the abstention
  threshold and rerank depth, and to decide on citation repair. Test = 106 questions (92
  answerable, 14 out of scope); all numbers below are on test.
- **Baselines:** two controls, both BM25-only (OpenSearch).
  - `bm25_rag`, **the fair control**: the same LangGraph pipeline, prompt, citation check and
    repair turn as the full system, with BM25 top 5 and no reranker or dense retrieval. Only
    retrieval differs, so this isolates what the project adds.
  - `m1_baseline`, the first version built: top 3 passages, a simpler prompt, one gateway call,
    no citation check or abstention logic. It differs from the full system in passages,
    prompt and post-processing, so it is kept as "where the project started", not as the
    headline comparison.
- **Full system:**
  1. hybrid retrieval (BM25 + `nomic-embed-text` dense, RRF), top 20
  2. MedCPT cross-encoder rerank, keep top 5
  3. abstain if the best rerank score is below 6.43 (tuned on dev)
  4. the chat model via the gateway, with numbered citations (`llama3.2` 3B in the
     2026-10-03 run; `qwen2.5:7b-instruct` since 2026-10-19)
  5. verify: drop uncited answers, after one citation-repair turn
- **Reproduce:** `make eval HARDWARE="..."` writes
  [docs/evaluation_report.md](docs/evaluation_report.md).

### Retrieval (test, 92 answerable questions; relevance = the source chunk)

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | p50 / p95 latency |
|---|---|---|---|---|---|---|
| **BM25 (baseline)** | 0.380 | 0.717 | 0.848 | 0.512 | 0.592 | 12 / 21 ms |
| Dense (nomic-embed-text) | 0.293 | 0.739 | 0.870 | 0.484 | 0.577 | 47 / 59 ms |
| Hybrid (RRF) | 0.380 | 0.728 | 0.913 | 0.530 | 0.620 | 44 / 61 ms |
| **Hybrid + MedCPT rerank (top 20)** | **0.489** | **0.891** | **0.978** | **0.656** | **0.734** | 302 / 346 ms |

NDCG@10 gain over BM25: +0.143 (95% paired bootstrap CI +0.082 to +0.211). Reranking the
top 50 instead of 20 gave no gain on dev at 2.4× the rerank latency.

### Answers (test)

Two generators, same retrieval, reranking, threshold and prompt. The `llama3.2` columns are the
2026-10-03 run; `qwen2.5:7b-instruct` was chosen on dev on 2026-10-19 and run on test once
([details](docs/benchmarks/2026-10-19-generator/README.md)).

| Metric | M1 baseline, llama3.2 | Full, llama3.2 | M1 baseline, qwen2.5:7b | **Full, qwen2.5:7b (default)** |
|---|---|---|---|---|
| Answer accuracy (keyword match; abstain counts as wrong) | 77.2% | 87.0% | 77.2% | **88.0%** |
| Answer accuracy, BM25 through the same pipeline (`bm25_rag`) | 80.4% | 87.0% | 82.6% | **88.0%** |
| Answer accuracy, adjudicated | 75.0% | 82.6% | 77.2% | **84.8%** |
| **Faithful to the passages, reference labels** | - | 88.6% (78/88) | - | **95.3% (81/85)** |
| Answered rate, answerable | 85.9% | 95.7% | 89.1% | 92.4% |
| Cites the source chunk (when answered) | 53.2% | 63.6% | 56.1% | 75.3% |
| Cites the source article (when answered) | 96.2% | 98.9% | 100% | 100% |
| Answers with at least one valid citation | 96.2% | 100% | 100% | 100% |
| Out-of-scope questions declined | 14/14 | 14/14 | 14/14 | 14/14 |
| Abstention precision | 51.9% | 77.8% | 58.3% | 66.7% |
| End-to-end latency p50 / p95 | 2.7 s / 3.7 s | 4.1 s / 7.6 s | 4.1 s / 6.4 s | 5.5 s / 8.5 s |
| Mean prompt / completion tokens | 1,175 / 31 | 1,689 / 50 | 1,193 / 37 | 1,604 / 34 |
| Cost per query (gateway-reported) | $0 | $0 | $0 | $0 |

- **Statistical strength:** against the fair control (`bm25_rag`), keyword accuracy is +5.4
  points with qwen (paired bootstrap 95% CI −3.3 to +15.2) and +6.5 with llama (−3.3 to
  +17.4): **not significant at N = 92**. Against M1 it is +10.9 with qwen (+0.0 to +20.7) and
  +9.8 with llama (+0.0 to +19.6). The retrieval gain is significant (NDCG@10 CI +0.08 to
  +0.21); the answer-level gain needs a larger question set to confirm. The CIs come from
  the committed per-question answers (`docs/benchmarks/2026-10-19-generator/answers_qwen7b.json`,
  `docs/benchmarks/2026-10-19-faithfulness/answers_llama32_2026-10-03.json`).
- **Faithfulness and the >90% target (2026-10-19):** every answered test question of the
  full system got a reference label: an LLM read each answer sentence against the passages,
  blind to every judge's verdict. These are not clinician or human labels.
  With llama3.2, 78/88 = **88.6%** were faithful, short of the target. With qwen2.5:7b,
  81/85 = **95.3%** (95% CI 88.5-98.2): the target is met on the point estimate, but the
  interval still reaches below 90%, and on the 85 questions both answered the difference
  (77 vs 81) is not significant (McNemar p = 0.39). Two of llama's ten unfaithful answers
  became abstentions.
- **One-word LLM judges were checked against those reference labels, and none can replace them.** The one-word
  `qwen2.5:7b` judge agrees with the llama labels at kappa 0.58 (a 20-item audit had
  suggested 0.83). Asking it to list and quote claims first was worse (0.31), and gemma3:4b
  says YES to almost everything. Judging qwen's own answers, the qwen judge caught **0 of 4**
  unfaithful ones, so a judge from the generator's family is not used for the headline.
  Details: [faithfulness](docs/benchmarks/2026-10-19-faithfulness/README.md),
  [generator](docs/benchmarks/2026-10-19-generator/README.md).
- **Dev changes that did not help:** sentence-level citation relabeling (89.1% → 87.0%
  judged faithful), dropping weakly supported sentences (-19 points accuracy), prompt v2, a
  terse prompt (fragments like "82.9% [2]"), and `qwen2.5:3b` (declined 43% of answerable
  questions).
- **Keyword grading, checked:** every answer where the keywords and an LLM correctness judge
  disagree (27 with llama, 11 with qwen) was read and adjudicated one by one. Corrected accuracy is in the table;
  keywords overstate the full system by 3-4 points.
- **Cost of the bigger generator:** about +1.5 s at p50 on this GPU, because 18% of the 7B
  model runs on the CPU next to the embedder and the reranker. `CHAT_MODEL=llama3.2` gives
  back the faster, less faithful configuration.
- **How out-of-scope questions are declined:** the full system declines them **without
  calling the LLM** (rerank score gate). The baselines need a generation call to say they
  don't know. The 20 out-of-scope questions are off-topic for the corpus (for example mpox,
  Gaucher disease), and the threshold was tuned on only 6 of them, so 14/14 is an easy test.
- **Harder unanswerable questions** ([near-domain benchmark](docs/benchmarks/2026-11-27-near-domain/summary.md)):
  30 article-specific biomedical questions written by an LLM from PMC articles outside the
  corpus, so the corpus holds related text but not the answer. Declined: full system 29/30
  (CI 83-99%), `bm25_rag` 30/30, M1 28/30. Abstention still does not separate the systems:
  with a strict prompt, a 7B model declines well on its own. What the score gate adds is
  cost: it declined 22 of the 30 without an LLM call.
- **Citation repair:** the first measured run (v1) discarded uncited answers, which gave
  81.5% accuracy for the llama full system. Dev showed that every discarded answer was
  otherwise correct, so v2 adds one follow-up turn asking for citations. Both runs are in
  the report.
- **Cost:** $0, because the gateway prices the local Ollama backend at zero. Token counts
  are logged for pricing a hosted backend.
- **Hardware:** Acer Nitro V 15 (i5-13420H, RTX 4050 Laptop 6 GB) on AC power over
  USB-C, with the GPU held to **20 W**. Ollama, the embedder and the reranker share that
  GPU, and requests run one at a time.
- **Re-run on a desktop (2026-11-27):** AMD Ryzen 7 9800X3D, RTX 5070 Ti 16 GB at full power,
  same code, corpus, questions and `make eval`
  ([report](docs/benchmarks/2026-11-27-xtrrage/evaluation_report.md)). Quality held: accuracy
  77.2% → 88.0% (identical), NDCG@10 0.595 → 0.732 (vs 0.592 → 0.734), 14/14 out-of-scope
  declined, 75.6% of answers cite the source chunk. Latency fell about 10×: full system p50 /
  p95 **0.57 s / 0.86 s** (was 5.5 s / 8.5 s), M1 baseline 0.45 s / 0.67 s (was 4.1 s / 6.4 s),
  hybrid retrieval + rerank 84 / 90 ms (was 302 / 346 ms). BM25 retrieval alone was slower
  (48 vs 12 ms p50) on a freshly started OpenSearch container. Faithfulness (95.3%) comes from
  reference labels of the laptop run's answers and was not re-labelled.

### PubMedQA (external benchmark, measured 2026-10-03)

The same pipeline on the 500 expert-labelled PQA-L test questions (`make pubmedqa`), with
the 1,000 PQA-L abstracts, minus their conclusions, indexed separately. Answers must start
with yes, no or maybe.

| | Oracle abstract only | M1 baseline | Full system |
|---|---|---|---|
| Accuracy | 61.4% | 61.8% | 61.8% |
| Macro-F1 | 0.410 | 0.424 | 0.419 |
| Gold abstract in the passages shown | 100% | 98.6% | 99.6% |
| Latency p50 / p95 | 2.6 s / 3.8 s | 3.2 s / 4.6 s | 4.3 s / 7.5 s |

Retrieval is not the bottleneck here: the gold abstract is almost always shown, and even
the oracle that is handed it scores 61.4%. The limit is the 3B generator's (llama3.2; not re-run
with qwen2.5:7b) yes/no/maybe
reasoning (it never says "maybe" in the full system), so the full system's +0.0 points
over the baseline (95% CI -3.2 to +3.2) is expected. Full table:
[docs/pubmedqa_results.md](docs/pubmedqa_results.md).

### M1 baseline: BM25-only + one gateway call (measured 2026-10-03)

**What it is:** the control that later pipelines are compared against. The question is sent
as a BM25 query to OpenSearch (English analyzer, `title` + `text`). The top 3 passages go
into one chat call to `llama3.2` (3B) through the LLM Gateway, at temperature 0 with the
gateway cache bypassed. There is no reranking, no dense retrieval and no abstention logic.

**Data:** a self-written toy corpus of **24 short passages** on common clinical topics
(`eval/toy/corpus.json`) and **24 questions** (`eval/toy/questions.json`). Each question
has one relevant passage and a reference answer, given as keyword groups. An answer counts
as correct when every keyword group appears as a whole term in it.

**Setup:** Acer Nitro V 15 (i5-13420H, RTX 4050 Laptop GPU 6 GB) on AC power over USB-C,
so the GPU is held to a **20 W power limit** (60 W default), as in project 01. Ollama 0.35.0
runs natively on the GPU, the gateway on the host, and OpenSearch 2.17.1 in Docker Desktop
with a 512 MB heap. Requests are sequential, after one warm-up request. Latency is client-side
wall-clock time.

| Metric (N = 24) | Run 1 | Run 2 |
|---|---|---|
| Recall@1 / Recall@3 / Recall@5 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| MRR@10 | 1.000 | 1.000 |
| Answer accuracy (keyword match) | 1.000 (24/24) | 1.000 (24/24) |
| Retrieval latency p50 / p95 | 6 ms / 8 ms | 6 ms / 6 ms |
| Generation latency p50 / p95 | 902 ms / 1439 ms | 942 ms / 1455 ms |
| End-to-end latency p50 / p95 | 908 ms / 1446 ms | 948 ms / 1461 ms |
| Mean prompt / completion tokens | 368 / 27 | 368 / 27 |
| Cost (gateway `x-gateway-cost-usd`) | $0.00 | $0.00 |

Per-question answers and ranks for run 1 are in
[docs/baseline_results.md](docs/baseline_results.md).

**How to read these numbers:**
- **The quality numbers are at the ceiling.** Each toy passage covers one topic, and each
  question shares key terms with its passage, so BM25 ranks the right passage first every
  time. This set checks that the pipeline works end to end. It cannot show an improvement
  from reranking or hybrid retrieval. That comparison needs the M4 QA set over real PMC
  articles, where BM25-only is again the named baseline.
- **Latency is almost all generation:** retrieval is under 1% of the end-to-end time.
- **Cost is $0** because the model runs locally and the gateway prices the Ollama backend at
  zero. Token counts are recorded so cost can be computed for a priced backend.
- **Use `127.0.0.1` rather than `localhost` for OpenSearch on Windows.** An earlier run with
  `localhost` measured 48 ms retrieval p50, but OpenSearch itself took about 2.5 ms. The rest
  was Docker Desktop's IPv6 (`::1`) port forwarding. The defaults now use `127.0.0.1`, which
  brings retrieval to 6 ms.

## Milestones

Milestones follow [SHARED_STANDARDS.md](../SHARED_STANDARDS.md). Each one has a definition of done there.

### M1: Scaffold & baseline
- [x] Repo scaffold: `pyproject.toml`, Makefile, `.gitignore`, `.env.example`
- [x] Smoke test passes (`make test`)
- [x] FastAPI app with `/health` and `/ready`; Dockerfile + `docker compose up` (API, OpenSearch, Qdrant)
- [x] GitHub Actions: lint + test + compose smoke test
- [x] Baseline: BM25-only retrieval + single gateway call on a toy corpus (measured; see Evaluation & Results)

### M2: Core functionality
- [x] Gateway client (OpenAI-compatible, configured via `GATEWAY_BASE_URL`): chat + embeddings, token usage and cost from gateway headers
- [x] LangGraph flow: retrieve → rerank → generate with citations → verify, abstaining on weak evidence
- [x] FastAPI `/ask` and `/summarize` endpoints (verified live against the gateway on the toy corpus)

### M3: Data / storage layer
- [x] PMC OA ingestion: PMCID normalization, dedupe, section-aware chunking (500 CC BY/CC0 articles, 8,369 chunks)
- [x] OpenSearch BM25 index and Qdrant dense index (idempotent re-ingest; survives restarts)
- [x] Hybrid retrieval (RRF) + metadata filters (section, topic, PMCID, year) + reranking (MedCPT cross-encoder)

### M4: Evaluation & testing
- [x] QA set: 159 questions (139 answerable from sampled passages + 20 out of scope), dev/test split; LLM-generated, not clinician-labeled
- [x] Retrieval eval: recall@k, NDCG@10, MRR vs the BM25-only baseline (`make eval`)
- [x] Answer eval: accuracy, citation accuracy, abstention; faithfulness reference-labeled on every answered test question (blind to the judges), with one-word LLM judges scored against those labels and every judge/keyword disagreement adjudicated
- [x] Faithfulness target (>90%): 95.3% by reference labels with `qwen2.5:7b-instruct` (CI 88.5-98.2; was 88.6% with `llama3.2`)
- [x] Unit + integration tests (metrics, graph, endpoints, failure paths; OpenSearch/Qdrant integration)

### M5: Observability / monitoring
- [x] OpenTelemetry traces across API → retriever → gateway (one trace across both services, verified in Jaeger)
- [x] Per-query cost and latency dashboard (Prometheus + Grafana, includes gateway metrics) and written alert thresholds

### M6: Containerization & CI/CD
- [x] Dockerfile and `docker compose up` (API, OpenSearch, Qdrant, Prometheus, Grafana, all with healthchecks); `make up-stack` also starts 01-llm-gateway's stack from a sibling checkout
- [x] GitHub Actions: lint + unit tests; compose smoke test (health, readiness, metrics, monitoring, clean 502/503 without a gateway); OpenSearch/Qdrant integration tests; retrieval regression gate (BM25 recall@3 and MRR floors on the toy corpus). The full PMC eval needs a GPU and the gateway, so it runs locally with `make eval`.

### M7: Docs, benchmarks & demo
- [x] README with measured results against the BM25-only baseline
- [x] Evaluation report ([docs/evaluation_report.md](docs/evaluation_report.md))
- [x] Demo: scripted live transcript of every endpoint ([docs/demo.md](docs/demo.md)) plus dashboard and trace screenshots
- [ ] Hosted demo (Hugging Face Spaces) or screen recording: not done; the full system needs a GPU and the gateway

## Project Layout
```
02-healthcare-rag/
├── .github/workflows/ci.yml        # lint, tests, compose smoke, integration tests, retrieval gate
├── src/healthcare_rag/
│   ├── main.py                     # FastAPI: /ask, /summarize, /health, /ready, /metrics
│   ├── rag.py                      # LangGraph flow: retrieve, rerank, gate, generate, verify, repair
│   ├── factory.py                  # builds retriever / reranker / pipeline from settings
│   ├── bm25.py                     # OpenSearch index + BM25 search + filters
│   ├── dense.py                    # Qdrant index + dense search + filters
│   ├── hybrid.py                   # reciprocal rank fusion
│   ├── rerank.py                   # MedCPT cross-encoder
│   ├── gateway.py                  # client for 01-llm-gateway (chat, embeddings, usage, cost)
│   ├── ingest.py                   # PMC OA download, PMCID normalization, chunking
│   ├── indexing.py                 # idempotent writes to OpenSearch and Qdrant
│   ├── observability.py            # Prometheus metrics, OpenTelemetry setup
│   ├── baseline.py                 # M1 BM25 baseline
│   ├── evaluation.py               # toy-corpus baseline eval + CI retrieval gate
│   ├── rag_eval.py                 # PMC evaluation harness and report
│   ├── config.py, types.py
├── deploy/                         # Prometheus config + alert rules, Grafana dashboard
├── docs/                           # evaluation report, demo transcript, screenshots, resume bullets
├── eval/
│   ├── pmc_manifest.json           # PMCIDs, topics, licenses of the corpus
│   ├── qa/questions.json           # 159 evaluation questions (dev/test)
│   ├── qa/judge_audit.json         # manual check of the LLM judge
│   └── toy/                        # M1 toy corpus + questions
├── scripts/                        # QA passage sampler, demo
├── tests/                          # unit tests (fakes) + integration/ (OpenSearch, Qdrant)
├── Dockerfile, docker-compose.yml, Makefile, pyproject.toml, .env.example
└── README.md
```
