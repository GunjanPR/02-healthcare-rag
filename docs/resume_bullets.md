# Proposed resume bullets: Healthcare RAG

Every number below is measured and comes from [evaluation_report.md](evaluation_report.md),
the README or `docs/benchmarks/` (test split; 2026-10-03 for retrieval, 2026-10-19 for the
qwen2.5:7b generator and reference labels; RTX 4050 laptop GPU held to 20 W, re-run on an
RTX 5070 Ti desktop on 2026-11-27). Keep the qualifiers if you shorten a bullet.

## Final bullets (XYZ format)

Written as "accomplished X, as measured by Y, by doing Z", strongest first. Every number was
measured on one desktop, XTRRAGE (AMD Ryzen 7 9800X3D, RTX 5070 Ti 16 GB), with each before and
after run on that same machine (re-runs of 2026-11-27 and 2026-11-29). Older laptop numbers in the
detailed bullets below are kept for history only.

- Improved retrieval **NDCG@10 by 21% (0.601 → 0.729, paired 95% CI +0.067 to +0.195)** and Recall@5 from 0.728 to 0.891 against BM25 on 92 held-out questions, by building hybrid BM25 + dense retrieval with MedCPT reranking in a LangGraph RAG service over 500 PubMed Central articles.
- Showed one-word LLM-as-judge faithfulness scores could not be trusted on their own (**best judge kappa 0.55 against 88 blind reference labels, claim-by-claim 0.38, and a same-family judge caught 0 of 4 unfaithful answers**), by running a judge-calibration study with sentence-level, LLM-generated reference labels.
- Raised held-out answer accuracy **from 82.6% to 85.9%** with a 3B generator, by building a reproducible 159-question evaluation harness (recall@k, MRR, NDCG, citation accuracy, abstention, paired bootstrap CIs) and adding a citation-repair turn found through dev-split error analysis.
- Served cited answers at **0.57 s p50 / 0.86 s p95 end to end at $0 per query**, by routing all inference through a self-built gateway and tracing each request across both services with OpenTelemetry, Jaeger, Prometheus and Grafana.

## Detailed bullets and sources


## Recommended bullets (pick 2–3)

- Built a citation-grounded medical RAG service over 500 PubMed Central articles
  (FastAPI, LangGraph, OpenSearch, Qdrant). Hybrid BM25 + dense retrieval with MedCPT
  reranking improved NDCG@10 by 24% (0.592 → 0.734, paired 95% CI +0.08 to +0.21) and
  Recall@5 from 0.717 to 0.891 against BM25 on 92 held-out questions.
- Built a reproducible evaluation harness (`make eval`) for a 159-question dev/test set with
  two baselines, including a control that differs from the full system only in retrieval.
  It reports recall@k, MRR, NDCG@10, citation accuracy and abstention with paired bootstrap
  CIs. Dev-split error analysis added a citation-repair step that lifted test accuracy from
  81.5% to 87.0%.
- Showed that one-word LLM-as-judge faithfulness scores could not be trusted on their own:
  against 88 blind reference labels the best judge reached kappa 0.58 (a 20-item audit had
  suggested 0.83), a claim-by-claim prompt did worse (0.31), and a judge from the generator's
  own model family caught 0 of 4 unfaithful answers. *(docs/benchmarks/2026-10-19-faithfulness)*
- Chose a 7B generator on the dev split after prompt, citation-relabeling and 3B-model
  variants failed there: 95.3% of answers faithful to the passages (CI 88.5-98.2), up from
  88.6% with the 3B model (not significant at n = 85, McNemar p = 0.39), at +1.5 s p50 on a
  20 W GPU. *(docs/benchmarks/2026-10-19-generator)*
- Routed all inference through a self-built LLM gateway and instrumented the service with
  Prometheus/Grafana and OpenTelemetry. One Jaeger trace spans the RAG API and the gateway.
  End-to-end p50 / p95 latency is 0.57 s / 0.86 s on an RTX 5070 Ti desktop at $0 per query.

## Shorter variants

- Medical RAG over PubMed Central: +24% NDCG@10 vs BM25 (CI +0.08 to +0.21, 92 held-out
  questions); 88.0% answer accuracy vs 82.6% for BM25 through the same pipeline.
- Hybrid retrieval + MedCPT reranking: Recall@5 0.717 → 0.891 vs BM25 on 92 held-out
  biomedical questions.

## Caveats to keep in mind (be ready to discuss)

- **The significant result is retrieval.** Answer accuracy is 88.0% vs 82.6% for the fair
  control (`bm25_rag`: same pipeline, BM25 top 5), +5.4 points with 95% CI −3.3 to +15.2, so
  not significant at N = 92. Against the simpler M1 baseline (77.2%) the CI is +0.0 to +20.7.
  Quote the fair control if asked "compared to what?".
- **Who made the labels.** The questions, reference keywords and faithfulness reference
  labels were LLM-generated, not written by clinicians. The reference labels were produced
  sentence by sentence and blind to the automatic judges; they are not human labels. Don't
  call them "hand labels".
- 95.3% faithfulness has a 95% CI of 88.5-98.2, so the 90% target is met on the point
  estimate only.
- Adjudicated accuracy is 84.8% (full) vs 77.2% (M1). The 88.0% is keyword-graded; keywords
  overstate the full system by 3-4 points.
- Out-of-scope: 14/14 declined, but both baselines also declined 14/14, so this set does not
  separate the systems. The threshold was tuned on 6 dev questions.
- Near-domain unanswerable set (30 LLM-written questions from PMC articles outside the corpus):
  full 29/30 declined, `bm25_rag` 30/30, M1 28/30. Same conclusion; the gate's benefit is that
  22/30 were declined without an LLM call.
- PubMedQA: 61.8% for both the full system and the baseline (no gain; retrieval was not the
  bottleneck there, the oracle scores 61.4%). Don't cite it as an improvement.
- Latency was measured on one consumer GPU with requests run one at a time. It is not a
  throughput benchmark.
