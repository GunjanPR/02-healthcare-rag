# Near-domain abstention (30 on-topic questions the corpus cannot answer)

Threshold 6.43 (dev-tuned). Hardware: RTX 5070 Ti desktop.
Questions are LLM-generated from PMC articles outside the corpus; see `scripts/eval_near_domain.py`.

| System | Declined | 95% CI | Reasons |
|---|---|---|---|
| m1_baseline | 28/30 | 79%-98% | answered 2, refusal_text 28 |
| bm25_rag | 30/30 | 89%-100% | model_insufficient 30 |
| full | 29/30 | 83%-99% | answered 1, low_score 22, model_insufficient 7 |

Full system: 22/30 questions had a best rerank score below the threshold (declined without an LLM call); median best score 2.15.
