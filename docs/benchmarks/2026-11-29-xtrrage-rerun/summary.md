# XTRRAGE re-run, 2026-11-29 (local date 2026-11-28)

Every number here was measured on this desktop in one session. Before and after use the same
code, corpus, retrieval and abstention threshold.

* **Hardware:** XTRRAGE, AMD Ryzen 7 9800X3D, 31 GB RAM, RTX 5070 Ti 16 GB (driver 621.40), Windows 11 Home, mains power.
* **Software:** commit `d9ffd0c` (main). Ollama **0.40.19**. The LLM gateway (project 01, main `0d28c88`) runs on the host at `127.0.0.1:8000` with
  `RATE_LIMIT_RPM=0 SEMANTIC_CACHE_ENABLED=false`. OpenSearch 2.17.1, Qdrant 1.19.1 and Redis 8 run in Docker Desktop.
  The reranker is `ncbi/MedCPT-Cross-Encoder` on CUDA.
* **Command:** [`run.sh`](run.sh). This is `make eval` (`python -m healthcare_rag.rag_eval all`) run through
  [`eval_driver.py`](eval_driver.py), which only redirects `eval/results/` and `docs/evaluation_report.md` to a
  scratch folder so the local results stay untouched.
  * v2 = `CITATION_REPAIRS=1` (one follow-up turn asking for citations), the default.
  * v1 = `CITATION_REPAIRS=0` (uncited answers are discarded).
  * Both use the same `retrieval.json` and `tune.json` (dev-tuned threshold 6.43), with
    `CHAT_MODEL=llama3.2` (as originally), and again with `qwen2.5:7b-instruct`.
  * Judges: `python -m healthcare_rag.judge faithfulness <answers> --split test --systems full --scorer {judge,claims,judge_q}`,
    then `python -m healthcare_rag.judge labels` against the unchanged reference labels.
* Wall time: llama v2 `make eval` 5.5 min, llama v1 answers 4 min, qwen v2 + v1 12 min, judges 3 min.

## a. Citation-repair step (test split, full system, 92 answerable questions)

| Generator | Original (laptop, RTX 4050 @ 20 W) v1 → v2 | XTRRAGE v1 (no repair) | XTRRAGE v2 (repair turn) |
|---|---|---|---|
| **llama3.2 (3B)** keyword accuracy | 81.5% → 87.0% | **82.6%** | **85.9%** (+3.3 pts) |
| llama3.2, answered rate | - | 91.3% | 95.7% |
| llama3.2, full-system answers discarded as uncited | - | 4 of 106 | 0 |
| qwen2.5:7b-instruct keyword accuracy | - | 88.0% | 88.0% (no change: qwen never left an answer uncited) |

The direction reproduces, but the gain is smaller here: +3.3 points instead of +5.5. Here llama3.2
left 4 full-system test answers uncited, and the repair turn recovered all 4. Accuracy is not
bit-identical to the laptop because Ollama 0.40.19 on a different GPU produces slightly different
llama3.2 tokens at temperature 0 (laptop v2: 87.0%, here 85.9%). Other llama v2 numbers: M1
baseline 76.1%, cites the source chunk 63.6%, p50 413 ms. Full minus M1: +9.8 pts (CI +0.0 to +19.6).

## b. Retrieval (test, N = 92)

| System | NDCG@10 | Recall@5 |
|---|---|---|
| BM25 (before) | 0.601 | 0.728 |
| Hybrid + MedCPT rerank@20 (after) | **0.729** | **0.891** |

NDCG@10 difference: +0.128 (95% paired bootstrap CI +0.067 to +0.195). The 2026-11-27 run on
this PC ([report](../2026-11-27-xtrrage/evaluation_report.md)) had 0.595 → 0.732 and Recall@5
0.717 → 0.891. The small BM25 difference comes from OpenSearch scoring after a container restart.
Laptop original: 0.592 → 0.734.

## c. Judge calibration against the reference labels (unchanged)

These re-score the same answers as [2026-10-19-faithfulness](../2026-10-19-faithfulness/README.md),
with the same judge prompts and model (`qwen2.5:7b-instruct`, through the gateway).

| Judge | Labels | Original kappa (laptop) | **XTRRAGE kappa** | Agreement | Faithful matched | Unfaithful caught |
|---|---|---|---|---|---|---|
| One-word verdict (default) | 88 llama3.2 answers | 0.58 | **0.55** | 89.8% | 72/78 | 7/10 |
| Also given the question (`judge_q`) | 88 | 0.45 | **0.45** | 87.5% | 71/78 | 6/10 |
| Claim by claim (`claims`) | 88 | 0.31 | **0.38** | 86.4% | 71/78 | 5/10 |
| Same family: qwen judging qwen answers | 85 qwen2.5:7b answers | −0.05, 0/4 caught | **−0.05** | 90.6% | 77/81 | **0/4** |

The conclusions hold. The one-word judge is still the best (kappa 0.55 vs 0.58 originally), and
claim-by-claim is still worse. The same-family judge still catches none of the 4 unfaithful qwen
answers. The kappas move by a few hundredths because the judge's verdicts on borderline answers
differ between Ollama 0.35.0 / RTX 4050 and 0.40.19 / RTX 5070 Ti.
The gemma3:4b judge was not re-run: the model isn't installed on this PC.

Files: `evaluation_report_{llama32,qwen7b}.md` (v2 report with the v1 line), `answers_{llama,qwen}_v{1,2}.json`,
`retrieval.json`, `tune.json`, `labels_check_*.json` (judge verdicts), `labels_agree_*.json` (agreement output).
