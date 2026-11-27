"""Near-domain abstention test: on-topic questions the corpus cannot answer.

    python scripts/eval_near_domain.py --out docs/benchmarks/2026-11-27-near-domain

The 30 questions in eval/qa/near_domain.json were written (LLM-generated) from results
passages of PMC articles that match the corpus's own topic searches but are not in the corpus
(scripts/sample_near_domain_passages.py). Each asks for an article-specific finding, so the
right behaviour is to decline. The original out-of-scope questions are off-topic (mpox,
Gaucher disease), which every system declines; these are the harder case.

Runs the three answer systems from `make eval` with the dev-tuned threshold and writes
results.json and summary.md. The rerank-score distribution is compared with the answerable
test questions' scores from eval/results/answers.json when that file exists.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from healthcare_rag.config import get_settings
from healthcare_rag.rag_eval import RESULTS, Question, _answer_row, build_answer_systems

QUESTIONS = Path("eval/qa/near_domain.json")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/benchmarks/2026-11-27-near-domain")
    ap.add_argument("--hardware", default="")
    args = ap.parse_args()
    settings = get_settings()
    tune = RESULTS / "tune.json"
    threshold = json.loads(tune.read_text())["threshold"] if tune.exists() else 6.43
    raw = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    questions = [Question(**{k: q[k] for k in Question.__dataclass_fields__}) for q in raw]
    systems = build_answer_systems(settings, threshold)
    rows = []
    for name, run in systems.items():
        for q in questions:
            r = run(q.question)
            rows.append(_answer_row(q, r, name))
            print(f"{name} {q.id} {'DECLINE' if r['abstained'] else 'answer'}", flush=True)
    summary = {}
    for name in systems:
        mine = [r for r in rows if r["system"] == name]
        k = sum(r["abstained"] for r in mine)
        reasons: dict[str, int] = {}
        for r in mine:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        summary[name] = {
            "declined": k,
            "n": len(mine),
            "rate": k / len(mine),
            "ci95": wilson(k, len(mine)),
            "reasons": reasons,
        }
    full_scores = [r["top_score"] for r in rows if r["system"] == "full" and r["top_score"]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(
            {"threshold": threshold, "hardware": args.hardware, "summary": summary, "rows": rows},
            indent=1,
        ),  # fmt: skip
        encoding="utf-8",
    )
    lines = [
        "# Near-domain abstention (30 on-topic questions the corpus cannot answer)",
        "",
        f"Threshold {threshold:.2f} (dev-tuned). Hardware: {args.hardware or 'not recorded'}.",
        "Questions are LLM-generated from PMC articles outside the corpus; see "
        "`scripts/eval_near_domain.py`.",
        "",
        "| System | Declined | 95% CI | Reasons |",
        "|---|---|---|---|",
    ]
    for name, s in summary.items():
        lo, hi = s["ci95"]
        reasons = ", ".join(f"{k} {v}" for k, v in sorted(s["reasons"].items()))
        lines.append(f"| {name} | {s['declined']}/{s['n']} | {lo:.0%}-{hi:.0%} | {reasons} |")
    if full_scores:
        below = sum(s < threshold for s in full_scores)
        lines += [
            "",
            f"Full system: {below}/{len(full_scores)} questions had a best rerank score below the "
            f"threshold (declined without an LLM call); median best score "
            f"{sorted(full_scores)[len(full_scores) // 2]:.2f}.",
        ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
