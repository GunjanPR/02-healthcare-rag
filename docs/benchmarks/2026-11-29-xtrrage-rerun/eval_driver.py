"""Run healthcare_rag.rag_eval with its results dir pointed outside eval/results (so local results are untouched).
usage: eval_driver.py <results_dir> <rag_eval args...>"""
import sys
from pathlib import Path
from healthcare_rag import rag_eval
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rag_eval.RESULTS = out
rag_eval.REPORT = out / "evaluation_report.md"
rag_eval.main(sys.argv[2:])
