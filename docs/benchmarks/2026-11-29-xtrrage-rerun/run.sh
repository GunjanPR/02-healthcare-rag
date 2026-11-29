set -x
cd "/c/Users/gunja/Desktop/Express/Live Projects/02-healthcare-rag"
PY=.venv/Scripts/python.exe
D=$SCRATCH/eval_driver.py
HW="XTRRAGE desktop: Ryzen 7 9800X3D, RTX 5070 Ti 16 GB, mains power, Windows 11"
export PYTHONIOENCODING=utf-8
date
# llama3.2, v2 (one citation-repair turn) = make eval
CHAT_MODEL=llama3.2 CITATION_REPAIRS=1 $PY $D $SCRATCH/llama_v2 all --hardware "$HW"
date
# llama3.2, v1 (no repair: uncited answers discarded); same retrieval + threshold
mkdir -p $SCRATCH/llama_v1; cp $SCRATCH/llama_v2/tune.json $SCRATCH/llama_v2/retrieval.json $SCRATCH/llama_v1/
CHAT_MODEL=llama3.2 CITATION_REPAIRS=0 $PY $D $SCRATCH/llama_v1 answers
cp $SCRATCH/llama_v1/answers.json $SCRATCH/llama_v2/answers_v1.json
CHAT_MODEL=llama3.2 $PY $D $SCRATCH/llama_v2 report --hardware "$HW"
date
for v in 2 1; do mkdir -p $SCRATCH/qwen_v$v; cp $SCRATCH/llama_v2/tune.json $SCRATCH/llama_v2/retrieval.json $SCRATCH/qwen_v$v/
 CHAT_MODEL=qwen2.5:7b-instruct CITATION_REPAIRS=$((v-1)) $PY $D $SCRATCH/qwen_v$v answers; done
cp $SCRATCH/qwen_v1/answers.json $SCRATCH/qwen_v2/answers_v1.json
CHAT_MODEL=qwen2.5:7b-instruct $PY $D $SCRATCH/qwen_v2 report --hardware "$HW"
date
# judge calibration (02c): same answers as 2026-10-19, same judges
F=docs/benchmarks/2026-10-19-faithfulness/answers_llama32_2026-10-03.json
for sc in judge claims judge_q; do
 $PY -m healthcare_rag.judge faithfulness $F --split test --systems full --scorer $sc --out $SCRATCH/labels_check_$sc.json
 $PY -m healthcare_rag.judge labels $SCRATCH/labels_check_$sc.json > $SCRATCH/labels_agree_$sc.json
done
G=docs/benchmarks/2026-10-19-generator/answers_qwen7b.json
$PY -m healthcare_rag.judge faithfulness $G --split test --systems full --scorer judge --out $SCRATCH/labels_check_samefamily.json
$PY -m healthcare_rag.judge labels $SCRATCH/labels_check_samefamily.json --labels eval/qa/faithfulness_labels_test_qwen7b.json > $SCRATCH/labels_agree_samefamily.json
date
echo DONE
