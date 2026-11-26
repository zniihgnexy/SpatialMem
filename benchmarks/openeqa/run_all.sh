#!/bin/bash
# OpenEQA (episodic-memory task, ScanNet split): every row of the paper's table.
#
# CPU + API only; needs the scene memories (pipeline/build_scene.sh) and
# OPENROUTER_API_KEY.  Every step is resumable and served from the disk cache
# on re-runs.  Usage: run_all.sh [answering_model]
set -u
cd "$(dirname "$0")"
PY=${PY_EVAL:-python}
M=${1:-openai/gpt-4o}
JUDGE=openai/gpt-4o
OUT=$(cd ../.. && python3 -c "from spatialmem import paths; print(paths.OPENEQA_OUTPUTS)") || { echo "cannot resolve paths"; exit 1; }

# --- language-prior control: no memory, no frames ---
$PY answer_openeqa.py --blind --model $M --out "$OUT/openeqa_blind_gpt4o.jsonl"

# --- memory serialised to text, and its ablations ---
$PY answer_openeqa.py --model $M --out "$OUT/openeqa_ours_full.jsonl"
$PY answer_openeqa.py --model $M --no-sweep --out "$OUT/openeqa_ours_nosweep.jsonl"
$PY answer_openeqa.py --model $M --layer none --variant full_nodesc --out "$OUT/openeqa_ours_nodesc.jsonl"
$PY answer_openeqa.py --model $M --layer layer1 --variant full_layer1 --out "$OUT/openeqa_ours_layer1.jsonl"

# --- memory as evidence-frame retrieval vs uniform sampling, equal frame budget ---
for K in 2 4 8; do
  $PY answer_openeqa.py --model $M --evidence $K --no-text \
    --out "$OUT/openeqa_ours_evidence_k${K}_notext.jsonl"
  $PY run_baselines_openeqa.py --model $M --frames $K \
    --out "$OUT/openeqa_frames_gpt4o_k${K}.jsonl"
done
$PY answer_openeqa.py --model $M --evidence 8 --out "$OUT/openeqa_ours_evidence_k8.jsonl"

# --- frame baselines at K=50 of the frames the memory was built from ---
$PY run_baselines_openeqa.py --model openai/gpt-4o --frames 50 --out "$OUT/openeqa_frames_gpt4o_k50.jsonl"
$PY run_baselines_openeqa.py --model google/gemini-2.5-flash --frames 50 --out "$OUT/openeqa_frames_gemini25flash_k50.jsonl"
$PY run_baselines_openeqa.py --model qwen/qwen2.5-vl-72b-instruct --frames 50 --out "$OUT/openeqa_frames_qwen72b_k50.jsonl"

# --- LLM-Match judging (writes <file>.marks.jsonl and <file>.score.json) ---
for f in "$OUT"/openeqa_*.jsonl; do
  case "$f" in *.marks.jsonl) continue ;; esac
  $PY score_llm_match.py "$f" --judge $JUDGE
done
echo "OPENEQA DONE $(date)"
