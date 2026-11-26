#!/bin/bash
# Map one ScanNet scene with the ConceptGraphs baseline, then answer the suite
# episodes from that map.
#
# Usage: run_scene.sh <scene> <gpu> [stride]
#
# stride subsamples the posed frames.  3 is the setting used for the paper
# (about one frame per second of trajectory, at most ~8.5 min per scene); it
# was chosen over 10 because it is the stronger baseline (SR_obj 0.24 -> 0.37,
# relation accuracy 0.59 -> 0.63 on scene0207_02).
# PY_CG selects the interpreter (default: python); see docs/INSTALL.md.
set -uo pipefail
SCENE=$1
GPU=$2
STRIDE=${3:-3}

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SPATIALMEM_EXPORTS=$(cd "$REPO" && python3 -m spatialmem.paths --export) || { echo "cannot resolve paths (python3 -m spatialmem.paths failed)"; exit 1; }
eval "$SPATIALMEM_EXPORTS"
PY=${PY_CG:-python}
CGDIR=$REPO/benchmarks/scannet_suite/conceptgraphs
LOGDIR=$SPATIALMEM_CG/logs
mkdir -p "$LOGDIR"

echo "[run_scene] $SCENE on GPU $GPU stride $STRIDE"
CUDA_VISIBLE_DEVICES=$GPU $PY "$CGDIR/run_cg_scannet.py" --scene "$SCENE" --stride "$STRIDE" \
  2>&1 | tee "$LOGDIR/${SCENE}_map.log"
MAP_RC=${PIPESTATUS[0]}
if [ "$MAP_RC" -ne 0 ]; then
  echo "[run_scene] mapping FAILED for $SCENE (rc=$MAP_RC)"
  exit "$MAP_RC"
fi

CUDA_VISIBLE_DEVICES=$GPU $PY "$CGDIR/answer_from_cg.py" --scene "$SCENE" --device cuda \
  2>&1 | tee "$LOGDIR/${SCENE}_answer.log"
exit "${PIPESTATUS[0]}"
