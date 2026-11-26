#!/bin/bash
# CPU-only checks: path configuration, the vendored VSI-Bench scorer, and the
# geometry / answering logic of the memory.  No data, GPU or API key needed.
set -euo pipefail   # a failing test must fail the script, even through the pipes below
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
$PY tests/test_paths.py
$PY benchmarks/vsi_bench/test_metrics.py | tail -1
$PY benchmarks/vsi_bench/test_answer_from_memory.py | tail -1
echo "all CPU tests passed"
