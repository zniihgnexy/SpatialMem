#!/bin/bash
# Fetch the public benchmark files that need no licence form.
#
# Usage: setup/download_data.sh [vsi|openeqa|all]     (default: all)
#
#   vsi      VSI-Bench questions and videos (about 5.7 GB download) into
#            $VSI_VIDEO_ROOT/{test.jsonl,scannet,scannetpp,arkitscenes}
#   openeqa  the OpenEQA question file to $OPENEQA_QUESTIONS
#            (its ScanNet room tours are the ones inside VSI-Bench's scannet.zip)
#
# ScanNet itself (needed only for the ScanNet suite) requires a signed Terms of
# Use form and is not downloaded here: see docs/DATA.md.
set -euo pipefail

WHAT=${1:-all}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# resolve locations exactly as the Python code does (.env, relative paths)
SPATIALMEM_EXPORTS=$(cd "$REPO" && python3 -m spatialmem.paths --export) || { echo "cannot resolve paths"; exit 1; }
eval "$SPATIALMEM_EXPORTS"

hf_download() {  # the Hugging Face CLI is `hf` in recent releases, `huggingface-cli` before
  if command -v hf >/dev/null 2>&1; then hf download "$@"; else huggingface-cli download "$@"; fi
}

vsi() {
  local d="$VSI_VIDEO_ROOT"
  mkdir -p "$d"
  hf_download nyu-visionx/VSI-Bench --repo-type dataset --local-dir "$d" \
    --include "test.jsonl" "scannet.zip" "scannetpp.zip" "arkitscenes.zip"
  for z in scannet scannetpp arkitscenes; do
    if [ ! -d "$d/$z" ]; then (cd "$d" && unzip -q "$z.zip"); fi
    echo "[data] $z: $(ls "$d/$z" | wc -l) videos"
  done
  [ "$d/test.jsonl" -ef "$VSI_QUESTIONS" ] || echo "[data] note: VSI_QUESTIONS points at $VSI_QUESTIONS, the file is at $d/test.jsonl"
  echo "[data] questions: $(wc -l < "$d/test.jsonl") (expected 5130)"
}

openeqa() {
  local f="$OPENEQA_QUESTIONS"
  mkdir -p "$(dirname "$f")"
  curl -L --fail --retry 3 -o "$f" \
    https://raw.githubusercontent.com/facebookresearch/open-eqa/main/data/open-eqa-v0.json
  python3 -c "import json,sys; print('[data] OpenEQA questions:', len(json.load(open(sys.argv[1]))), '(expected 1636)')" "$f"
}

case "$WHAT" in
  vsi) vsi ;;
  openeqa) openeqa ;;
  all) vsi; openeqa ;;
  *) echo "usage: $0 [vsi|openeqa|all]"; exit 64 ;;
esac
