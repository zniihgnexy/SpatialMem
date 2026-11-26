#!/bin/bash
# Put the paper's stored predictions where the scoring scripts look for them.
#
# results/ mirrors the layout of the work directory.  This script copies it
# into $SPATIALMEM_WORK_ROOT (default: work/) without overwriting anything you
# have produced yourself, and unpacks the LLM response caches into
# $SPATIALMEM_CACHE.  After it, every scoring and analysis command of
# docs/REPRODUCE.md runs with no GPU, no dataset and no API key.
#
# Usage: setup/restore_paper_results.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPATIALMEM_EXPORTS=$(cd "$REPO" && python3 -m spatialmem.paths --export) || { echo "cannot resolve paths"; exit 1; }
eval "$SPATIALMEM_EXPORTS"
SRC=$REPO/results

copy_new() {  # copy_new <source dir> <target dir>: never overwrite existing files
  mkdir -p "$2"
  (cd "$1" && find . -type f -print0) | while IFS= read -r -d '' f; do
    if [ ! -e "$2/$f" ]; then
      mkdir -p "$(dirname "$2/$f")"
      cp "$1/$f" "$2/$f"
    fi
  done
}

copy_new "$SRC/outputs" "$SPATIALMEM_OUTPUTS"
copy_new "$SRC/openeqa" "$SPATIALMEM_OPENEQA_OUTPUTS"
copy_new "$SRC/suite_results" "$SPATIALMEM_SUITE_RESULTS"
copy_new "$SRC/gt" "$SPATIALMEM_SUITE_GT"
copy_new "$SRC/audit" "$SPATIALMEM_AUDIT"
copy_new "$SRC/cg" "$SPATIALMEM_CG"
[ -e "$SPATIALMEM_SCENE_SELECTION" ] || cp "$SRC/scene_selection.json" "$SPATIALMEM_SCENE_SELECTION"

mkdir -p "$SPATIALMEM_CACHE"
# keep cache entries that already exist (GNU tar and bsdtar spell this differently)
if tar --version 2>/dev/null | grep -q GNU; then KEEP=--skip-old-files; else KEEP=-k; fi
tar -xzf "$SRC/cache/vsi_llm_cache.tar.gz" -C "$SPATIALMEM_CACHE" $KEEP
tar -xzf "$SRC/cache/openeqa_llm_cache.tar.gz" -C "$SPATIALMEM_CACHE" $KEEP

echo "[results] predictions -> $SPATIALMEM_WORK_ROOT"
echo "[results] LLM caches  -> $SPATIALMEM_CACHE ($(find "$SPATIALMEM_CACHE" -type f | wc -l | tr -d ' ') files)"
echo "[results] next: docs/REPRODUCE.md, section 0"
