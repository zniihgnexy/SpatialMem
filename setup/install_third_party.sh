#!/bin/bash
# Fetch the third-party repositories SpatialMem builds on.
#
# They are git submodules of this repository, pinned to the revisions used for
# the paper, so on GitHub each folder under third_party/ links to its upstream
# project.  This script initialises just the group you need (cloning all of
# them with --recurse-submodules also works, it only downloads more).
#
# Usage: setup/install_third_party.sh [core|baselines|backends|all]   (default: core)
#
#   core       vggt, SpatialLM, GroundingDINO, describe_anything
#              -> everything pipeline/build_scene.sh needs
#   baselines  LLaVA-NeXT (VSI-Bench frame baseline) and 3D-Mem (the
#              ConceptGraphs mapping code used by the ScanNet-suite baseline)
#   backends   SLAM3R and StreamVGGT, the alternative geometry back-ends the
#              paper mentions (reference only: the pipeline here drives VGGT)
#
# The script only fetches code.  Installing each repository into your
# environment is described in docs/INSTALL.md, because the right command
# depends on your CUDA toolchain.
set -euo pipefail

WHAT=${1:-core}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# resolve locations exactly as the Python code does (.env, relative paths)
SPATIALMEM_EXPORTS=$(cd "$REPO" && python3 -m spatialmem.paths --export) || { echo "cannot resolve paths"; exit 1; }
eval "$SPATIALMEM_EXPORTS"
TP=$SPATIALMEM_THIRD_PARTY

# name | url | revision   (the same pins as the submodules; used for the fallback)
CORE=(
  "vggt|https://github.com/facebookresearch/vggt.git|cd02675241e8b6c8c7f09f211fbc33c88580da7a"
  "SpatialLM|https://github.com/manycore-research/SpatialLM.git|02d7e6e11db127483117440440805356c86bb222"
  "GroundingDINO|https://github.com/IDEA-Research/GroundingDINO.git|856dde20aee659246248e20734ef9ba5214f5e44"
  "describe_anything|https://github.com/NVlabs/describe-anything.git|153ad3d33c29324e9197f565547c6bc8500da02d"
)
BASELINES=(
  "LLaVA-NeXT|https://github.com/LLaVA-VL/LLaVA-NeXT.git|48890b0cb5da882ab584689244e74802ddbd4f75"
  "3D-Mem|https://github.com/UMass-Embodied-AGI/3D-Mem.git|f445e0828a2c5d5845ccdbd0992fc5eed871d19a"
)
BACKENDS=(
  "SLAM3R|https://github.com/PKU-VCL-3DV/SLAM3R.git|3831478e15b83509f3f317abc1d4f7bd3cc21e2d"
  "StreamVGGT|https://github.com/wzzheng/StreamVGGT.git|8e2aa901ceda4e828b2978516d7e6318a9157c0b"
)

# Submodules apply when this is a git checkout using the default location;
# a source archive or a custom SPATIALMEM_THIRD_PARTY falls back to cloning.
USE_SUBMODULES=0
if [ "$TP" = "$REPO/third_party" ] && [ -f "$REPO/.gitmodules" ] \
   && git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
  USE_SUBMODULES=1
fi

fetch() {
  local name=$1 url=$2 rev=$3 dir="$TP/$1"
  if [ "$USE_SUBMODULES" = "1" ]; then
    git -C "$REPO" submodule update --init --depth 1 "third_party/$name"
  else
    mkdir -p "$TP"
    if [ ! -d "$dir/.git" ]; then
      echo "[third_party] cloning $name"
      git clone --quiet "$url" "$dir"
    fi
    git -C "$dir" fetch --quiet origin "$rev" 2>/dev/null || true
    git -C "$dir" checkout --quiet "$rev"
  fi
  echo "[third_party] $name @ $(git -C "$dir" rev-parse --short HEAD)"
}

install_group() {
  local entry name url rev
  for entry in "$@"; do
    IFS='|' read -r name url rev <<< "$entry"
    fetch "$name" "$url" "$rev"
  done
}

case "$WHAT" in
  core) install_group "${CORE[@]}" ;;
  baselines) install_group "${BASELINES[@]}" ;;
  backends) install_group "${BACKENDS[@]}" ;;
  all) install_group "${CORE[@]}" "${BASELINES[@]}" "${BACKENDS[@]}" ;;
  *) echo "usage: $0 [core|baselines|backends|all]"; exit 64 ;;
esac

echo "[third_party] done -> $TP   (next: docs/INSTALL.md, section 3)"
