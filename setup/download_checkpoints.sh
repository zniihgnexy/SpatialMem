#!/bin/bash
# Download the model weights SpatialMem uses.
#
# Usage: setup/download_checkpoints.sh [core|baselines|all]    (default: core)
#
# core:
#   groundingdino_swint_ogc.pth -> checkpoints/            (file download)
#   VGGT-1B, SpatialLM-Llama-1B, DAM-3B, SAM ViT-H, BERT   (Hugging Face cache)
# baselines:
#   LLaVA-Video-7B-Qwen2 + SigLIP tower                    (Hugging Face cache)
#   yolov8x-world.pt, sam_l.pt -> checkpoints/             (ConceptGraphs baseline)
#
# Hugging Face models are also fetched automatically on first use; this script
# just front-loads the downloads (useful before going offline).  Licences of the
# weights are listed in third_party/README.md -- several are non-commercial.
set -euo pipefail

WHAT=${1:-core}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# resolve locations exactly as the Python code does (.env, relative paths)
SPATIALMEM_EXPORTS=$(cd "$REPO" && python3 -m spatialmem.paths --export) || { echo "cannot resolve paths"; exit 1; }
eval "$SPATIALMEM_EXPORTS"
CK=$SPATIALMEM_CHECKPOINTS
mkdir -p "$CK"

get() {  # get <url> <file>
  if [ -s "$CK/$2" ]; then echo "[ckpt] $2 already present"; return; fi
  echo "[ckpt] downloading $2"
  curl -L --fail --retry 3 -o "$CK/$2.part" "$1" && mv "$CK/$2.part" "$CK/$2"
}

hf_download() {  # the Hugging Face CLI is `hf` in recent releases, `huggingface-cli` before
  if command -v hf >/dev/null 2>&1; then hf download "$@"; else huggingface-cli download "$@"; fi
}

cache_model() {  # cache_model <repo_id> [files...]
  echo "[ckpt] caching $1"
  hf_download "$@" > /dev/null
}

core() {
  get https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth groundingdino_swint_ogc.pth
  cache_model manycore-research/SpatialLM-Llama-1B
  cache_model nvidia/DAM-3B
  cache_model facebook/sam-vit-huge
  cache_model bert-base-uncased
  # VGGT weights are loaded through torch.hub from this URL (pipeline/vggt_to_colmap.py)
  python3 - <<'PY'
import torch
torch.hub.load_state_dict_from_url(
    "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt", map_location="cpu")
print("[ckpt] VGGT-1B cached in", torch.hub.get_dir())
PY
}

baselines() {
  cache_model lmms-lab/LLaVA-Video-7B-Qwen2
  cache_model google/siglip-so400m-patch14-384
  get https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-world.pt yolov8x-world.pt
  get https://github.com/ultralytics/assets/releases/download/v8.3.0/sam_l.pt sam_l.pt
}

case "$WHAT" in
  core) core ;;
  baselines) baselines ;;
  all) core; baselines ;;
  *) echo "usage: $0 [core|baselines|all]"; exit 64 ;;
esac
echo "[ckpt] done -> $CK"
