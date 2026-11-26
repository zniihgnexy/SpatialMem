#!/bin/bash
# Fusion-voxel ablation for the SpatialLM layout stage (2 / 3 / 5 cm).
#
# SpatialLM was trained on sparser reconstructions than a dense RGB-D fusion, so
# the fused-cloud density is a real risk for the layout stage.  This sweeps the
# fusion voxel on the scenes with the weakest production layouts and reports
# wall/bbox counts plus the GT-frame gate (GT centres within 0.3 m of a layout
# bbox centre), so the choice is evidence-based rather than assumed.
#
# Usage: ablate_voxel.sh <gpu_id> [scene ...]
set -o pipefail
GPU=$1; shift
SCENES=${@:-"scene0580_01 scene0426_00 scene0231_00"}

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SPATIALMEM_EXPORTS=$(cd "$REPO" && python3 -m spatialmem.paths --export) || { echo "cannot resolve paths (python3 -m spatialmem.paths failed)"; exit 1; }
eval "$SPATIALMEM_EXPORTS"
RGBD=$REPO/benchmarks/scannet_suite/rgbd
ROOT=$(dirname "$SPATIALMEM_RGBD_SCENES_ROOT")/voxel_ablation
PY=${PY_PERCEPTION:-python}
export CUDA_VISIBLE_DEVICES=$GPU

for SCENE in $SCENES; do
  for V in 0.02 0.03 0.05; do
    SD=$ROOT/${SCENE}_v${V}
    mkdir -p "$SD"
    [ -s "$SD/${SCENE}_images_aligned.ply" ] || \
      $PY "$RGBD/fuse_scene.py" --scene "$SCENE" --out_dir "$SD" \
          --voxel "$V" --max_points 100000000 || continue
    if [ ! -s "$SD/${SCENE}_images_layout.txt" ]; then
      (cd "$SPATIALLM_DIR" && $PY inference.py \
         --point_cloud "$SD/${SCENE}_images_aligned.ply" \
         --output "$SD/${SCENE}_images_layout.txt" \
         --model_path "$SPATIALLM_MODEL") || continue
    fi
    echo "[ablate] $SCENE voxel=$V done"
  done
done

cd "$REPO" && $PY - "$ROOT" $SCENES <<'PYEOF'
import json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from spatialmem import paths
from spatialmem import spatial_memory as sm
GT = json.load(open(paths.SCANNET_GT_BOXES))
root, scenes = sys.argv[1], sys.argv[2:]
print("%-13s %5s %8s %5s %5s %5s %5s | %s"
      % ("scene", "voxel", "pts", "wall", "door", "wind", "bbox",
         "GT centres within 0.3 m of a layout bbox"))
rows = []
for scene in scenes:
    gt = np.asarray(GT.get("scannet/" + scene, []), float)
    for v in ("0.02", "0.03", "0.05"):
        sd = os.path.join(root, f"{scene}_v{v}")
        lay_p = os.path.join(sd, f"{scene}_images_layout.txt")
        rep_p = os.path.join(sd, "fuse_report.json")
        if not (os.path.isfile(lay_p) and os.path.isfile(rep_p)):
            print("%-13s %5s   MISSING" % (scene, v))
            continue
        lay = sm.parse_layout(lay_p)
        npts = json.load(open(rep_p))["n_points"]
        hits = 0
        if lay.boxes and len(gt):
            ours = np.array([[b.cx, b.cy, b.cz] for b in lay.boxes])
            d = np.linalg.norm(gt[:, None, :3] - ours[None, :, :], axis=2)
            hits = int((d.min(1) <= 0.3).sum())
        print("%-13s %5s %8d %5d %5d %5d %5d | %d/%d"
              % (scene, v, npts, len(lay.walls), len(lay.doors),
                 len(lay.windows), len(lay.boxes), hits, len(gt)))
        rows.append({"scene": scene, "voxel_m": float(v), "n_points": npts,
                     "n_walls": len(lay.walls), "n_doors": len(lay.doors),
                     "n_windows": len(lay.windows), "n_bboxes": len(lay.boxes),
                     "n_gt_matched_0p3m": hits, "n_gt": int(len(gt))})
json.dump(rows, open(os.path.join(root, "ablation.json"), "w"), indent=1)
print("->", os.path.join(root, "ablation.json"))
PYEOF
