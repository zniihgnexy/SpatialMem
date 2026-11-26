#!/bin/bash
# SpatialMem-RGBD: matched-input memory of one ScanNet-suite scene.
#
# Variant of pipeline/build_scene.sh that, instead of the RGB-only front end
# (VGGT geometry -> floor alignment -> sparse-correspondence lifting), consumes
# the same privileged inputs as the ConceptGraphs baseline -- official ScanNet
# posed RGB-D, GT intrinsics, GT axis-align matrix.  The memory is therefore
# native to the ScanNet GT frame and needs no registration at scoring time.
#
# Usage: build_scene_rgbd.sh <scene> [gpu_id] [voxel]
# Output: $SPATIALMEM_RGBD_SCENES_ROOT/<scene>/
#           <scene>_images_aligned.ply     fused GT-frame cloud
#           <scene>_images_layout.txt      SpatialLM layout (metric)
#           <scene>_sweep_objects.json     GT-depth detection sweep (v2-rgbd)
#           transformation_parameters.txt  identity stub
#           fuse_report.json / build_report.json
# PY_PERCEPTION selects the interpreter (default: python).
set -o pipefail

SCENE=$1
GPU=${2:--}
VOXEL=$3
[ -z "$SCENE" ] && { awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 64; }

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SPATIALMEM_EXPORTS=$(cd "$REPO" && python3 -m spatialmem.paths --export) || { echo "cannot resolve paths (python3 -m spatialmem.paths failed)"; exit 1; }
eval "$SPATIALMEM_EXPORTS"
RGBD=$REPO/benchmarks/scannet_suite/rgbd
SD=$SPATIALMEM_RGBD_SCENES_ROOT/$SCENE
PY=${PY_PERCEPTION:-python}
REPORT=$SD/build_report.json

[ "$GPU" != "-" ] && export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

mkdir -p "$SD"
fail() { echo "{\"scene\":\"$SCENE\",\"status\":\"failed\",\"stage\":\"$1\"}" > "$REPORT"; echo "[rgbd] $SCENE FAILED at $1"; exit 1; }

# ---- [1] fuse posed RGB-D into the GT frame (CPU) ----
T0=$(date +%s)
VOXEL_ARG=""
[ -n "$VOXEL" ] && VOXEL_ARG="--voxel $VOXEL"
if [ ! -s "$SD/${SCENE}_images_aligned.ply" ]; then
  $PY "$RGBD/fuse_scene.py" --scene "$SCENE" --out_dir "$SD" $VOXEL_ARG || fail fuse
fi
T1=$(date +%s)

# ---- [2] SpatialLM layout (GPU) ----
cd "$SPATIALLM_DIR" || fail cd
if [ ! -s "$SD/${SCENE}_images_layout.txt" ]; then
  $PY inference.py --point_cloud "$SD/${SCENE}_images_aligned.ply" \
      --output "$SD/${SCENE}_images_layout.txt" \
      --model_path "$SPATIALLM_MODEL" || fail spatiallm
fi
grep -q "^wall_" "$SD/${SCENE}_images_layout.txt" || fail spatiallm_no_wall
grep -q "^bbox_" "$SD/${SCENE}_images_layout.txt" || fail spatiallm_no_bbox
T2=$(date +%s)

# ---- [3] detection sweep with GT-depth lifting (GPU) ----
cd "$RGBD" || fail cd
if [ ! -s "$SD/${SCENE}_sweep_objects.json" ]; then
  $PY sweep_rgbd.py --scene_dir "$SD" || fail sweep
fi
T3=$(date +%s)

python3 - "$SCENE" "$SD" "$T0" "$T1" "$T2" "$T3" <<'PYEOF' || fail report
import json, os, re, sys
scene, sd = sys.argv[1], sys.argv[2]
t0, t1, t2, t3 = (int(x) for x in sys.argv[3:7])
counts = {"wall": 0, "door": 0, "window": 0, "bbox": 0}
labels = []
layout = os.path.join(sd, f"{scene}_images_layout.txt")
for line in open(layout):
    for k in ("wall", "door", "window"):
        if line.startswith(k + "_"):
            counts[k] += 1
    m = re.match(r"bbox_\d+=Bbox\(([^,]+),", line)
    if m:
        counts["bbox"] += 1
        labels.append(m.group(1))
fuse = json.load(open(os.path.join(sd, "fuse_report.json")))
sweep = json.load(open(os.path.join(sd, f"{scene}_sweep_objects.json")))
report = {
    "scene": scene, "status": "ok", "variant": "spatialmem-rgbd",
    "n_frames_used": fuse["n_frames_used"], "voxel_m": fuse["voxel_m"],
    "n_points": fuse["n_points"], "floor": fuse["floor"],
    "layout_counts": counts, "bbox_labels": labels,
    "n_sweep_objects": len(sweep["objects"]),
    "stage_seconds": {"fuse": t1 - t0, "spatiallm": t2 - t1,
                      "sweep": t3 - t2, "total": t3 - t0},
}
json.dump(report, open(os.path.join(sd, "build_report.json"), "w"), indent=2)
print("[rgbd] REPORT", json.dumps(report))
PYEOF
echo "[rgbd] $SCENE DONE"
