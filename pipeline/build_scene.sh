#!/bin/bash
# Build the SpatialMem memory of one scene from an RGB video.
#
# Usage: build_scene.sh <scene_name> <video_path> [gpu_id] [n_target_frames]
#
#   scene_name        output directory name under $SPATIALMEM_SCENES_ROOT
#   video_path        any video ffmpeg can read; ignored if <scene>/images/
#                     already holds frames (bring your own frames that way)
#   gpu_id            value for CUDA_VISIBLE_DEVICES ("-" keeps the current one)
#   n_target_frames   frames sampled uniformly from the video (default 64)
#
# Stages: [1] frame sampling -> [2] VGGT geometry -> [3] upright metric
# alignment -> [4] SpatialLM layout -> [5] objects and per-view descriptions
# (GroundingDINO -> SAM -> DAM) -> [6] open-vocabulary detection sweep.
# No API calls are made.  Stages 1-5 are timed in build_report.json.
#
# Environment knobs:
#   GEO=noba|ba          geometry mode (default noba = feed-forward VGGT;
#                        ba adds bundle adjustment and falls back to noba)
#   CEILING_HEIGHT=2.5   height prior in metres that fixes the metric scale
#   SWEEP=1|0            run stage 6 (default 1)
#   PY_GEOMETRY, PY_ALIGN, PY_PERCEPTION
#                        interpreter per stage group (default: python); set
#                        them when the stages live in different environments
#                        (see docs/INSTALL.md)
# All paths come from spatialmem/paths.py (.env or environment variables).

SCENE=$1
VIDEO=$2
GPU=${3:--}
N_TARGET=${4:-64}

if [ -z "$SCENE" ] || [ -z "$VIDEO" ]; then
  awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"
  exit 64
fi
[ "${BASH_VERSINFO[0]}" -ge 4 ] || { echo "[build] bash >= 4 is required"; exit 1; }

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPATIALMEM_EXPORTS=$(cd "$REPO" && python3 -m spatialmem.paths --export) || { echo "cannot resolve paths (python3 -m spatialmem.paths failed)"; exit 1; }
eval "$SPATIALMEM_EXPORTS"

PY_GEOMETRY=${PY_GEOMETRY:-python}
PY_ALIGN=${PY_ALIGN:-python}
PY_PERCEPTION=${PY_PERCEPTION:-python}
GEO_MODE=${GEO:-noba}
CEILING_HEIGHT=${CEILING_HEIGHT:-2.5}
SWEEP=${SWEEP:-1}

SD=$SPATIALMEM_SCENES_ROOT/$SCENE
REPORT=$SD/build_report.json

[ "$GPU" != "-" ] && export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export DAM_MODEL_PATH

mkdir -p "$SD"
declare -A T
fail() { echo "{\"scene\":\"$SCENE\",\"status\":\"failed\",\"stage\":\"$1\"}" > "$REPORT"; echo "[build] FAILED at $1"; exit 1; }

[ -d "$SPATIALLM_DIR" ] || fail missing_spatiallm_checkout
[ -f "$GDINO_CKPT" ] || fail missing_gdino_checkpoint

# ---- [1] frame extraction (uniform, ~N_TARGET frames) ----
T[t0]=$(date +%s)
if [ -z "$(ls -A "$SD/images" 2>/dev/null)" ]; then
  mkdir -p "$SD/images"
  DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$VIDEO" </dev/null) || fail frames
  FPS=$(python3 -c "d=float('$DUR'.split()[0]); print(max(0.2, min(4.0, $N_TARGET/d)))") || fail frames
  ffmpeg -nostdin -loglevel error -i "$VIDEO" -vf "fps=$FPS" -q:v 2 "$SD/images/%06d.jpg" </dev/null || fail frames
fi
NFRAMES=$(ls "$SD/images" | wc -l)
T[t1]=$(date +%s)
echo "[build] $SCENE frames=$NFRAMES"

# ---- [2] VGGT -> COLMAP sparse ----
# Default: feed-forward (no BA), used for every quantitative result.  Room-tour
# videos sampled this sparsely have too little cross-frame track support for
# BA; GEO=ba opts into BA with automatic feed-forward fallback.
cd "$REPO/pipeline" || fail cd
if [ "$GEO_MODE" = "ba" ]; then
  $PY_GEOMETRY vggt_to_colmap.py --scene_dir "$SD" --use_ba --no_fine_tracking --max_query_pts 2048 --query_frame_num 6 --sampling_rate 1.0 --folder_name images || GEO_MODE=retry
  if [ "$GEO_MODE" = "retry" ]; then
    echo "[build] BA path failed; falling back to feed-forward (no BA)"
    rm -rf "$SD/sparse"
    GEO_MODE=noba
  fi
fi
ply_points() { grep -a -m1 "element vertex" "$1" 2>/dev/null | awk '{print $3}'; }
if [ "$GEO_MODE" = "noba" ]; then
  NPTS=$(ply_points "$SD/sparse/points.ply"); NPTS=${NPTS:-0}
  # adaptive confidence: low-texture/blurry videos need a laxer depth-conf filter
  for CT in 5.0 2.0 1.2; do
    [ "$NPTS" -ge 60000 ] && break
    rm -rf "$SD/sparse"
    $PY_GEOMETRY vggt_to_colmap.py --scene_dir "$SD" --no_fine_tracking --sampling_rate 1.0 --folder_name images --conf_thres_value $CT || fail vggt
    NPTS=$(ply_points "$SD/sparse/points.ply"); NPTS=${NPTS:-0}
    echo "[build] conf_thres=$CT -> points=$NPTS"
  done
  [ "$NPTS" -ge 5000 ] || fail vggt_too_sparse
fi
export GEO_MODE
T[t2]=$(date +%s)

# ---- [3] upright metric alignment (ceiling-height prior) ----
$PY_ALIGN point_cloud_align.py "$SD/sparse/points.ply" "$SD/${SCENE}_images_aligned.ply" "$SD" --estimated_height "$CEILING_HEIGHT" || fail align
# degenerate-scale guard: reject absurd metric scaling (broken geometry upstream)
SCALE=$(grep -oE "^scale: [0-9.eE+-]+" "$SD/transformation_parameters.txt" 2>/dev/null | tail -1 | awk '{print $2}')
if [ -n "$SCALE" ]; then
  BAD=$(python3 -c "s=float('$SCALE'); print(1 if (s>20 or s<0.05) else 0)")
  [ "$BAD" = "1" ] && fail align_degenerate_scale
fi
T[t3]=$(date +%s)

# ---- [4] SpatialLM layout ----
cd "$SPATIALLM_DIR" || fail cd
$PY_PERCEPTION inference.py --point_cloud "$SD/${SCENE}_images_aligned.ply" --output "$SD/${SCENE}_images_layout.txt" --model_path "$SPATIALLM_MODEL" || fail spatiallm
T[t4]=$(date +%s)

cd "$REPO/pipeline" || fail cd
$PY_GEOMETRY convert_txt.py --sparse_folder "$SD/sparse" || fail convert
$PY_ALIGN inverse_align.py --input_txt "$SD/${SCENE}_images_layout.txt" --output_txt "$SD/${SCENE}_images_layout_inverse.txt" --params_file "$SD/floor_plane_model.txt" || fail inverse
T[t5]=$(date +%s)

# ---- [5] objects + Layer-1 descriptions (GroundingDINO -> SAM -> DAM) ----
$PY_PERCEPTION retrieve_objects.py \
  --config_path "$GDINO_CONFIG" \
  --checkpoint_path "$GDINO_CKPT" \
  --device cuda \
  --image_root_folder "$SD/" \
  --image_path_folder "$SD/images/" \
  --box_treshold 0.35 --text_threshold 0.25 \
  --output_path "$SD/updated_labels.txt" \
  --output_annotated_image_dir "$SD/anno_result_image/" || fail objects
T[t6]=$(date +%s)

# ---- QC + timing report ----
python3 - "$SCENE" "$SD" "$NFRAMES" "${T[t0]}" "${T[t1]}" "${T[t2]}" "${T[t3]}" "${T[t4]}" "${T[t5]}" "${T[t6]}" <<'EOF' || fail report
import json, re, sys, os
scene, sd, nframes = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = [int(x) for x in sys.argv[4:11]]
layout = os.path.join(sd, f"{scene}_images_layout.txt")
counts = {"wall": 0, "door": 0, "window": 0, "bbox": 0}
labels = []
if os.path.isfile(layout):
    for line in open(layout):
        for k in ("wall", "door", "window"):
            if line.startswith(k + "_"):
                counts[k] += 1
        m = re.match(r"bbox_\d+=Bbox\((\w+),", line)
        if m:
            counts["bbox"] += 1
            labels.append(m.group(1))
described = [d[:-9] for d in os.listdir(sd) if d.endswith("_describe")]
report = {
    "scene": scene, "status": "ok", "n_frames": nframes,
    "geo_mode": os.environ.get("GEO_MODE", "ba"),
    "layout_counts": counts, "bbox_labels": labels, "described_objects": described,
    "stage_seconds": {
        "frames": t[1]-t[0], "vggt_ba": t[2]-t[1], "align": t[3]-t[2],
        "spatiallm": t[4]-t[3], "convert_inverse": t[5]-t[4], "objects_dam": t[6]-t[5],
        "total": t[6]-t[0],
    },
}
json.dump(report, open(os.path.join(sd, "build_report.json"), "w"), indent=2)
print("[build] REPORT", json.dumps(report))
EOF

# ---- [6] open-vocabulary detection sweep (object-node layer) ----
if [ "$SWEEP" = "1" ]; then
  $PY_PERCEPTION sweep_scene.py --scene_dir "$SD" || { echo "[build] $SCENE built, but the detection sweep FAILED (re-run pipeline/sweep_scene.py)"; exit 2; }
fi
echo "[build] $SCENE DONE"
