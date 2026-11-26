#!/usr/bin/env python3
"""ConceptGraphs baseline mapping on ScanNet posed RGB-D.

Drives the vendored ConceptGraphs library (3D-Mem/src/conceptgraph, the same
code path 3D-Mem uses for its scene graphs) with a thin ScanNet loader:

  per frame:  YOLO-World (scannet200 vocab) -> SAM (box prompts) -> CLIP crops
  fusion:     depth + GT pose unprojection -> per-detection pcd/bbox ->
              spatial('overlap') + visual CLIP similarity -> match & merge
              (official CG association), periodic denoise/merge,
              final denoise/filter(min_detections)/merge.

Privileged inputs vs our system: GT depth, GT camera poses, GT intrinsics,
GT axis-align matrix. Output object map is in the axis-aligned metric frame
(floor at z~0), matching the GT episode convention.

Outputs: <out_dir>/<scene>_objects.json, <scene>_clip.npz, <scene>_meta.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import os
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, paths.THREED_MEM_DIR)  # vendored conceptgraph

import faiss  # noqa: E402

# faiss ships its own OpenMP runtime while torch bundles another. Two OpenMP
# runtimes in one process, with many threads each, intermittently deadlock
# inside faiss `IndexFlat.search`. The per-object point clouds here are tiny,
# so single-threaded faiss is just as fast and avoids the hang.
faiss.omp_set_num_threads(1)

import numpy as np
import torch
import cv2
from PIL import Image
import supervision as sv
import open_clip
from ultralytics import YOLOWorld, SAM

from src.conceptgraph.slam.slam_classes import MapObjectDict, DetectionDict, to_tensor
from src.conceptgraph.slam.utils import (
    filter_gobs,
    resize_gobs,
    detections_to_obj_pcd_and_bbox,
    init_process_pcd,
    get_bounding_box,
    denoise_objects,
    filter_objects,
    merge_objects,
    merge_obj2_into_obj1,
)
from src.conceptgraph.slam.mapping import (
    compute_spatial_similarities,
    compute_visual_similarities,
    aggregate_similarities,
    match_detections_to_objects,
)
from src.conceptgraph.utils.ious import mask_subtract_contained
from src.conceptgraph.utils.general_utils import filter_detections
from src.conceptgraph.utils.model_utils import compute_clip_features_batched

torch.set_grad_enabled(False)

# ConceptGraphs mapping config.  Detection/2D-filter/postprocess values follow
# the OFFICIAL repo (concept-graphs/conceptgraph/hydra_configs/base_mapping.yaml
# + streamlined detection at conf=0.1); association values (spatial 'overlap' +
# sim_sum @ 1.2, voxel 0.01, dbscan eps 0.1) follow the vendored newer CG
# library that this driver runs (same values 3D-Mem validated).  Deviations:
#  - bg_classes = official CG set (wall/floor/ceiling); doors stay in the map.
#  - obj_min_detections=2 instead of official 3 (favours CG: frames are
#    stride-subsampled, so re-detections are rarer than in its dense setting).
#  - filter/merge run at the END only (official: filter_interval=-1,
#    merge_interval=-1); denoise every 20 frames (official).
CG_CFG = {
    "bg_classes": ["wall", "floor", "ceiling"],
    "skip_bg": True,
    "object_detection_iou_threshold": 0.9,
    "min_mask_size_ratio": 0.0,  # official CG has no per-detection min-mask filter
    "object_detection_confidence_threshold": 0.1,  # official keeps all YOLO conf>=0.1
    "proximity_threshold": 0.0,  # official CG has no class-agnostic proximity drop
    "mask_area_threshold": 25,
    "max_bbox_area_ratio": 1.0,
    "mask_conf_threshold": 0.2,
    "min_points_threshold": 16,
    "spatial_sim_type": "overlap",
    "obj_pcd_max_points": 5000,
    "downsample_voxel_size": 0.01,
    "dbscan_remove_noise": True,
    "dbscan_eps": 0.1,
    "dbscan_min_points": 10,
    "match_method": "sim_sum",
    "phys_bias": 0.0,
    "sim_threshold": 1.2,
    "denoise_interval": 20,
    "obj_min_points": 0,
    "obj_min_detections": 2,
    "merge_overlap_thresh": 0.7,
    "merge_visual_sim_thresh": 0.7,
    "merge_text_sim_thresh": 0.7,
}

GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL cam frame -> OpenCV cam frame


class ObjectClassesLite:
    """Minimal stand-in for conceptgraph ObjectClasses (scannet200 vocab)."""

    def __init__(self, classes_file, bg_classes, skip_bg):
        lines = [l.strip() for l in open(classes_file) if l.strip()]
        seen, classes = set(), []
        for c in lines:  # dedupe, keep file order (deterministic)
            if c not in seen and c != "unknown":
                seen.add(c)
                classes.append(c)
        self.classes = classes
        self.bg_classes = bg_classes
        self.skip_bg = skip_bg

    def get_classes_arr(self):
        return self.classes

    def get_bg_classes_arr(self):
        return self.bg_classes


def load_matrix(path):
    return np.loadtxt(str(path)).reshape(4, 4)


def list_frames(scene_dir):
    ids = sorted(p.stem for p in scene_dir.glob("[0-9]" * 5 + ".jpg"))
    return ids


def make_detection_dict(gobs, classes_arr, id_counter):
    """Dict-style detection list (mirrors 3D-Mem Scene.make_detection_list_from_pcd_and_gobs)."""
    det = DetectionDict()
    for mask_idx in range(len(gobs["mask"])):
        if gobs["pcd"][mask_idx] is None:
            continue
        cname = gobs["classes"][gobs["class_id"][mask_idx]]
        cidx = classes_arr.index(cname)
        det[id_counter] = {
            "id": id_counter,
            "class_name": cname,
            "class_id": [cidx],
            "num_detections": 1,
            "conf": gobs["confidence"][mask_idx],
            "pcd": gobs["pcd"][mask_idx],
            "bbox": gobs["bbox"][mask_idx],
            "clip_ft": to_tensor(gobs["image_feats"][mask_idx]),
            "image": None,
        }
        id_counter += 1
    return det, id_counter


def merge_matches_into_objects(objects, detection_list, match_indices, classes_arr, cfg, device):
    """Mirrors 3D-Mem Scene.merge_obj_matches (snapshot bookkeeping removed)."""
    for det_id, obj_id in match_indices:
        if obj_id is None:
            objects[det_id] = detection_list[det_id]
        else:
            merged = merge_obj2_into_obj1(
                obj1=objects[obj_id],
                obj2=detection_list[det_id],
                downsample_voxel_size=cfg["downsample_voxel_size"],
                dbscan_remove_noise=cfg["dbscan_remove_noise"],
                dbscan_eps=cfg["dbscan_eps"],
                dbscan_min_points=cfg["dbscan_min_points"],
                spatial_sim_type=cfg["spatial_sim_type"],
                device=device,
                run_dbscan=False,
            )
            most_common = Counter(merged["class_id"]).most_common(1)[0][0]
            merged["class_name"] = classes_arr[most_common]
            objects[obj_id] = merged
    return objects


def run_denoise(objects, cfg, device):
    return denoise_objects(
        downsample_voxel_size=cfg["downsample_voxel_size"],
        dbscan_remove_noise=cfg["dbscan_remove_noise"],
        dbscan_eps=cfg["dbscan_eps"],
        dbscan_min_points=cfg["dbscan_min_points"],
        spatial_sim_type=cfg["spatial_sim_type"],
        device=device,
        objects=objects,
    )


def run_merge(objects, cfg, device):
    return merge_objects(
        merge_overlap_thresh=cfg["merge_overlap_thresh"],
        merge_visual_sim_thresh=cfg["merge_visual_sim_thresh"],
        merge_text_sim_thresh=cfg["merge_text_sim_thresh"],
        objects=objects,
        downsample_voxel_size=cfg["downsample_voxel_size"],
        dbscan_remove_noise=cfg["dbscan_remove_noise"],
        dbscan_eps=cfg["dbscan_eps"],
        dbscan_min_points=cfg["dbscan_min_points"],
        spatial_sim_type=cfg["spatial_sim_type"],
        device=device,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--data_root", default=paths.SCANNET_POSED)
    ap.add_argument("--out_dir", default=os.path.join(paths.CG, "maps"))
    ap.add_argument("--stride", type=int, default=10, help="stride over the (already 10x-strided) posed_images frames")
    ap.add_argument("--max_depth", type=float, default=8.0)
    ap.add_argument("--yolo_conf", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--yolo_weights", default=paths.YOLO_WORLD_CKPT)
    ap.add_argument("--sam_weights", default=paths.SAM_L_CKPT)
    ap.add_argument("--classes_file", default=paths.SCANNET200_CLASSES)
    args = ap.parse_args()

    t0 = time.time()
    cfg = CG_CFG
    device = args.device
    scene_dir = Path(args.data_root) / args.scene
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    obj_classes = ObjectClassesLite(args.classes_file, cfg["bg_classes"], cfg["skip_bg"])
    classes_arr = obj_classes.get_classes_arr()

    print(f"[{args.scene}] loading models ...", flush=True)
    detection_model = YOLOWorld(args.yolo_weights)
    detection_model.set_classes(classes_arr)
    sam_predictor = SAM(args.sam_weights)
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", "laion2b_s34b_b79k"
    )
    clip_model = clip_model.to(device).eval()
    clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")

    K4 = load_matrix(scene_dir / "intrinsic.txt")
    axis_align = load_matrix(scene_dir / "axis_align_matrix.txt")

    frame_ids = list_frames(scene_dir)
    sel = frame_ids[:: args.stride]
    print(f"[{args.scene}] {len(frame_ids)} frames on disk -> using {len(sel)} (stride {args.stride})", flush=True)

    objects = MapObjectDict()
    id_counter = 0
    n_skip_pose, n_used, n_no_det = 0, 0, 0
    K_scaled = None
    sizes = None

    for step, fid in enumerate(sel):
        pose = load_matrix(scene_dir / f"{fid}.txt")  # camera-to-world, OpenCV convention
        if not np.all(np.isfinite(pose)):
            n_skip_pose += 1
            continue

        bgr_full = cv2.imread(str(scene_dir / f"{fid}.jpg"), cv2.IMREAD_COLOR)
        depth_raw = cv2.imread(str(scene_dir / f"{fid}.png"), cv2.IMREAD_UNCHANGED)
        if bgr_full is None or depth_raw is None:
            n_skip_pose += 1
            continue
        Hd, Wd = depth_raw.shape[:2]
        Hc, Wc = bgr_full.shape[:2]
        if sizes is None:
            sizes = {"color": [Wc, Hc], "depth": [Wd, Hd]}
        depth = depth_raw.astype(np.float32) / 1000.0
        depth[depth > args.max_depth] = 0.0

        # work at depth resolution; scale colour intrinsics accordingly
        bgr = cv2.resize(bgr_full, (Wd, Hd), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        sx, sy = Wd / Wc, Hd / Hc
        fx, fy, cx, cy = K4[0, 0] * sx, K4[1, 1] * sy, K4[0, 2] * sx, K4[1, 2] * sy
        # vendored unprojection flips v and uses an OpenGL camera (z<0 forward):
        # equivalent to OpenCV iff cy is replaced by (H-1)-cy and the pose is
        # right-multiplied by GL2CV.
        K_fusion = np.array([[fx, 0, cx], [0, fy, (Hd - 1) - cy], [0, 0, 1.0]])
        K_scaled = [fx, fy, cx, cy]
        trans_pose = axis_align @ pose @ GL2CV  # OpenGL cam -> axis-aligned world

        # --- detection: YOLO-World + SAM box prompts (CG streamlined detector) ---
        results = detection_model.predict(bgr, conf=args.yolo_conf, verbose=False)
        xyxy_tensor = results[0].boxes.xyxy
        if xyxy_tensor.numel() == 0:
            n_no_det += 1
            continue
        confidences = results[0].boxes.conf.cpu().numpy()
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        class_labels = [f"{classes_arr[cid]} {i}" for i, cid in enumerate(class_ids)]
        sam_out = sam_predictor.predict(bgr, bboxes=xyxy_tensor, verbose=False)
        masks_np = sam_out[0].masks.data.cpu().numpy()

        curr_det = sv.Detections(
            xyxy=xyxy_tensor.cpu().numpy(),
            confidence=confidences,
            class_id=class_ids,
            mask=masks_np,
        )
        curr_det, _labels = filter_detections(
            image=rgb,
            detections=curr_det,
            classes=obj_classes,
            given_labels=class_labels,
            iou_threshold=cfg["object_detection_iou_threshold"],
            min_mask_size_ratio=cfg["min_mask_size_ratio"],
            confidence_threshold=cfg["object_detection_confidence_threshold"],
            proximity_threshold=cfg["proximity_threshold"],
        )
        if curr_det is None or len(curr_det) == 0:
            n_no_det += 1
            continue

        # clamp boxes to image bounds and drop degenerate ones (the vendored
        # CLIP crop code inverts boxes that extend beyond the image)
        xy = curr_det.xyxy.copy()
        xy[:, 0::2] = xy[:, 0::2].clip(0, Wd - 1)
        xy[:, 1::2] = xy[:, 1::2].clip(0, Hd - 1)
        curr_det.xyxy = xy
        keep = (xy[:, 2] - xy[:, 0] >= 2) & (xy[:, 3] - xy[:, 1] >= 2)
        if not keep.all():
            curr_det = curr_det[keep]
        if len(curr_det) == 0:
            n_no_det += 1
            continue

        image_crops, image_feats, text_feats = compute_clip_features_batched(
            rgb, curr_det, clip_model, clip_preprocess, clip_tokenizer, classes_arr, device
        )
        raw_gobs = {
            "xyxy": curr_det.xyxy,
            "confidence": curr_det.confidence,
            "class_id": curr_det.class_id,
            "mask": curr_det.mask,
            "classes": classes_arr,
            "image_crops": image_crops,
            "image_feats": image_feats,
            "text_feats": text_feats,
            "detection_class_labels": class_labels,
        }
        gobs = resize_gobs(raw_gobs, rgb)
        gobs = filter_gobs(
            gobs,
            rgb,
            skip_bg=cfg["skip_bg"],
            BG_CLASSES=obj_classes.get_bg_classes_arr(),
            mask_area_threshold=cfg["mask_area_threshold"],
            max_bbox_area_ratio=cfg["max_bbox_area_ratio"],
            mask_conf_threshold=cfg["mask_conf_threshold"],
        )
        if len(gobs["mask"]) == 0:
            n_no_det += 1
            continue
        gobs["mask"] = mask_subtract_contained(gobs["xyxy"], gobs["mask"])

        obj_pcds_and_bboxes = detections_to_obj_pcd_and_bbox(
            depth_array=depth,
            masks=gobs["mask"],
            cam_K=K_fusion,
            image_rgb=rgb,
            trans_pose=trans_pose,
            min_points_threshold=cfg["min_points_threshold"],
            spatial_sim_type=cfg["spatial_sim_type"],
            obj_pcd_max_points=cfg["obj_pcd_max_points"],
            device=device,
        )
        for obj in obj_pcds_and_bboxes:
            if obj:
                obj["pcd"] = init_process_pcd(
                    pcd=obj["pcd"],
                    downsample_voxel_size=cfg["downsample_voxel_size"],
                    dbscan_remove_noise=cfg["dbscan_remove_noise"],
                    dbscan_eps=cfg["dbscan_eps"],
                    dbscan_min_points=cfg["dbscan_min_points"],
                )
                obj["bbox"] = get_bounding_box(
                    spatial_sim_type=cfg["spatial_sim_type"], pcd=obj["pcd"]
                )
        if all(o is None for o in obj_pcds_and_bboxes):
            n_no_det += 1
            continue
        gobs["bbox"] = [o["bbox"] if o is not None else None for o in obj_pcds_and_bboxes]
        gobs["pcd"] = [o["pcd"] if o is not None else None for o in obj_pcds_and_bboxes]

        detection_list, id_counter = make_detection_dict(gobs, classes_arr, id_counter)
        if len(detection_list) == 0:
            n_no_det += 1
            continue

        if len(objects) == 0:
            objects.update(detection_list)
        else:
            spatial_sim = compute_spatial_similarities(
                spatial_sim_type=cfg["spatial_sim_type"],
                detection_list=detection_list,
                objects=objects,
                downsample_voxel_size=cfg["downsample_voxel_size"],
            )
            visual_sim = compute_visual_similarities(detection_list, objects)
            agg_sim = aggregate_similarities(
                match_method=cfg["match_method"],
                phys_bias=cfg["phys_bias"],
                spatial_sim=spatial_sim,
                visual_sim=visual_sim,
            )
            match_indices = match_detections_to_objects(
                agg_sim=agg_sim,
                detection_threshold=cfg["sim_threshold"],
                existing_obj_ids=list(objects.keys()),
                detected_obj_ids=list(detection_list.keys()),
            )
            objects = merge_matches_into_objects(
                objects, detection_list, match_indices, classes_arr, cfg, device
            )

        n_used += 1
        if n_used % cfg["denoise_interval"] == 0:
            objects = run_denoise(objects, cfg, device)
        print(
            f"[{args.scene}] frame {fid} ({step + 1}/{len(sel)}): "
            f"{len(detection_list)} det -> {len(objects)} objects",
            flush=True,
        )

    # ---- final post-processing (official CG: denoise, filter, merge) ----
    if len(objects) > 0:
        objects = run_denoise(objects, cfg, device)
        objects = filter_objects(
            obj_min_points=cfg["obj_min_points"],
            obj_min_detections=cfg["obj_min_detections"],
            min_distance=-1.0,  # no proximity exemption: filter everything uniformly
            objects=objects,
            pts=np.array([1e9, 1e9, 1e9]),
        )
        objects = run_merge(objects, cfg, device)

    # ---- export ----
    out_objects, clip_fts, pts_debug = [], {}, {}
    zmins = []
    for oid, obj in objects.items():
        bbox = obj["bbox"]
        center = np.asarray(bbox.get_center(), dtype=float)
        min_b = np.asarray(bbox.get_min_bound(), dtype=float)
        max_b = np.asarray(bbox.get_max_bound(), dtype=float)
        votes = Counter(classes_arr[c] for c in obj["class_id"])
        out_objects.append(
            {
                "id": int(oid),
                "label": obj["class_name"],
                "label_votes": dict(votes),
                "center": center.round(4).tolist(),
                "size": (max_b - min_b).round(4).tolist(),
                "min_bound": min_b.round(4).tolist(),
                "max_bound": max_b.round(4).tolist(),
                "n_detections": int(obj["num_detections"]),
                "n_points": int(len(obj["pcd"].points)),
            }
        )
        ft = obj["clip_ft"].detach().cpu().numpy().astype(np.float32)
        clip_fts[str(oid)] = ft / (np.linalg.norm(ft) + 1e-8)
        pts = np.asarray(obj["pcd"].points)
        if len(pts) > 256:
            pts = pts[np.random.RandomState(0).choice(len(pts), 256, replace=False)]
        pts_debug[str(oid)] = pts.astype(np.float16)
        zmins.append(float(min_b[2]))

    runtime = time.time() - t0
    meta = {
        "scene": args.scene,
        "n_objects": len(out_objects),
        "frames_on_disk": len(frame_ids),
        "frames_selected": len(sel),
        "frames_used": n_used,
        "frames_skipped_bad_pose": n_skip_pose,
        "frames_no_detection": n_no_det,
        "runtime_s": round(runtime, 1),
        "stride": args.stride,
        "image_sizes": sizes,
        "intrinsics_scaled_fx_fy_cx_cy": K_scaled,
        "config": cfg,
        "frame_convention": "axis_aligned_world (z-up, floor~0)",
        "sanity_min_bbox_z": round(min(zmins), 3) if zmins else None,
        "sanity_center_z_range": [
            round(min(o["center"][2] for o in out_objects), 3),
            round(max(o["center"][2] for o in out_objects), 3),
        ]
        if out_objects
        else None,
        "privileged_inputs": ["posed RGB-D", "GT intrinsics", "GT axis_align_matrix"],
    }

    with open(out_dir / f"{args.scene}_objects.json", "w") as f:
        json.dump({"scene": args.scene, "objects": out_objects}, f, indent=1)
    np.savez_compressed(out_dir / f"{args.scene}_clip.npz", **clip_fts)
    np.savez_compressed(out_dir / f"{args.scene}_pts.npz", **pts_debug)
    with open(out_dir / f"{args.scene}_meta.json", "w") as f:
        json.dump(meta, f, indent=1)

    label_counts = Counter(o["label"] for o in out_objects)
    print(f"[{args.scene}] DONE: {len(out_objects)} objects in {runtime:.0f}s")
    print(f"[{args.scene}] sanity min bbox z = {meta['sanity_min_bbox_z']}, center z range = {meta['sanity_center_z_range']}")
    print(f"[{args.scene}] top labels: {label_counts.most_common(15)}")


if __name__ == "__main__":
    main()
