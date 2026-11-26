#!/usr/bin/env python3
"""Open-vocabulary detection sweep with GT-depth lifting (SpatialMem-RGBD).

Same detector, same vocabulary and the SAME precision controls as the RGB-only
sweep (sweep/sweep_scene.py) -- the filter functions and constant tables are
imported from it rather than copied, so the only thing that differs is the
2D->3D lifting source:

  RGB-only : sparse COLMAP/VGGT 2D-3D correspondences inside the detection box,
             then a similarity transform into the self-estimated metric frame.
  RGB-D    : the official ScanNet depth map inside the detection box, back
             projected with the GT depth intrinsic and mapped into the ScanNet
             axis-aligned GT frame with axis_align @ cam2world.  Dense and
             metrically exact, so no frame estimation is involved anywhere.

The colour and depth intrinsics describe one camera at two resolutions, so a
detection box in colour pixels is mapped to depth pixels analytically
(u_d = (u_c - cx_c) / fx_c * fx_d + cx_d).

Emits <scene>_sweep_objects.json in the RGB-only schema with
sweep_version = "v2-rgbd".

Usage:
  python sweep_rgbd.py \
      --scene_dir <work>/rgbd/scenes/<scene>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, paths.THIRD_PARTY)  # GroundingDINO is imported from here
paths.use("pipeline")

import sweep_scene as sw  # noqa: E402  shared filters, gates and constants
from spatialmem.semantics import head_noun, same_semantic_class  # noqa: E402

POSED_ROOT = paths.SCANNET_POSED
DEPTH_MIN_M, DEPTH_MAX_M = 0.1, 6.0
# points kept per lifted detection: dense depth yields thousands, but the box is
# summarised by medians/percentiles so a bounded random subsample is sufficient
# and keeps the cross-frame fusion memory flat.
MAX_PTS_PER_DET = 512


def load_scene_calib(scene):
    sd = os.path.join(POSED_ROOT, scene)
    K_d = np.loadtxt(os.path.join(sd, "depth_intrinsic.txt"))[:3, :3]
    K_c = np.loadtxt(os.path.join(sd, "intrinsic.txt"))[:3, :3]
    axis_align = np.loadtxt(os.path.join(sd, "axis_align_matrix.txt"))
    names = sorted(f[:-4] for f in os.listdir(sd) if f.endswith(".jpg"))
    return sd, K_d, K_c, axis_align, names


def cloud_extent(scene_dir, scene):
    """Floor level and bounds of the fused GT-frame cloud (gate reference)."""
    import open3d as o3d
    ply = os.path.join(scene_dir, f"{scene}_images_aligned.ply")
    pts = np.asarray(o3d.io.read_point_cloud(ply).points)
    if len(pts) < 100:
        raise RuntimeError(f"fused cloud too small: {len(pts)} points")
    return float(np.percentile(pts[:, 2], 1)), (pts.min(0), pts.max(0))


def colour_box_to_depth(box, K_c, K_d, W_d, H_d):
    """Detection box in colour pixels -> integer depth-pixel window."""
    x1, y1, x2, y2 = box
    ud = (np.array([x1, x2]) - K_c[0, 2]) / K_c[0, 0] * K_d[0, 0] + K_d[0, 2]
    vd = (np.array([y1, y2]) - K_c[1, 2]) / K_c[1, 1] * K_d[1, 1] + K_d[1, 2]
    u0 = int(max(0, np.floor(ud[0])))
    u1 = int(min(W_d, np.ceil(ud[1]) + 1))
    v0 = int(max(0, np.floor(vd[0])))
    v1 = int(min(H_d, np.ceil(vd[1]) + 1))
    return u0, v0, u1, v1


def lift_with_depth(box, depth_m, pose_aa, K_c, K_d, min_pts, rng):
    """GT-depth lifting of one 2D detection -> (world points (N,3)) or None."""
    H_d, W_d = depth_m.shape
    u0, v0, u1, v1 = colour_box_to_depth(box, K_c, K_d, W_d, H_d)
    if u1 - u0 < 2 or v1 - v0 < 2:
        return None
    patch = depth_m[v0:v1, u0:u1]
    vv, uu = np.mgrid[v0:v1, u0:u1]
    d = patch.ravel()
    ok = (d > DEPTH_MIN_M) & (d < DEPTH_MAX_M)
    if ok.sum() < min_pts:
        return None
    d = d[ok]
    # robust depth gate: identical rule to the RGB-only sweep, here applied to
    # the true ray depth instead of a reprojected sparse-point distance
    med = float(np.median(d))
    keep = np.abs(d - med) <= max(0.45, 0.15 * med)
    if keep.sum() < min_pts:
        return None
    d = d[keep]
    u = uu.ravel()[ok][keep]
    v = vv.ravel()[ok][keep]
    if len(d) > MAX_PTS_PER_DET:
        sel = rng.choice(len(d), MAX_PTS_PER_DET, replace=False)
        d, u, v = d[sel], u[sel], v[sel]
    x = (u - K_d[0, 2]) / K_d[0, 0] * d
    y = (v - K_d[1, 2]) / K_d[1, 1] * d
    cam = np.stack([x, y, d, np.ones_like(d)])
    return (pose_aa @ cam)[:3].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--posed_root", default=POSED_ROOT)
    ap.add_argument("--vocab", default=sw.DEFAULT_VOCAB)
    # all detection / precision parameters are the RGB-only defaults
    ap.add_argument("--n_frames", type=int, default=40)
    ap.add_argument("--chunk_size", type=int, default=40)
    ap.add_argument("--box_threshold", type=float, default=0.30)
    ap.add_argument("--text_threshold", type=float, default=0.25)
    ap.add_argument("--min_pts", type=int, default=5)
    ap.add_argument("--merge_dist", type=float, default=0.4)
    ap.add_argument("--layout_iou", type=float, default=0.25)
    ap.add_argument("--max_extent", type=float, default=4.5)
    ap.add_argument("--max_box_frac", type=float, default=0.8)
    ap.add_argument("--min_views", type=int, default=2)
    ap.add_argument("--topk_per_class", type=int, default=3)
    ap.add_argument("--nms_iou", type=float, default=0.5)
    ap.add_argument("--nms_center", type=float, default=0.3)
    ap.add_argument("--nonfurniture_max", type=float, default=3.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t_start = time.time()
    scene_dir = args.scene_dir.rstrip("/")
    scene = os.path.basename(scene_dir)
    out_path = args.out or os.path.join(scene_dir, f"{scene}_sweep_objects.json")
    rng = np.random.default_rng(0)

    vocab = json.load(open(args.vocab))
    classes = vocab["classes"]
    chunks = [classes[i:i + args.chunk_size]
              for i in range(0, len(classes), args.chunk_size)]

    # -- geometry -----------------------------------------------------------
    posed_dir, K_d, K_c, axis_align, names = load_scene_calib(scene)
    floor_z, (lo_b, hi_b) = cloud_extent(scene_dir, scene)
    margin = 0.5
    layout_boxes = sw.read_layout_boxes(
        os.path.join(scene_dir, f"{scene}_images_layout.txt"))
    sel = np.unique(np.linspace(0, len(names) - 1,
                                min(args.n_frames, len(names)))
                    .round().astype(int))
    sel_names = [names[i] for i in sel]
    print(f"[sweep-rgbd] {scene}: {len(names)} posed frames "
          f"({len(sel_names)} used), {len(layout_boxes)} layout bboxes, "
          f"floor_z={floor_z:.3f}", flush=True)

    # -- GroundingDINO ------------------------------------------------------
    from GroundingDINO.groundingdino.util.inference import load_model, load_image, predict
    from torchvision.ops import box_convert
    import torch

    model = load_model(sw.GDINO_CONFIG, sw.GDINO_CKPT).to(args.device)

    stats = {"n_frames_used": len(sel_names), "n_detections_2d": 0,
             "n_unmapped_phrases": 0, "n_topk_dropped": 0,
             "n_lifted": 0, "n_lift_failed": 0, "n_bad_pose": 0}
    detections = []

    for name in sel_names:
        image_path = os.path.join(posed_dir, name + ".jpg")
        depth_path = os.path.join(posed_dir, name + ".png")
        pose_path = os.path.join(posed_dir, name + ".txt")
        if not (os.path.isfile(image_path) and os.path.isfile(depth_path)
                and os.path.isfile(pose_path)):
            print(f"[sweep-rgbd] missing frame {name}, skipping", flush=True)
            continue
        c2w = np.loadtxt(pose_path)
        if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
            stats["n_bad_pose"] += 1
            continue
        pose_aa = axis_align @ c2w
        depth_m = np.asarray(Image.open(depth_path)).astype(np.float32) / 1000.0
        image_source, image = load_image(image_path)
        H, W = image_source.shape[:2]
        n_det_frame, n_lift_frame = 0, 0

        # pass 1: 2D detections for the whole frame across all vocab chunks
        frame_dets = []
        for chunk in chunks:
            caption = " . ".join(chunk) + " ."
            chunk_set = set(chunk)
            chunk_sorted = sorted(chunk, key=len, reverse=True)
            boxes, logits, phrases = predict(
                model=model, image=image, caption=caption,
                box_threshold=args.box_threshold,
                text_threshold=args.text_threshold, device=args.device)
            if len(boxes) == 0:
                continue
            xyxy = box_convert(boxes * torch.tensor([W, H, W, H]),
                               in_fmt="cxcywh", out_fmt="xyxy").numpy()
            for box2d, conf, phrase in zip(xyxy, logits.numpy(), phrases):
                stats["n_detections_2d"] += 1
                n_det_frame += 1
                label = sw.map_phrase_to_class(phrase, chunk_sorted, chunk_set)
                if label is None:
                    stats["n_unmapped_phrases"] += 1
                    continue
                frame_dets.append({"label": label, "conf": float(conf),
                                   "box": box2d})
        # per-class top-k inside the frame (identical to RGB-only)
        by_class = {}
        for det in frame_dets:
            by_class.setdefault(det["label"], []).append(det)
        kept_dets = []
        for dets in by_class.values():
            dets = sorted(dets, key=lambda d: -d["conf"])
            stats["n_topk_dropped"] += max(0, len(dets) - args.topk_per_class)
            kept_dets.extend(dets[:args.topk_per_class])

        # pass 2: lift the survivors with the GT depth map
        for det in kept_dets:
            x1, y1, x2, y2 = det["box"]
            if (x2 - x1) * (y2 - y1) > args.max_box_frac * W * H:
                stats["n_lift_failed"] += 1
                continue
            pts = lift_with_depth(det["box"], depth_m, pose_aa, K_c, K_d,
                                  args.min_pts, rng)
            if pts is None:
                stats["n_lift_failed"] += 1
                continue
            center, size = sw.robust_box(pts)
            if (size.max() > args.max_extent
                    or not (floor_z - 0.3 <= center[2] <= floor_z + 3.0)
                    or np.any(center < lo_b - margin)
                    or np.any(center > hi_b + margin)):
                stats["n_lift_failed"] += 1
                continue
            stats["n_lifted"] += 1
            n_lift_frame += 1
            detections.append({"label": det["label"], "center": center,
                               "size": size, "conf": det["conf"],
                               "frame": name, "pts": pts.astype(np.float32)})
        print(f"[sweep-rgbd] {name}: det2d={n_det_frame} lifted={n_lift_frame}",
              flush=True)

    # -- cross-frame dedupe (identical to RGB-only) --------------------------
    clusters = []
    for det in sorted(detections, key=lambda d: -d["conf"]):
        placed = False
        for cl in clusters:
            if cl["label"] != det["label"]:
                continue
            if np.linalg.norm(cl["center"] - det["center"]) < args.merge_dist:
                cl["members"].append(det)
                cl["center"] = np.median(
                    np.stack([m["center"] for m in cl["members"]]), axis=0)
                placed = True
                break
        if not placed:
            clusters.append({"label": det["label"],
                             "center": det["center"].copy(), "members": [det]})
    stats["n_after_dedupe"] = len(clusters)

    kept_clusters, n_single_view = [], 0
    for cl in clusters:
        if len({m["frame"] for m in cl["members"]}) >= args.min_views:
            kept_clusters.append(cl)
        else:
            n_single_view += 1
    stats["n_dropped_min_views"] = n_single_view

    # -- fuse cluster boxes + plausibility gate ------------------------------
    n_guard_dropped = n_implausible = 0
    candidates = []
    for cl in kept_clusters:
        all_pts = np.concatenate([m["pts"] for m in cl["members"]])
        center = np.median(all_pts, axis=0)
        raw_size = (np.percentile(all_pts, 95, axis=0)
                    - np.percentile(all_pts, 5, axis=0))
        size = np.clip(raw_size, 0.05, None)
        if size.max() > args.max_extent:
            n_guard_dropped += 1
            continue
        head = head_noun(cl["label"])
        thin_dims = int((raw_size < 0.05).sum())
        if thin_dims >= 2:
            n_implausible += 1
            continue
        if head not in sw.FURNITURE_HEADS:
            if size.max() > args.nonfurniture_max:
                n_implausible += 1
                continue
            if thin_dims >= 1 and head not in sw.THIN_HEADS:
                n_implausible += 1
                continue
        frames_seen = sorted({m["frame"] for m in cl["members"]})
        candidates.append({
            "label": cl["label"], "center": center, "size": size,
            "conf": max(m["conf"] for m in cl["members"]),
            "n_views": len(frames_seen), "first_frame": frames_seen[0],
            "n_pts": int(len(all_pts))})
    stats["n_guard_dropped_clusters"] = n_guard_dropped
    stats["n_dropped_implausible"] = n_implausible

    # -- greedy cross-class 3D NMS -------------------------------------------
    candidates.sort(key=lambda c: -c["conf"])
    survivors, n_nms = [], 0
    for cand in candidates:
        aabb_c = np.stack([cand["center"] - cand["size"] / 2.0,
                           cand["center"] + cand["size"] / 2.0])
        vol_c = float(np.prod(cand["size"]))
        dup = False
        for kept in survivors:
            iou = sw.aabb_iou(aabb_c, kept["aabb"])
            dist = float(np.linalg.norm(cand["center"] - kept["center"]))
            vol_ratio = (max(vol_c, kept["vol"])
                         / max(min(vol_c, kept["vol"]), 1e-9))
            if iou > args.nms_iou or (dist < args.nms_center and vol_ratio < 4.0):
                dup = True
                break
        if dup:
            n_nms += 1
            continue
        cand["aabb"], cand["vol"] = aabb_c, vol_c
        survivors.append(cand)
    stats["n_dropped_nms"] = n_nms

    # -- layout suppression ---------------------------------------------------
    objects, n_suppressed = [], 0
    for cand in survivors:
        suppressed = False
        for lcls, lbox in layout_boxes:
            if not same_semantic_class(cand["label"], lcls):
                continue
            inside = (np.all(cand["center"] >= lbox[0])
                      and np.all(cand["center"] <= lbox[1]))
            if inside or sw.aabb_iou(cand["aabb"], lbox) > args.layout_iou:
                suppressed = True
                break
        if suppressed:
            n_suppressed += 1
            continue
        objects.append({
            "label": cand["label"],
            "center": [round(float(v), 4) for v in cand["center"]],
            "size": [round(float(v), 4) for v in cand["size"]],
            "n_views": cand["n_views"],
            "first_frame": cand["first_frame"],
            "conf": round(cand["conf"], 4),
            "n_pts": cand["n_pts"]})
    stats["n_suppressed_by_layout"] = n_suppressed
    stats["n_final"] = len(objects)
    stats["lift_fail_rate"] = round(
        stats["n_lift_failed"]
        / max(stats["n_lift_failed"] + stats["n_lifted"], 1), 4)
    stats["runtime_s"] = round(time.time() - t_start, 1)

    objects.sort(key=lambda o: (-o["conf"], o["label"]))
    payload = {
        "scene": scene,
        "sweep_version": "v2-rgbd",
        "vocab_version": vocab["version"],
        "params": {
            "n_frames": args.n_frames, "chunk_size": args.chunk_size,
            "box_threshold": args.box_threshold,
            "text_threshold": args.text_threshold,
            "min_pts": args.min_pts, "merge_dist_m": args.merge_dist,
            "layout_iou": args.layout_iou, "max_extent_m": args.max_extent,
            "max_box_frac": args.max_box_frac,
            "min_views": args.min_views, "topk_per_class": args.topk_per_class,
            "nms_iou": args.nms_iou, "nms_center_m": args.nms_center,
            "nonfurniture_max_m": args.nonfurniture_max,
            "floor_z_m": round(floor_z, 4),
            "depth_gate": "|d - median| <= max(0.45 m, 0.15 * median)",
            "box_fit": ("per-view gate: center=median, size=p90-p10; final "
                        "cluster: union of member points, center=median, "
                        "size=p95-p5 (min 0.05 m)"),
            "lift_source": ("official ScanNet depth png (uint16 mm / 1000), "
                            "GT depth intrinsic, world = axis_align @ "
                            "cam2world @ p_cam"),
            "depth_range_m": [DEPTH_MIN_M, DEPTH_MAX_M],
            "max_pts_per_detection": MAX_PTS_PER_DET,
            "transform": {"recovered_scale": 1.0, "fit_p99_m": 0.0,
                          "note": "identity: memory built in the GT frame"},
        },
        "stats": stats,
        "objects": objects,
    }
    tmp = os.path.join(os.path.dirname(os.path.abspath(out_path)),
                       f".{os.path.basename(out_path)}.tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, out_path)
    print(f"[sweep-rgbd] {scene} DONE {json.dumps(stats)}", flush=True)
    print(f"[sweep-rgbd] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
