#!/usr/bin/env python3
"""Open-vocabulary GroundingDINO sweep for one SpatialMem scene.

Augments the SpatialLM furniture-scale layout with small/portable object coverage:
  1. run GroundingDINO over ~24 uniformly strided frames with a fixed
     benchmark-global vocabulary (union of ScanNet200 and VSI category names,
     see build_vocab.py) in chunks of ~40 classes per forward;
  2. lift every 2D detection to metric 3D via the sparse COLMAP model: take the
     frame's 2D-3D correspondences that fall inside the detection box, apply a
     robust camera-ray depth filter, then transform the raw 3D points into the
     aligned metric frame (floor z=0);
  3. dedupe across frames (same class, center distance < merge_dist -> merge,
     median box) and suppress clusters that duplicate a same-class SpatialLM
     layout bbox (the layout stays authoritative for furniture);
  4. precision controls (v2, added after the v1 smoke produced ~10x GT object
     counts): per-frame per-class top-k, min multi-view support (n_views >= 2),
     class-aware size plausibility gate, and greedy cross-class 3D NMS so one
     physical object cannot survive under several vocabulary labels;
  5. write <scene>_sweep_objects.json next to the other scene memory files.

NOTE the aligned frame does NOT always have floor z=0 (e.g. 42897528 floor sits
at z=-0.429), so all height gates are relative to the scene's own floor level
(1st percentile of aligned-cloud z).

The raw->metric transform is NOT replayed from transformation_parameters.txt
(that file can lack the `scale:` entry and never records the conditional 180-deg
x-flip). Instead it is recovered exactly per scene with a similarity (Umeyama)
fit on the index-wise correspondence between sparse/points.ply and
<scene>_images_aligned.ply, and the fit residual is asserted (< 2 cm p99).
Verified at ~1e-14 m residual on scene0207_02 / 42897528 (see check_transform.py).

Writes exactly ONE NEW file into the scene dir (atomic rename); never touches
existing memory files.

Usage:
  python sweep_scene.py \
      --scene_dir <work>/scenes/<scene>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, paths.THIRD_PARTY)  # GroundingDINO is imported from here

from spatialmem.semantics import head_noun, same_semantic_class  # noqa: E402

# head nouns of classes that may legitimately exceed the non-furniture size cap
FURNITURE_HEADS = {
    "bed", "sofa", "couch", "wardrobe", "bookshelf", "shelf", "cabinet",
    "counter", "table", "desk", "curtain", "blind", "refrigerator", "closet",
    "dresser", "bench", "piano", "screen", "whiteboard", "blackboard",
    "mirror", "rug", "carpet", "island", "bathtub", "stair", "rack",
    "board", "divider", "wall",
}
# head nouns of flat/wall-mounted classes where one thin (<5 cm) dim is expected
THIN_HEADS = {
    "picture", "painting", "poster", "drawing", "mirror", "whiteboard",
    "blackboard", "board", "clock", "curtain", "blind", "towel", "rug",
    "carpet", "mat", "windowsill", "screen", "calendar", "sign",
}

DEFAULT_VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "sweep_vocab.json")
GDINO_CONFIG = paths.GDINO_CONFIG
GDINO_CKPT = paths.GDINO_CKPT


# ---------------------------------------------------------------- geometry --
def umeyama_similarity(src, dst):
    """Least-squares similarity transform: dst ~= s * R @ src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    src_c, dst_c = src - mu_s, dst - mu_d
    cov = dst_c.T @ src_c / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_src = (src_c ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_src)
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def recover_metric_transform(scene_dir, scene):
    import open3d as o3d
    raw = np.asarray(o3d.io.read_point_cloud(
        os.path.join(scene_dir, "sparse", "points.ply")).points)
    ali = np.asarray(o3d.io.read_point_cloud(
        os.path.join(scene_dir, f"{scene}_images_aligned.ply")).points)
    if len(raw) != len(ali) or len(raw) < 100:
        raise RuntimeError(f"points.ply/aligned.ply correspondence broken "
                           f"({len(raw)} vs {len(ali)} points)")
    idx = np.random.RandomState(0).choice(len(raw), min(30000, len(raw)), replace=False)
    s, R, t = umeyama_similarity(raw[idx], ali[idx])
    res = np.linalg.norm((s * raw[idx] @ R.T + t) - ali[idx], axis=1)
    p99 = float(np.percentile(res, 99))
    if p99 > 0.02:
        raise RuntimeError(f"transform fit residual too high: p99={p99:.4f} m")
    bounds = (ali.min(0), ali.max(0))
    floor_z = float(np.percentile(ali[:, 2], 1))
    return s, R, t, p99, bounds, floor_z


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y]])


# ------------------------------------------------------------ COLMAP parse --
def read_images_txt(path):
    """name -> dict(xy (N,2), p3d (N,), cam_center_raw (3,)).

    Handles both layouts: standard COLMAP (all POINTS2D on one line) and this
    pipeline's convert_txt.py output (one 'X Y POINT3D_ID' triplet per line).
    Header lines are exactly 10 tokens ending in the image name.
    """
    frames = {}
    current, rows = None, []

    def flush():
        if current is None:
            return
        if rows:
            data = np.array(rows, dtype=np.float64).reshape(-1, 3)
            valid = data[:, 2] >= 0
            xy, p3d = data[valid, :2], data[valid, 2].astype(np.int64)
        else:
            xy, p3d = np.zeros((0, 2)), np.zeros(0, dtype=np.int64)
        frames[current["name"]] = {
            "xy": xy, "p3d": p3d,
            "center_raw": -current["R"].T @ current["tvec"]}

    with open(path) as f:
        for ln in f:
            if ln.startswith("#"):
                continue
            tok = ln.split()
            if not tok:
                continue
            is_header = len(tok) == 10 and not tok[9].lstrip("-").replace(".", "").isdigit()
            if is_header:
                flush()
                qvec = np.array(list(map(float, tok[1:5])))
                current = {"name": tok[9], "R": qvec2rotmat(qvec),
                           "tvec": np.array(list(map(float, tok[5:8])))}
                rows = []
            elif current is not None:
                vals = list(map(float, tok))
                rows.extend(vals[i:i + 3] for i in range(0, len(vals) - 2, 3))
    flush()
    return frames


def read_points3d_txt(path):
    """point3D_id -> xyz (raw frame)."""
    ids, xyz = [], []
    with open(path) as f:
        for ln in f:
            if ln.startswith("#"):
                continue
            parts = ln.split(None, 4)
            if len(parts) < 4:
                continue
            ids.append(int(parts[0]))
            xyz.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return dict(zip(ids, np.asarray(xyz)))


# ----------------------------------------------------------------- layout ---
BBOX_RE = re.compile(r"bbox_\d+=Bbox\(([^,]+),([^)]+)\)")


def read_layout_boxes(path):
    """SpatialLM layout bboxes -> list of (class, aabb(2,3)); same metric frame."""
    boxes = []
    if not os.path.isfile(path):
        return boxes
    for ln in open(path):
        m = BBOX_RE.match(ln.strip())
        if not m:
            continue
        cls = m.group(1).strip().lower().replace("_", " ")
        vals = [float(v) for v in m.group(2).split(",")]
        if len(vals) != 7:
            continue
        cx, cy, cz, yaw, sx, sy, sz = vals
        hx, hy = sx / 2.0, sy / 2.0
        corners = np.array([[hx, hy], [hx, -hy], [-hx, hy], [-hx, -hy]])
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        rc = corners @ rot.T
        lo = np.array([cx + rc[:, 0].min(), cy + rc[:, 1].min(), cz - sz / 2.0])
        hi = np.array([cx + rc[:, 0].max(), cy + rc[:, 1].max(), cz + sz / 2.0])
        boxes.append((cls, np.stack([lo, hi])))
    return boxes


def aabb_iou(a, b):
    lo = np.maximum(a[0], b[0])
    hi = np.minimum(a[1], b[1])
    inter = np.prod(np.clip(hi - lo, 0, None))
    va = np.prod(a[1] - a[0])
    vb = np.prod(b[1] - b[0])
    return inter / max(va + vb - inter, 1e-9)


# ------------------------------------------------------------------ sweep ---
def map_phrase_to_class(phrase, chunk_sorted, chunk_set):
    p = phrase.strip().lower()
    if p in chunk_set:
        return p
    for cls in chunk_sorted:  # longest first
        if re.search(rf"(?<![a-z]){re.escape(cls)}(?![a-z])", p):
            return cls
    return None


def robust_box(pts):
    center = np.median(pts, axis=0)
    size = np.clip(np.percentile(pts, 90, axis=0) - np.percentile(pts, 10, axis=0),
                   0.05, None)
    return center, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--vocab", default=DEFAULT_VOCAB)
    ap.add_argument("--n_frames", type=int, default=40,
                    help="v2: raised from 24 so true objects gain a 2nd view "
                         "(min_views=2 filter needs multi-view support)")
    ap.add_argument("--chunk_size", type=int, default=40)
    ap.add_argument("--box_threshold", type=float, default=0.30,
                    help="recall-oriented; precision comes from min_views, "
                         "per-frame top-k, plausibility gate and 3D NMS "
                         "(validated 0.30/0.25 beats 0.35/0.30 on counting)")
    ap.add_argument("--text_threshold", type=float, default=0.25)
    ap.add_argument("--min_pts", type=int, default=5)
    ap.add_argument("--merge_dist", type=float, default=0.4)
    ap.add_argument("--layout_iou", type=float, default=0.25)
    ap.add_argument("--max_extent", type=float, default=4.5)
    ap.add_argument("--max_box_frac", type=float, default=0.8,
                    help="skip 2D boxes covering more than this image fraction")
    ap.add_argument("--min_views", type=int, default=2,
                    help="v2: drop clusters supported by fewer distinct frames")
    ap.add_argument("--topk_per_class", type=int, default=3,
                    help="v2: keep at most k detections per class per frame")
    ap.add_argument("--nms_iou", type=float, default=0.5,
                    help="v2: cross-class 3D NMS AABB-IoU threshold")
    ap.add_argument("--nms_center", type=float, default=0.3,
                    help="v2: cross-class NMS center-distance threshold (m), "
                         "applied when boxes have similar volume")
    ap.add_argument("--nonfurniture_max", type=float, default=3.0,
                    help="v2: max plausible dimension for non-furniture classes")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t_start = time.time()
    scene_dir = args.scene_dir.rstrip("/")
    scene = os.path.basename(scene_dir)
    out_path = args.out or os.path.join(scene_dir, f"{scene}_sweep_objects.json")

    vocab = json.load(open(args.vocab))
    classes = vocab["classes"]
    chunks = [classes[i:i + args.chunk_size]
              for i in range(0, len(classes), args.chunk_size)]

    # -- geometry ------------------------------------------------------------
    s, R, t, fit_p99, (lo_b, hi_b), floor_z = recover_metric_transform(scene_dir, scene)
    margin = 0.5
    frames = read_images_txt(os.path.join(scene_dir, "sparse", "images.txt"))
    p3d_xyz = read_points3d_txt(os.path.join(scene_dir, "sparse", "points3D.txt"))
    layout_boxes = read_layout_boxes(
        os.path.join(scene_dir, f"{scene}_images_layout.txt"))
    print(f"[sweep] {scene}: {len(frames)} registered frames, "
          f"{len(p3d_xyz)} sparse points, {len(layout_boxes)} layout bboxes, "
          f"scale={s:.4f} fit_p99={fit_p99:.2e} m floor_z={floor_z:.3f}", flush=True)

    names = sorted(frames.keys())
    sel = np.unique(np.linspace(0, len(names) - 1, min(args.n_frames, len(names)))
                    .round().astype(int))
    sel_names = [names[i] for i in sel]

    # pre-transform each selected frame's correspondence points to metric
    frame_pts = {}
    for name in sel_names:
        fr = frames[name]
        rows = [p3d_xyz.get(i) for i in fr["p3d"]]
        keep = [j for j, r in enumerate(rows) if r is not None]
        if not keep:
            frame_pts[name] = None
            continue
        raw = np.stack([rows[j] for j in keep])
        met = s * raw @ R.T + t
        cam = s * R @ fr["center_raw"] + t
        frame_pts[name] = {"xy": fr["xy"][keep], "pts": met, "cam": cam}

    # -- GroundingDINO -------------------------------------------------------
    from GroundingDINO.groundingdino.util.inference import load_model, load_image, predict
    from torchvision.ops import box_convert
    import torch

    model = load_model(GDINO_CONFIG, GDINO_CKPT)
    model = model.to(args.device)

    stats = {"n_frames_used": len(sel_names), "n_detections_2d": 0,
             "n_unmapped_phrases": 0, "n_topk_dropped": 0,
             "n_lifted": 0, "n_lift_failed": 0}
    detections = []

    for name in sel_names:
        image_path = os.path.join(scene_dir, "images", name)
        if not os.path.isfile(image_path):
            print(f"[sweep] missing frame file {name}, skipping", flush=True)
            continue
        image_source, image = load_image(image_path)
        H, W = image_source.shape[:2]
        corr = frame_pts[name]
        n_det_frame, n_lift_frame = 0, 0
        # pass 1: collect 2D detections for the whole frame across all chunks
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
                label = map_phrase_to_class(phrase, chunk_sorted, chunk_set)
                if label is None:
                    stats["n_unmapped_phrases"] += 1
                    continue
                frame_dets.append({"label": label, "conf": float(conf),
                                   "box": box2d})
        # v2: per-class top-k inside the frame; open-vocab chunks over-fire and
        # a frame rarely shows more than a few true instances of one class
        by_class = {}
        for det in frame_dets:
            by_class.setdefault(det["label"], []).append(det)
        kept_dets = []
        for dets in by_class.values():
            dets = sorted(dets, key=lambda d: -d["conf"])
            stats["n_topk_dropped"] += max(0, len(dets) - args.topk_per_class)
            kept_dets.extend(dets[:args.topk_per_class])

        # pass 2: lift the surviving detections
        for det in kept_dets:
            x1, y1, x2, y2 = det["box"]
            if (x2 - x1) * (y2 - y1) > args.max_box_frac * W * H:
                stats["n_lift_failed"] += 1
                continue
            if corr is None:
                stats["n_lift_failed"] += 1
                continue
            inside = ((corr["xy"][:, 0] >= x1) & (corr["xy"][:, 0] <= x2) &
                      (corr["xy"][:, 1] >= y1) & (corr["xy"][:, 1] <= y2))
            pts = corr["pts"][inside]
            if len(pts) < args.min_pts:
                stats["n_lift_failed"] += 1
                continue
            # robust depth gate: drop background bleed-through inside the box
            depth = np.linalg.norm(pts - corr["cam"], axis=1)
            med = np.median(depth)
            keep = np.abs(depth - med) <= max(0.45, 0.15 * med)
            pts = pts[keep]
            if len(pts) < args.min_pts:
                stats["n_lift_failed"] += 1
                continue
            center, size = robust_box(pts)
            # height gate is relative to the scene's own floor level: the
            # aligned frame does NOT always put the floor at z=0
            if (size.max() > args.max_extent
                    or not (floor_z - 0.3 <= center[2] <= floor_z + 3.0)
                    or np.any(center < lo_b - margin)
                    or np.any(center > hi_b + margin)):
                stats["n_lift_failed"] += 1
                continue
            stats["n_lifted"] += 1
            n_lift_frame += 1
            detections.append({"label": det["label"], "center": center,
                               "size": size, "conf": det["conf"], "frame": name,
                               "pts": pts.astype(np.float32)})
        print(f"[sweep] {name}: det2d={n_det_frame} lifted={n_lift_frame}", flush=True)

    # -- cross-frame dedupe ---------------------------------------------------
    clusters = []
    for det in sorted(detections, key=lambda d: -d["conf"]):
        placed = False
        for cl in clusters:
            if cl["label"] != det["label"]:
                continue
            if np.linalg.norm(cl["center"] - det["center"]) < args.merge_dist:
                cl["members"].append(det)
                cl["center"] = np.median(np.stack([m["center"] for m in cl["members"]]),
                                         axis=0)
                placed = True
                break
        if not placed:
            clusters.append({"label": det["label"], "center": det["center"].copy(),
                             "members": [det]})
    stats["n_after_dedupe"] = len(clusters)

    # -- min multi-view support (v2) ------------------------------------------
    n_single_view = 0
    kept_clusters = []
    for cl in clusters:
        if len({m["frame"] for m in cl["members"]}) >= args.min_views:
            kept_clusters.append(cl)
        else:
            n_single_view += 1
    stats["n_dropped_min_views"] = n_single_view

    # -- fuse cluster boxes + plausibility gate (v2) ---------------------------
    n_guard_dropped = 0
    n_implausible = 0
    candidates = []
    for cl in kept_clusters:
        # fuse the union of member correspondence points: different views cover
        # different parts of the object, so this recovers fuller extents than a
        # median over per-view partial boxes
        all_pts = np.concatenate([m["pts"] for m in cl["members"]])
        center = np.median(all_pts, axis=0)
        raw_size = np.percentile(all_pts, 95, axis=0) - np.percentile(all_pts, 5, axis=0)
        size = np.clip(raw_size, 0.05, None)
        if size.max() > args.max_extent:
            n_guard_dropped += 1
            continue
        head = head_noun(cl["label"])
        thin_dims = int((raw_size < 0.05).sum())
        if thin_dims >= 2:  # degenerate sliver of stray points, any class
            n_implausible += 1
            continue
        if head not in FURNITURE_HEADS:
            if size.max() > args.nonfurniture_max:
                n_implausible += 1
                continue
            if thin_dims >= 1 and head not in THIN_HEADS:
                n_implausible += 1
                continue
        frames_seen = sorted({m["frame"] for m in cl["members"]})
        candidates.append({
            "label": cl["label"], "center": center, "size": size,
            "conf": max(m["conf"] for m in cl["members"]),
            "n_views": len(frames_seen), "first_frame": frames_seen[0],
            "n_pts": int(len(all_pts)),
        })
    stats["n_guard_dropped_clusters"] = n_guard_dropped
    stats["n_dropped_implausible"] = n_implausible

    # -- greedy cross-class 3D NMS (v2) ----------------------------------------
    # open-vocab detectors fire several labels on one physical object; keep only
    # the highest-confidence label when 3D boxes coincide
    candidates.sort(key=lambda c: -c["conf"])
    survivors = []
    n_nms = 0
    for cand in candidates:
        aabb_c = np.stack([cand["center"] - cand["size"] / 2.0,
                           cand["center"] + cand["size"] / 2.0])
        vol_c = float(np.prod(cand["size"]))
        dup = False
        for kept in survivors:
            iou = aabb_iou(aabb_c, kept["aabb"])
            dist = float(np.linalg.norm(cand["center"] - kept["center"]))
            vol_ratio = max(vol_c, kept["vol"]) / max(min(vol_c, kept["vol"]), 1e-9)
            if iou > args.nms_iou or (dist < args.nms_center and vol_ratio < 4.0):
                dup = True
                break
        if dup:
            n_nms += 1
            continue
        cand["aabb"], cand["vol"] = aabb_c, vol_c
        survivors.append(cand)
    stats["n_dropped_nms"] = n_nms

    # -- layout suppression (layout stays authoritative for its classes) ------
    objects = []
    n_suppressed = 0
    for cand in survivors:
        suppressed = False
        for lcls, lbox in layout_boxes:
            if not same_semantic_class(cand["label"], lcls):
                continue
            inside = (np.all(cand["center"] >= lbox[0])
                      and np.all(cand["center"] <= lbox[1]))
            if inside or aabb_iou(cand["aabb"], lbox) > args.layout_iou:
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
            "n_pts": cand["n_pts"],
        })
    stats["n_suppressed_by_layout"] = n_suppressed
    stats["n_final"] = len(objects)
    stats["lift_fail_rate"] = round(
        stats["n_lift_failed"] / max(stats["n_lift_failed"] + stats["n_lifted"], 1), 4)
    stats["runtime_s"] = round(time.time() - t_start, 1)

    objects.sort(key=lambda o: (-o["conf"], o["label"]))
    payload = {
        "scene": scene,
        "sweep_version": "v2",
        "vocab_version": vocab["version"],
        "params": {
            "n_frames": args.n_frames, "chunk_size": args.chunk_size,
            "box_threshold": args.box_threshold, "text_threshold": args.text_threshold,
            "min_pts": args.min_pts, "merge_dist_m": args.merge_dist,
            "layout_iou": args.layout_iou, "max_extent_m": args.max_extent,
            "max_box_frac": args.max_box_frac,
            "min_views": args.min_views, "topk_per_class": args.topk_per_class,
            "nms_iou": args.nms_iou, "nms_center_m": args.nms_center,
            "nonfurniture_max_m": args.nonfurniture_max,
            "floor_z_m": round(floor_z, 4),
            "depth_gate": "|d - median| <= max(0.45 m, 0.15 * median)",
            "box_fit": ("per-view gate: center=median, size=p90-p10; final cluster: "
                        "union of member points, center=median, size=p95-p5 (min 0.05 m)"),
            "transform": {"recovered_scale": round(s, 6), "fit_p99_m": fit_p99},
        },
        "stats": stats,
        "objects": objects,
    }
    tmp = os.path.join(os.path.dirname(os.path.abspath(out_path)),
                       f".{os.path.basename(out_path)}.tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, out_path)
    print(f"[sweep] {scene} DONE {json.dumps(stats)}", flush=True)
    print(f"[sweep] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
