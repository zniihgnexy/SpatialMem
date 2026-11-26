#!/usr/bin/env python3
"""Answer ScanNet-suite episodes from a ConceptGraphs object map.

Same hybrid pattern as our system's answering head: deterministic geometry on
the object map.  Predicate geometry (near/on/above/below) is copied verbatim
from the GT generator (benchmarks/scannet_suite/gen_gt_scannet.py) and evaluated on
ConceptGraphs' PREDICTED boxes.

Relation probes : match A and B labels to CG objects -> predicate_state -> yes/no.
                  If either operand is unmatched, answer "no" (cannot verify).
Retrieval       : match target_label to a CG object; SR_obj = predicted centre
                  within 0.5 m of GT box centre.  Parent = nearest structural
                  CG object (door/window/doorframe) within NEAR_THR, else
                  "room".  ConceptGraphs has no wall concept (background is
                  skipped, as in official CG), so wall parents - 93% of GT
                  parents - are unreachable: Acc_parent is reported honestly
                  as that capability gap.

Label matching  : exact scannet200 label match first; CLIP text->object-feature
                  fallback otherwise.  Ambiguity between same-class instances
                  is resolved with the episode's own hint phrase
                  ("the one near the X" / "against the wall"), mirroring how
                  the GT generator disambiguated instances.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import os
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

# ---- thresholds: identical to GT generator ----
NEAR_THR = 1.2
ATTACH_THR = 0.6
ON_Z_TOL = 0.25

CLIP_FALLBACK_MIN_SIM = 0.22
STRUCTURAL_CLASSES = ("door", "window", "doorframe")
SR_OBJ_RADIUS = 0.5


# --------------------------------------------------------------------------
# geometry: verbatim from suite/gen_gt_scannet.py
def hdist(a, b):
    return math.hypot(a["center"][0] - b["center"][0],
                      a["center"][1] - b["center"][1])


def z_extent(e):
    cz, sz = e["center"][2], e["size"][2]
    return cz - sz / 2, cz + sz / 2


def xy_overlap(a, b):
    ox = (a["size"][0] + b["size"][0]) / 2 - abs(a["center"][0] - b["center"][0])
    oy = (a["size"][1] + b["size"][1]) / 2 - abs(a["center"][1] - b["center"][1])
    return ox, oy


def vertical_relation(a, b):
    ox, oy = xy_overlap(a, b)
    if ox < 0 or oy < 0:
        return None
    ab, at = z_extent(a)
    bb, bt = z_extent(b)
    if abs(ab - bt) <= ON_Z_TOL:
        return "on"
    if ab >= bt - ON_Z_TOL:
        return "above"
    if at <= bb + ON_Z_TOL:
        return "below"
    return None


def predicate_state(a, b, pred):
    if pred == "near":
        d = hdist(a, b)
        return d <= NEAR_THR, abs(d - NEAR_THR)
    ab, at = z_extent(a)
    bb, bt = z_extent(b)
    dz_on = ab - bt
    truth = vertical_relation(a, b) == pred
    return truth, 0.0


# --------------------------------------------------------------------------
class CGMap:
    def __init__(self, map_dir, scene, device="cpu"):
        data = json.load(open(Path(map_dir) / f"{scene}_objects.json"))
        self.objects = data["objects"]
        fts = np.load(Path(map_dir) / f"{scene}_clip.npz")
        self.clip = {int(k): fts[k] for k in fts.files}
        self.by_label = {}
        for o in self.objects:
            self.by_label.setdefault(o["label"], []).append(o)
        self._device = device
        self._clip_model = None
        self._text_cache = {}

    def _lazy_clip(self):
        if self._clip_model is None:
            import torch
            import open_clip

            model, _, _ = open_clip.create_model_and_transforms(
                "ViT-B-32", "laion2b_s34b_b79k"
            )
            self._clip_model = model.to(self._device).eval()
            self._tokenizer = open_clip.get_tokenizer("ViT-B-32")
            self._torch = torch
        return self._clip_model

    def text_embed(self, text):
        if text not in self._text_cache:
            model = self._lazy_clip()
            with self._torch.no_grad():
                tok = self._tokenizer([f"a photo of a {text}"]).to(self._device)
                ft = model.encode_text(tok).float().cpu().numpy()[0]
            self._text_cache[text] = ft / (np.linalg.norm(ft) + 1e-8)
        return self._text_cache[text]

    def candidates(self, base_label):
        """(candidates, mode): exact label match, else CLIP text->image top-1."""
        cands = self.by_label.get(base_label, [])
        if cands:
            return cands, "exact"
        if not self.objects:
            return [], "none"
        t = self.text_embed(base_label)
        sims = [(float(np.dot(t, self.clip[o["id"]])), o) for o in self.objects]
        sims.sort(key=lambda x: -x[0])
        if sims[0][0] >= CLIP_FALLBACK_MIN_SIM:
            return [sims[0][1]], "clip"
        return [], "none"

    def centroid_xy(self):
        cs = np.array([o["center"][:2] for o in self.objects])
        return cs.mean(axis=0) if len(cs) else np.zeros(2)


HINT_RE = re.compile(r"\(the one (near|against) the (.+?)\)")
QUERY_HINT_RE = re.compile(
    r"(?:near|against|next to|by|beside|under|on) the ([a-z][a-z '\-]*?)\s*[.?!]?$"
)


def parse_hint(label, query=None):
    m = HINT_RE.search(label)
    if m:
        return m.group(2).strip()
    if query:
        m = QUERY_HINT_RE.search(query.lower())
        if m:
            return m.group(1).strip()
    return None


def base_of(label):
    return label.split("(")[0].strip()


def disambiguate(cands, hint, cg):
    """Pick one candidate deterministically; returns (obj, how)."""
    if not cands:
        return None, "unmatched"
    if len(cands) == 1:
        return cands[0], "single"
    if hint == "wall":
        # CG maps no walls; boundary proxy = farthest from map centroid
        c = cg.centroid_xy()
        best = max(cands, key=lambda o: (o["center"][0] - c[0]) ** 2 + (o["center"][1] - c[1]) ** 2)
        return best, "wall_proxy"
    if hint:
        anchors = cg.by_label.get(hint, [])
        if anchors:
            best = min(
                cands,
                key=lambda o: min(hdist(o, a) for a in anchors),
            )
            return best, "hint_anchor"
    best = max(cands, key=lambda o: o["n_detections"])
    return best, "most_detected"


def match_entity(cg, label, query=None):
    base = base_of(label)
    hint = parse_hint(label, query)
    cands, mode = cg.candidates(base)
    obj, how = disambiguate(cands, hint, cg)
    return obj, f"{mode}/{how}"


def predict_parent(cg, obj):
    """Nearest structural CG object within NEAR_THR, else 'room'."""
    best, best_d = None, float("inf")
    for cls in STRUCTURAL_CLASSES:
        for a in cg.by_label.get(cls, []):
            d = hdist(obj, a)
            if d < best_d:
                best, best_d = a, d
    if best is not None and best_d <= NEAR_THR:
        label = best["label"]
        return "door" if label == "doorframe" else label
    return "room"


# --------------------------------------------------------------------------
def answer_relations(cg, episodes):
    recs = []
    for ep in episodes:
        a, mode_a = match_entity(cg, ep["A_label"], ep.get("query"))
        b, mode_b = match_entity(cg, ep["B_label"], ep.get("query"))
        matched = a is not None and b is not None
        if matched:
            truth, _ = predicate_state(
                {"center": a["center"], "size": a["size"]},
                {"center": b["center"], "size": b["size"]},
                ep["relation_gt"],
            )
            pred = "yes" if truth else "no"
        else:
            pred = "no"
        recs.append(
            {
                "query": ep["query"],
                "relation_gt": ep["relation_gt"],
                "answer_gt": ep["answer_gt"],
                "answer_pred": pred,
                "correct": pred == ep["answer_gt"],
                "matched_both": matched,
                "match_A": mode_a,
                "match_B": mode_b,
                "A_label": ep["A_label"],
                "B_label": ep["B_label"],
            }
        )
    return recs


def answer_retrieval(cg, episodes):
    recs = []
    for ep in episodes:
        obj, mode = match_entity(cg, ep["target_label"], ep.get("query"))
        gt_c = np.array(ep["target_box"]["center"])
        if obj is not None:
            d = float(np.linalg.norm(np.array(obj["center"]) - gt_c))
            sr = d <= SR_OBJ_RADIUS
            parent_pred = predict_parent(cg, obj)
        else:
            d, sr, parent_pred = None, False, "room"
        parent_gt = ep["parent_gt"].split("#")[0]
        recs.append(
            {
                "query": ep["query"],
                "target_label": ep["target_label"],
                "query_kind": ep.get("query_kind"),
                "match_mode": mode,
                "pred_center": obj["center"] if obj else None,
                "pred_label": obj["label"] if obj else None,
                "dist_to_gt_m": round(d, 3) if d is not None else None,
                "sr_obj": bool(sr),
                "parent_gt": parent_gt,
                "parent_pred": parent_pred,
                "parent_correct": parent_pred == parent_gt,
            }
        )
    return recs


def summarize(scene, rel_recs, ret_recs, cg, gt_dir):
    n_rel = len(rel_recs)
    matched = [r for r in rel_recs if r["matched_both"]]
    pos = [r for r in rel_recs if r["answer_gt"] == "yes"]
    neg = [r for r in rel_recs if r["answer_gt"] == "no"]
    sr = [r for r in ret_recs if r["sr_obj"]]
    found = [r for r in ret_recs if r["pred_center"] is not None]
    dists = [r["dist_to_gt_m"] for r in found]
    n_gt_instances = None
    summary_path = Path(gt_dir) / "summary.json"
    if summary_path.exists():
        s = json.load(open(summary_path))
        n_gt_instances = s.get("scenes", {}).get(scene, {}).get("n_instances")

    def acc(rs):
        return round(sum(r["correct"] for r in rs) / len(rs), 4) if rs else None

    return {
        "scene": scene,
        "coverage": {
            "n_cg_objects": len(cg.objects),
            "n_gt_instances": n_gt_instances,
        },
        "relation": {
            "n": n_rel,
            "acc": acc(rel_recs),
            "acc_pos": acc(pos),
            "acc_neg": acc(neg),
            "both_matched_rate": round(len(matched) / n_rel, 4) if n_rel else None,
            "acc_when_matched": acc(matched),
        },
        "retrieval": {
            "n": len(ret_recs),
            "sr_obj": round(len(sr) / len(ret_recs), 4) if ret_recs else None,
            "match_rate": round(len(found) / len(ret_recs), 4) if ret_recs else None,
            "mean_dist_when_matched_m": round(float(np.mean(dists)), 3) if dists else None,
            "median_dist_when_matched_m": round(float(np.median(dists)), 3) if dists else None,
            "acc_parent": round(
                sum(r["parent_correct"] for r in ret_recs) / len(ret_recs), 4
            )
            if ret_recs
            else None,
            "parent_room_rate": round(
                sum(r["parent_pred"] == "room" for r in ret_recs) / len(ret_recs), 4
            )
            if ret_recs
            else None,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--map_dir", default=os.path.join(paths.CG, "maps"))
    ap.add_argument("--gt_dir", default=paths.SUITE_GT)
    ap.add_argument("--out_dir", default=os.path.join(paths.CG, "answers"))
    ap.add_argument("--device", default="cpu", help="device for CLIP text fallback")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cg = CGMap(args.map_dir, args.scene, device=args.device)
    rel_eps = json.load(open(Path(args.gt_dir) / f"{args.scene}_relation.json"))
    ret_eps = json.load(open(Path(args.gt_dir) / f"{args.scene}_retrieval.json"))

    rel_recs = answer_relations(cg, rel_eps)
    ret_recs = answer_retrieval(cg, ret_eps)
    metrics = summarize(args.scene, rel_recs, ret_recs, cg, args.gt_dir)

    with open(out_dir / f"{args.scene}_relation_pred.json", "w") as f:
        json.dump(rel_recs, f, indent=1)
    with open(out_dir / f"{args.scene}_retrieval_pred.json", "w") as f:
        json.dump(ret_recs, f, indent=1)
    with open(out_dir / f"{args.scene}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)

    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
