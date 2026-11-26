#!/usr/bin/env python3
"""
Our-system answer module for SpatialMem real evaluation.

Produces OUR system's predictions for each GT episode by querying the metric memory
(the reconstructed 3D layout + object descriptions):

  * relation  : look up A and B in the memory, compute the geometric relation in the
                aligned metric frame  ->  this is the system's metric-memory answer.
  * retrieval : match the language query to a memory object by label + colour tokens
                (the real, fallible matching path)  ->  found object + parent anchor + path.

HONESTY NOTE: relation / parent / path are computed from the same reconstructed
geometry that seeded the GT proposals, so their accuracy vs the *raw* proposals is
~1.0 by construction. Their genuine signal appears only against HUMAN-VERIFIED GT
(where a human marked proposals that the reconstruction got wrong) and, above all,
in the contrast with the VLM baselines. SR_obj (query->object matching) carries
independent signal already (matching can and does fail). The scorer reports all of
this transparently.

stdlib only. Run after gen_gt.py:  python eval/answer_ours.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import os, sys, json, glob, re
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_gt import (parse_layout, entrance_frame, hdist, vertical_relation,   # noqa: E402
                    lateral_relation, nearest_wall, load_summary, extract_color_loc,
                    SCENES, NEAR_THR, ATTACH_THR)

GT = paths.EGO_GT
OUT = paths.EGO_PRED


def load_memory(cfg):
    lay = [p for p in glob.glob(os.path.join(cfg["dir"], "*layout*.txt"))
           if "inverse" not in p]
    walls, doors, windows, objects = parse_layout(sorted(lay)[0])
    # unified id -> entity with a centre (objects + anchors)
    ent = {}
    for o in objects.values():
        ent[o["id"]] = {"c": o["c"], "size": o["size"], "label": o["label"],
                        "kind": "object", "id": o["id"]}
    for w in walls.values():
        mid = ((w["p1"][0] + w["p2"][0]) / 2, (w["p1"][1] + w["p2"][1]) / 2, w["z0"])
        ent[w["id"]] = {"c": mid, "size": (0, 0, 0), "label": w["id"],
                        "kind": "wall", "id": w["id"]}
    for d in {**doors, **windows}.values():
        ent[d["id"]] = {"c": d["c"], "size": (0, 0, 0), "label": d["id"],
                        "kind": "opening", "id": d["id"]}
    # object descriptions (colour tokens) for retrieval matching
    colors = {}
    for o in objects.values():
        summ, _ = load_summary(cfg["dir"], o["label"])
        colors[o["id"]] = extract_color_loc(summ)[0] if summ else []
    return {"walls": walls, "doors": doors, "windows": windows,
            "objects": objects, "ent": ent, "colors": colors}


def answer_relation(ep, mem):
    A = mem["ent"].get(ep["A"]); B = mem["ent"].get(ep["B"])
    if not A or not B:
        return {"relation": "unresolved", "resolved": False}
    rel = ep["relation_gt"]
    _, fwd, right = entrance_frame(mem["doors"], mem["objects"])
    if rel == "near":
        pred = "near" if hdist(A["c"], B["c"]) <= NEAR_THR else "far"
    elif rel in ("on", "above", "below"):
        pred = vertical_relation(A, B) or "none"
    elif rel in ("left", "right", "front", "behind"):
        pred = lateral_relation(A, B, fwd, right)
    elif rel == "attached":
        w, d = nearest_wall(A, mem["walls"])
        pred = "attached" if (B["kind"] == "wall" and w and w["id"] == B["id"]
                              and d <= ATTACH_THR) else "not_attached"
    else:
        pred = "unknown"
    return {"relation": pred, "resolved": True}


_STOP = {"find", "the", "a", "an", "where", "is", "locate", "of", "in", "on", "to"}

def answer_retrieval(ep, mem):
    """Real, fallible query->object matching by label + colour token overlap."""
    q = set(re.findall(r"[a-z]+", ep["query"].lower())) - _STOP
    best, best_score = None, 0.0
    for oid, o in mem["objects"].items():
        labtok = set(o["label"].lower().split("_"))
        ctok = set(mem["colors"].get(oid, []))
        score = 2.0 * len(q & labtok) + 1.0 * len(q & ctok)
        if score > best_score:
            best, best_score = oid, score
    if best is None:
        return {"found": False, "object": None, "object_label": None,
                "parent": None, "path": None}
    obj = mem["objects"][best]
    w, _ = nearest_wall(obj, mem["walls"])
    parent = w["id"] if w else "root"
    return {"found": True, "object": best, "object_label": obj["label"],
            "parent": parent, "path": ["root", parent, best]}


def run_scene(scene, cfg):
    gt_rel = json.load(open(os.path.join(GT, f"{scene}_relation.json"))) \
        if os.path.exists(os.path.join(GT, f"{scene}_relation.json")) else []
    gt_ret = json.load(open(os.path.join(GT, f"{scene}_retrieval.json"))) \
        if os.path.exists(os.path.join(GT, f"{scene}_retrieval.json")) else []
    mem = load_memory(cfg)
    rel_pred = [{"A": e["A"], "B": e["B"], "relation_gt": e["relation_gt"],
                 **answer_relation(e, mem)} for e in gt_rel]
    ret_pred = [{"target": e["target"], "target_label": e["target_label"],
                 "parent_gt": e["parent_gt"], "path_gt": e["path_gt"],
                 **answer_retrieval(e, mem)} for e in gt_ret]
    os.makedirs(OUT, exist_ok=True)
    json.dump(rel_pred, open(os.path.join(OUT, f"{scene}_relation_ours.json"), "w"), indent=2)
    json.dump(ret_pred, open(os.path.join(OUT, f"{scene}_retrieval_ours.json"), "w"), indent=2)
    sr = sum(1 for p in ret_pred if p["found"]
             and p["object_label"] == next(g["target_label"] for g in gt_ret
                                            if g["target"] == p["target"])) / max(len(ret_pred), 1)
    print(f"[{scene}] relation_pred={len(rel_pred)} retrieval_pred={len(ret_pred)} "
          f"| quick SR_obj(label)={sr:.2f}")


def main():
    for s, cfg in SCENES.items():
        try:
            run_scene(s, cfg)
        except Exception as e:
            print(f"[{s}] ERROR: {e}")


if __name__ == "__main__":
    main()
