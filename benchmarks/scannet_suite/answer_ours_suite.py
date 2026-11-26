#!/usr/bin/env python3
"""SpatialMem answers on the 12-scene ScanNet suite subset (T1).

Input is our RGB-only memory of each scene (SpatialLM layout + detection
sweep + point cloud); ground-truth boxes are used for SCORING ONLY, never for
answering. Predicates use the same thresholds as the GT generator
(near 1.2 m, attach 0.6 m, on z-tolerance 0.25 m) and retrieval success uses
the same 0.5 m centre criterion as the ConceptGraphs baseline.

Cross-system parent matching: GT parents are ScanNet wall/door/window
instances ("wall#13") whose indices cannot correspond to our reconstruction.
A predicted parent counts as correct when its TYPE matches the GT parent type
and our anchor lies within 1.0 m of the GT anchor's box centre.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import difflib
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spatialmem import spatial_memory as sm  # noqa: E402
import register  # noqa: E402

try:
    from spatialmem.semantics import same_semantic_class  # synonym groups + head nouns
except Exception:  # pragma: no cover
    same_semantic_class = None

SUBSET = os.path.join(paths.SUITE_RESULTS, "eval_subset.json")
SCENES_ROOT = paths.SCENES_ROOT
GT_BOXES = paths.SCANNET_GT_BOXES
OUT = os.path.join(paths.SUITE_RESULTS, "ours_pred.json")

NEAR_THR, ATTACH_THR, ON_Z_TOL = 1.2, 0.6, 0.25
SR_RADIUS = 0.5          # same as ConceptGraphs scoring
PARENT_RADIUS = 1.0      # cross-system anchor tolerance


def norm(label):
    return label.replace("_", " ").strip().lower()


def base_label(label):
    """'wall#13' -> 'wall'; 'kitchen cabinets (the one near ...)' -> head text."""
    lab = label.split("#")[0]
    lab = lab.split("(")[0]
    return norm(lab)


SCANS = paths.SCANNET_SCANS
SUITE = ["scene0207_02", "scene0645_00", "scene0591_01", "scene0608_00",
         "scene0643_00", "scene0697_01", "scene0353_00", "scene0580_01",
         "scene0653_00", "scene0426_00", "scene0593_00", "scene0231_00"]


def load_gt_labels():
    """scene -> [(label, (cx,cy,cz)), ...] from official ScanNet annotations.

    Used only to estimate the scoring-time frame alignment.
    """
    all_boxes = json.load(open(GT_BOXES))
    out = {}
    for scene in SUITE:
        agg_path = os.path.join(SCANS, scene, scene + ".aggregation.json")
        raw = all_boxes.get("scannet/" + scene, [])
        if not os.path.isfile(agg_path) or not raw:
            continue
        try:
            groups = json.load(open(agg_path)).get("segGroups", [])
        except Exception:
            continue
        items = []
        for g in groups:
            oid = g.get("objectId")
            lab = norm(str(g.get("label", "")))
            if oid is None or oid >= len(raw) or not lab:
                continue
            if lab in ("wall", "floor", "ceiling"):
                continue
            box = raw[oid]
            items.append((lab, (box[0], box[1], box[2])))
        out[scene] = items
    return out


def all_objects(mem):
    return (list(mem.layout.boxes) + list(mem.layout.doors) +
            list(mem.layout.windows) + list(getattr(mem, "sweep", [])))


def match_objects(mem, label, fuzzy=True):
    """Memory objects for a GT label: exact, then synonym, then fuzzy.

    The fuzzy tier mirrors the CLIP-similarity fallback the ConceptGraphs
    baseline uses (it always returns its closest object rather than
    abstaining), so neither system gains an advantage from refusing to answer.
    """
    want = base_label(label)
    head = want.split()[-1] if want else ""
    objs = all_objects(mem)
    hits = []
    for o in objs:
        ol = norm(o.label)
        if ol == want or want in ol or ol in want:
            hits.append((0, o))
        elif same_semantic_class is not None and same_semantic_class(ol, want):
            hits.append((1, o))
        elif head and (ol.endswith(head) or head in ol.split()):
            hits.append((2, o))
    if hits:
        hits.sort(key=lambda t: t[0])
        return [o for _, o in hits], "exact" if hits[0][0] == 0 else "synonym"
    if not fuzzy or not objs:
        return [], "absent"
    labels = sorted({norm(o.label) for o in objs})
    near = difflib.get_close_matches(want, labels, n=1, cutoff=0.55)
    if near:
        return [o for o in objs if norm(o.label) == near[0]], "fuzzy"
    return [], "absent"


def vertical_relation(a, b):
    az0, az1 = a.z_interval()
    bz0, bz1 = b.z_interval()
    if abs(az0 - bz1) <= ON_Z_TOL and sm.rect_dist_2d(a.corners_xy(),
                                                      b.corners_xy()) < 0.1:
        return "on"
    if az0 > bz1:
        return "above"
    if az1 < bz0:
        return "below"
    return None


def predict_relation(mem, e):
    ia, ma = match_objects(mem, e["A_label"] or e["A"])
    ib, mb = match_objects(mem, e["B_label"] or e["B"])
    if not ia or not ib:
        return None, {"absent": True, "n_a": len(ia), "n_b": len(ib),
                      "match_a": ma, "match_b": mb}
    rel = e["relation_gt"]
    best = False
    for a in ia[:4]:
        for b in ib[:4]:
            if a is b:
                continue
            if rel == "near":
                holds = sm.surface_distance(a, b) < NEAR_THR
            elif rel in ("on", "above", "below"):
                holds = vertical_relation(a, b) == rel
            else:
                holds = sm.surface_distance(a, b) < NEAR_THR
            best = best or holds
    return ("yes" if best else "no"), {"n_a": len(ia), "n_b": len(ib),
                                       "match_a": ma, "match_b": mb}


def nearest_anchor(mem, obj):
    cands = [("wall", w) for w in mem.layout.walls]
    best = (None, None, 1e9)
    for d in mem.layout.doors:
        cands.append(("door", d))
    for w in mem.layout.windows:
        cands.append(("window", w))
    for kind, c in cands:
        if kind == "wall":
            mx = (c["x1"] + c["x2"]) / 2.0
            my = (c["y1"] + c["y2"]) / 2.0
            dist = math.hypot(obj.cx - mx, obj.cy - my)
            pos = (mx, my)
        else:
            dist = math.hypot(obj.cx - c.cx, obj.cy - c.cy)
            pos = (c.cx, c.cy)
        if dist < best[2]:
            best = (kind, pos, dist)
    return best


def nearest_anchor_restricted(mem, obj, kinds):
    """Nearest anchor drawn only from `kinds`.

    Restricting to doors and windows reproduces the convention of a
    conventional open-vocabulary scene graph, where background structure is
    never stored as a node, so the same memory can be scored under both
    conventions without rebuilding it.
    """
    best = (None, None, 1e9)
    cands = []
    if "wall" in kinds:
        cands += [("wall", w) for w in mem.layout.walls]
    if "door" in kinds:
        cands += [("door", d) for d in mem.layout.doors]
    if "window" in kinds:
        cands += [("window", w) for w in mem.layout.windows]
    for kind, c in cands:
        if kind == "wall":
            mx = (c["x1"] + c["x2"]) / 2.0
            my = (c["y1"] + c["y2"]) / 2.0
            dist, pos = math.hypot(obj.cx - mx, obj.cy - my), (mx, my)
        else:
            dist, pos = math.hypot(obj.cx - c.cx, obj.cy - c.cy), (c.cx, c.cy)
        if dist < best[2]:
            best = (kind, pos, dist)
    return best


HINT_RE = re.compile(
    r"\b(?:near|next to|beside|by|against)\s+the\s+([a-z][a-z _-]*?)\s*[.?]?$",
    re.I)


def disambiguate(mem, query, hits):
    """Use the relational hint in the query to choose among same-label matches.

    The query text is the input every system receives ("find the chair near the
    window"); resolving that hint against the memory is the capability the
    representation is meant to provide, so the answerer scores each candidate by
    its distance to the referenced anchor or object instead of taking the first
    label match.
    """
    if len(hits) < 2:
        return hits[0], None
    m = HINT_RE.search(query or "")
    if not m:
        return hits[0], None
    ref = base_label(m.group(1))
    refs, _ = match_objects(mem, ref, fuzzy=False)
    if ref in ("wall", "walls"):
        best, bd = None, 1e9
        for o in hits:
            _, _, d = nearest_anchor(mem, o)
            if d < bd:
                best, bd = o, d
        return (best or hits[0]), ("wall %.2fm" % bd if best else None)
    refs = [r for r in refs if r not in hits]
    if not refs:
        return hits[0], None
    best, bd = None, 1e9
    for o in hits:
        for r in refs:
            d = sm.surface_distance(o, r)
            if d < bd:
                best, bd = o, d
    return (best or hits[0]), ("%s %.2fm" % (ref, bd) if best else None)


def predict_retrieval(mem, e, gt_boxes, tf=None, use_hint=True):
    hits, mode = match_objects(mem, e["target_label"])
    det = {"n_candidates": len(hits), "match_mode": mode}
    if not hits:
        det["absent"] = True
        return None, det
    gtc = e["target_box"]["center"]
    if use_hint:
        pick, why = disambiguate(mem, e.get("query", ""), hits)
        if why:
            det["hint"] = why
    else:
        pick = hits[0]
    pred_xyz = [pick.cx, pick.cy, pick.cz]
    if tf is not None:                       # scoring-time frame alignment
        pred_xyz = [float(v) for v in register.apply(tf, pred_xyz)]
    det["pred_center"] = [round(v, 3) for v in pred_xyz]
    d = math.dist(pred_xyz, gtc)
    det["dist_to_gt_m"] = round(d, 3)
    det["sr_obj"] = d <= SR_RADIUS
    kind, raw_pos, adist = nearest_anchor(mem, pick)
    pos = raw_pos
    if tf is not None and pos is not None:
        p3 = register.apply(tf, [pos[0], pos[1], 0.0])
        pos = (float(p3[0]), float(p3[1]))
    det["parent_pred"] = kind
    gt_parent_type = base_label(e["parent_gt"])
    det["parent_gt"] = gt_parent_type
    gt_anchor = gt_boxes.get(e.get("anchor_objectId"))

    def parent_ok(k, p):
        if k is None or p is None or gt_anchor is None:
            return False
        if tf is not None:
            q = register.apply(tf, [p[0], p[1], 0.0])
            p = (float(q[0]), float(q[1]))
        return bool(k == gt_parent_type
                    and math.hypot(p[0] - gt_anchor[0], p[1] - gt_anchor[1])
                    <= PARENT_RADIUS)

    det["sr_obj_1m"] = d <= 1.0
    det["parent_correct"] = parent_ok(kind, raw_pos)
    # Same object, same scoring transform, structural layer restricted: the
    # ablation rows are therefore comparable to the row above by construction.
    k2, p2, _ = nearest_anchor_restricted(mem, pick, ("door", "window"))
    det["parent_correct_no_walls"] = parent_ok(k2, p2)
    det["parent_correct_flat"] = False
    return ("found" if det["sr_obj"] else "miss"), det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-hint", action="store_true",
                    help="ablation: ignore the relational hint in the query")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.no_sweep:
        os.environ["SPATIALMEM_NO_SWEEP"] = "1"
        sm.USE_SWEEP = False

    subset = json.load(open(SUBSET))
    all_gt = json.load(open(GT_BOXES))
    gt_labels = load_gt_labels()
    mems, out = {}, {"relation": [], "retrieval": [], "registration": {}}

    def memory(scene):
        if scene not in mems:
            mem = sm.SceneMemory(os.path.join(SCENES_ROOT, scene))
            ours = [(norm(o.label), (o.cx, o.cy, o.cz)) for o in all_objects(mem)]
            gtc = gt_labels.get(scene, [])
            tf, info = register.fit(ours, gtc)
            out["registration"][scene] = info
            mems[scene] = (mem, tf)
        return mems[scene]

    for e in subset["relation"]:
        s = e["scene"]
        mem, _ = memory(s)
        pred, det = predict_relation(mem, e)
        out["relation"].append({
            "key": e["key"], "scene": s, "answer_gt": e["answer_gt"],
            "answer_pred": pred, "correct": (pred == e["answer_gt"]),
            "relation_gt": e["relation_gt"], **det})

    for e in subset["retrieval"]:
        s = e["scene"]
        mem, tf = memory(s)
        # scannet_val_gt_box.json: per scene a list indexed by objectId,
        # each entry [cx, cy, cz, sx, sy, sz]
        raw = all_gt.get("scannet/" + s, [])
        boxes = dict(enumerate(raw)) if isinstance(raw, list) else {
            int(k): v for k, v in raw.items()}
        pred, det = predict_retrieval(mem, e, boxes, tf,
                                      use_hint=not a.no_hint)
        out["retrieval"].append({"key": e["key"], "scene": s,
                                 "target_label": e["target_label"],
                                 "pred": pred, **det})

    json.dump(out, open(a.out, "w"), indent=1)
    rel = out["relation"]
    ret = out["retrieval"]
    rel_acc = sum(r["correct"] for r in rel) / max(1, len(rel))
    sr = sum(bool(r.get("sr_obj")) for r in ret) / max(1, len(ret))
    par = sum(bool(r.get("parent_correct")) for r in ret) / max(1, len(ret))
    absent_rel = sum(bool(r.get("absent")) for r in rel)
    absent_ret = sum(bool(r.get("absent")) for r in ret)
    answered = [r for r in rel if not r.get("absent")]
    acc_ans = sum(r["correct"] for r in answered) / max(1, len(answered))
    exact = [r for r in ret if r.get("match_mode") in ("exact", "synonym")]
    sr_exact = sum(bool(r.get("sr_obj")) for r in exact) / max(1, len(exact))
    print("relation n=%d acc=%.3f | answered %d acc=%.3f | absent %d"
          % (len(rel), rel_acc, len(answered), acc_ans, absent_rel))
    print("retrieval n=%d SR_obj=%.3f parent=%.3f | label-matched %d "
          "SR=%.3f | absent %d"
          % (len(ret), sr, par, len(exact), sr_exact, absent_ret))
    reg = out["registration"]
    ok = [v for v in reg.values() if "scale" in v]
    # a fit on too few matches records no residual (seen with --no-sweep)
    residuals = sorted(v["median_residual_m"] for v in ok
                       if v.get("median_residual_m") is not None)
    print("registration: %d/%d scenes fitted, median residual %s"
          % (len(ok), len(reg),
             residuals[len(residuals) // 2] if residuals else "n/a"))
    for s, v in sorted(reg.items()):
        print("   ", s, v)
    print("->", a.out)


if __name__ == "__main__":
    main()
