#!/usr/bin/env python3
"""
Independent ground-truth episode generator for the ScanNet suite.

ANTI-CIRCULARITY: all geometry and labels come from OFFICIAL ScanNet annotations,
fully independent of our reconstruction pipeline:
  * instance labels : <data>/scannet/scans/<scene>/<scene>.aggregation.json
  * per-instance 3D AABBs : scannet_val_gt_box.json["scannet/<scene>"][objectId]
    = [cx, cy, cz, sx, sy, sz]  (Video-3D-LLM preprocessing of the official meshes)

Box-source validation (2026-08-10): scannet_val_gt_box.json boxes are byte-identical
(max |delta| = 0.0) to the AABBs in pcd_with_object_aabbs/val/<scene>.pth
(aabb_corner_xyz min/max), objectId-indexed; objectIds are contiguous 0..N-1 and match
aggregation.json segGroups for all 12 suite scenes. Coordinates are ALREADY
axis-aligned (floor at z ~ 0, walls axis-parallel thin boxes). The generator
re-verifies contiguity and alignment per scene; if the alignment sanity check fails,
posed_images/<scene>/axis_align_matrix.txt is applied to the box corners and the
check re-run (status recorded in summary.json).

Episode schemas mirror eval/gen_gt.py (same thresholds NEAR_THR=1.2, ATTACH_THR=0.6,
ON_Z_TOL=0.25; same file names <scene>_{relation,retrieval,description}.json +
<scene>_verify.csv with identical CSV columns) so eval/answer_ours.py,
eval/run_baselines.py and eval/score*.py can consume the files. Additions on top of
the reference schema (extra keys are ignored by the existing consumers):
  * relation episodes are BALANCED yes/no probes over the viewpoint-invariant
    predicates near/on/above/below: `relation_gt` is the PROBED predicate and
    `answer_gt` ("yes"/"no") states whether it holds; 50% true / 50% hard-negative
    (same pair with a wrong predicate, or near-threshold pairs). `margin_m` records
    the geometric distance to the decision threshold; candidates with
    margin < 0.15 m are excluded as ambiguous (counts in summary.json).
  * retrieval episodes carry `target_box` and a 4-level `path_gt`
    [scene, room, nearest structural anchor (wall/door/window), object].
    Referential uniqueness is verified programmatically with a +/-0.15 m robustness
    band (exactly one instance matches the query semantics; all competitors are at
    least 0.15 m outside the threshold); non-unique candidates are dropped.
  * description episodes have color_gt=[] / attribute=None / needs_human_label=True
    (ScanNet GT has no colour; a human fills it during the verify.csv audit).
  * every episode carries provenance (source="scannet_official", scene, objectIds)
    and an `answerable_scannet200` flag (label in the scannet200 detector vocab).

DETERMINISM: seed 42, namespaced per scene/task via random.Random(f"42|<scene>|<task>")
(string seeds are SHA-512 hashed -> stable across runs and platforms). No timestamps
in outputs. stdlib + numpy only.

Usage (CPU-only; nice it on the shared machine):
  nice -n 10 python \
      suite/gen_gt_scannet.py
  ... --scenes scene0207_02 scene0645_00     # subset
  ... --out <work>/gt      # default output dir
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import csv
import json
import math
import os
import random
from collections import Counter, defaultdict
from itertools import combinations

# ----------------------------------------------------------------------------
# thresholds — MUST match eval/gen_gt.py
NEAR_THR = 1.2        # metres, centre-to-centre horizontal
ATTACH_THR = 0.6      # metres, object-centre to wall footprint
ON_Z_TOL = 0.25       # metres, bottom-of-A vs top-of-B
AMBIG_MARGIN = 0.15   # metres, |margin| below this -> excluded as ambiguous
NEAR_MISS_MAX = 2.4   # metres, hard "near" negatives: NEAR_THR+band < d <= this
SEED = 42

REL_PER_SIDE = 50          # 50 true + 50 false ~= 100 relation probes / scene
REL_VERT_QUOTA = 25        # prefer scarce on/above/below positives
REL_ANCHOR_QUOTA = 10      # prefer object-to-door/window positives
REL_WRONGPRED_QUOTA = 25   # wrong-predicate hard negatives before near-miss fill
RET_TARGET = 100
RET_EXPR_PER_OBJ = 3
DESC_TARGET = 40
VERIFY_FRACTION = 0.20

SCANS = paths.SCANNET_SCANS
BOX_JSON = paths.SCANNET_GT_BOXES
POSED = paths.SCANNET_POSED
VOCAB_FILE = paths.SCANNET200_CLASSES
SELECTION_JSON = paths.SCENE_SELECTION
DEFAULT_OUT = paths.SUITE_GT

STRUCTURAL_EXCLUDE = {"wall", "floor", "ceiling"}  # never in the object pool
ANCHOR_LABELS = {"wall", "door", "window"}         # anchors (door/window kept as entities)
GENERIC_LABELS = {"object"}                        # unnameable -> excluded from pool
MIN_BOX_DIM = 0.005                                # metres, degenerate-box filter

# wrong-predicate hard negatives: probes that stay colloquially unambiguous
# (deliberately NOT probing "above" on an "on" pair: colloquial "above" includes "on")
ALLOWED_WRONG = {"near": ("on", "above", "below"),
                 "on": ("below",),
                 "above": ("below", "on"),
                 "below": ("above", "on")}

# raw ScanNet label -> scannet200 vocab synonym (morphological quirks only)
SYNONYMS = {"refridgerator": "refrigerator"}


# ----------------------------------------------------------------------------
# loading + alignment
def load_instances(scene, box_db):
    agg_path = os.path.join(SCANS, scene, f"{scene}.aggregation.json")
    with open(agg_path) as f:
        agg = json.load(f)
    boxes = box_db[f"scannet/{scene}"]
    groups = sorted(agg["segGroups"], key=lambda g: g["objectId"])
    ids = [g["objectId"] for g in groups]
    if ids != list(range(len(boxes))):
        raise RuntimeError(f"{scene}: objectIds not contiguous 0..{len(boxes)-1}; "
                           f"cannot index scannet_val_gt_box.json safely")
    inst = []
    for g in groups:
        b = boxes[g["objectId"]]
        inst.append({"objectId": g["objectId"],
                     "raw_label": g["label"].strip().lower(),
                     "center": [float(b[0]), float(b[1]), float(b[2])],
                     "size": [max(float(b[3]), 0.0), max(float(b[4]), 0.0),
                              max(float(b[5]), 0.0)]})
    return inst


def alignment_ok(inst):
    """Sanity check: floor near z=0 and walls thin along one horizontal axis."""
    floors = [i for i in inst if i["raw_label"] == "floor"]
    walls = [i for i in inst if i["raw_label"] == "wall"]
    ok_floor = True
    if floors:
        zmin = min(i["center"][2] - i["size"][2] / 2 for i in floors)
        ok_floor = abs(zmin) <= 0.35
    ok_wall = True
    if len(walls) >= 2:
        thin = sorted(min(w["size"][0], w["size"][1]) for w in walls)
        ok_wall = thin[len(thin) // 2] <= 0.45  # median thin dimension
    return ok_floor and ok_wall


def apply_axis_align(inst, scene):
    """Fallback: transform AABB corners by the official axis_align matrix, re-AABB."""
    import numpy as np
    m = np.loadtxt(os.path.join(POSED, scene, "axis_align_matrix.txt")).reshape(4, 4)
    out = []
    for i in inst:
        c, s = i["center"], i["size"]
        corners = np.array([[c[0] + dx * s[0] / 2, c[1] + dy * s[1] / 2,
                             c[2] + dz * s[2] / 2, 1.0]
                            for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)])
        t = (m @ corners.T).T[:, :3]
        mn, mx = t.min(0), t.max(0)
        j = dict(i)
        j["center"] = [float(x) for x in (mn + mx) / 2]
        j["size"] = [float(x) for x in (mx - mn)]
        out.append(j)
    return out


# ----------------------------------------------------------------------------
# entities: object pool + anchors, indexed ids for duplicate labels
def slug(label):
    return label.replace(" ", "_")


def assign_ids(inst):
    by_label = defaultdict(list)
    for i in inst:
        by_label[i["raw_label"]].append(i)
    for lab in sorted(by_label):
        items = sorted(by_label[lab], key=lambda x: x["objectId"])
        for k, it in enumerate(items, 1):
            it["id"] = slug(lab) if len(items) == 1 else f"{slug(lab)}#{k}"
    return by_label


def build_entities(inst):
    assign_ids(inst)
    anchors = [i for i in inst if i["raw_label"] in ANCHOR_LABELS]
    excluded = {"structural": 0, "generic": 0, "degenerate": 0}
    pool = []
    for i in inst:
        if i["raw_label"] in STRUCTURAL_EXCLUDE or i["raw_label"] in ANCHOR_LABELS:
            excluded["structural"] += 1
            continue
        if i["raw_label"] in GENERIC_LABELS:
            excluded["generic"] += 1
            continue
        if min(i["size"]) <= MIN_BOX_DIM:
            excluded["degenerate"] += 1
            continue
        pool.append(i)
    pool.sort(key=lambda x: x["id"])
    anchors.sort(key=lambda x: x["id"])
    return pool, anchors, excluded


# ----------------------------------------------------------------------------
# geometry (semantics verbatim from eval/gen_gt.py, margins added)
def hdist(a, b):
    return math.hypot(a["center"][0] - b["center"][0],
                      a["center"][1] - b["center"][1])


def z_extent(e):
    cz, sz = e["center"][2], e["size"][2]
    return cz - sz / 2, cz + sz / 2


def xy_overlap(a, b):
    """Per-axis footprint overlap depth (positive) or gap (negative)."""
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
        return "on"       # A rests on top of B
    if ab >= bt - ON_Z_TOL:
        return "above"
    if at <= bb + ON_Z_TOL:
        return "below"
    return None


def predicate_state(a, b, pred):
    """(truth, margin): margin = metres to the decision boundary (L-inf for false)."""
    if pred == "near":
        d = hdist(a, b)
        return d <= NEAR_THR, abs(d - NEAR_THR)
    ox, oy = xy_overlap(a, b)
    ab, at = z_extent(a)
    bb, bt = z_extent(b)
    dz_on = ab - bt
    truth = vertical_relation(a, b) == pred
    if pred == "on":
        if truth:
            return True, min(ON_Z_TOL - abs(dz_on), ox, oy)
        deficits = [max(0.0, abs(dz_on) - ON_Z_TOL), max(0.0, -ox), max(0.0, -oy)]
        return False, max(deficits)
    if pred == "above":
        if truth:
            return True, min(dz_on - ON_Z_TOL, ox, oy)
        deficits = [max(0.0, ON_Z_TOL - dz_on), max(0.0, -ox), max(0.0, -oy)]
        return False, max(deficits)
    if pred == "below":
        m1 = (-dz_on) - ON_Z_TOL          # need bottom-A well below top-B... (dz_on < -tol)
        m2 = (bb + ON_Z_TOL) - at         # need top-A below bottom-B + tol
        if truth:
            return True, min(m1, m2, ox, oy)
        deficits = [max(0.0, -m1), max(0.0, -m2), max(0.0, -ox), max(0.0, -oy)]
        return False, max(deficits)
    raise ValueError(pred)


def center_to_box_xy(o, w):
    """Object-centre to anchor footprint distance in the floor plane
    (analogue of eval/gen_gt.py nearest_wall point-to-segment distance)."""
    px, py = o["center"][0], o["center"][1]
    dx = max(w["center"][0] - w["size"][0] / 2 - px, 0.0,
             px - (w["center"][0] + w["size"][0] / 2))
    dy = max(w["center"][1] - w["size"][1] / 2 - py, 0.0,
             py - (w["center"][1] + w["size"][1] / 2))
    return math.hypot(dx, dy)


def aabb_gap_3d(a, b):
    """3D box-to-box gap distance (0 when boxes touch/overlap)."""
    g2 = 0.0
    for k in range(3):
        gap = abs(a["center"][k] - b["center"][k]) - (a["size"][k] + b["size"][k]) / 2
        if gap > 0:
            g2 += gap * gap
    return math.sqrt(g2)


def nearest_anchor(o, anchors):
    best, bd = None, float("inf")
    for a in anchors:
        d = aabb_gap_3d(o, a)
        if d < bd or (d == bd and best is not None and a["id"] < best["id"]):
            best, bd = a, d
    return best, bd


# ----------------------------------------------------------------------------
# referring expressions (programmatic referential uniqueness, +/- band robust)
def unique_match(items, hints, dist_fn, thr, band=AMBIG_MARGIN):
    """The single item within thr-band of ANY hint, all competitors >= thr+band.
    Returns (item, None) or (None, reason in {nomatch, nonunique, ambiguous})."""
    dmin = [min(dist_fn(o, h) for h in hints) for o in items]
    inside = [i for i, d in enumerate(dmin) if d <= thr - band]
    if len(inside) > 1:
        return None, "nonunique"
    if not inside:
        return None, "nomatch"
    if any(d < thr + band for i, d in enumerate(dmin) if i != inside[0]):
        return None, "ambiguous"
    return items[inside[0]], None


def build_expressions(pool, anchors):
    """Per-object uniquely-referring expressions.
    expr = {"text","noun","kind","labels"}; ordered by preference."""
    by_label = defaultdict(list)
    for o in pool:
        by_label[o["raw_label"]].append(o)
    anchors_by = defaultdict(list)
    for a in anchors:
        anchors_by[a["raw_label"]].append(a)
    exprs = defaultdict(list)
    dropped = Counter()

    def add(obj, base, qual, kind, labels):
        text = f"the {base}" if qual is None else f"the {base} {qual}"
        noun = base if qual is None else f"{base} (the one {qual})"
        exprs[obj["id"]].append({"text": text, "noun": noun, "base": base,
                                 "qual": qual, "kind": kind, "labels": labels})

    for lab in sorted(by_label):
        items = by_label[lab]
        if len(items) == 1:
            add(items[0], lab, None, "label_unique", [lab])
    for lab in sorted(by_label):                       # "the X against the wall"
        items = by_label[lab]
        if anchors_by["wall"]:
            m, why = unique_match(items, anchors_by["wall"], center_to_box_xy,
                                  ATTACH_THR)
            if m is not None:
                add(m, lab, "against the wall", "against_wall", [lab, "wall"])
            elif why in ("nonunique", "ambiguous"):
                dropped[why] += 1
    for alab in ("door", "window"):                    # "the X near the door/window"
        if not anchors_by[alab]:
            continue
        for lab in sorted(by_label):
            m, why = unique_match(by_label[lab], anchors_by[alab], hdist, NEAR_THR)
            if m is not None:
                add(m, lab, f"near the {alab}", "near_anchor", [lab, alab])
            elif why in ("nonunique", "ambiguous"):
                dropped[why] += 1
    for lab in sorted(by_label):                       # "the X near the Y"
        for hlab in sorted(by_label):
            if hlab == lab:
                continue
            m, why = unique_match(by_label[lab], by_label[hlab], hdist, NEAR_THR)
            if m is not None:
                add(m, lab, f"near the {hlab}", "near_object", [lab, hlab])
            elif why in ("nonunique", "ambiguous"):
                dropped[why] += 1

    kind_rank = {"label_unique": 0, "against_wall": 1, "near_anchor": 2,
                 "near_object": 3}
    for oid in exprs:
        exprs[oid].sort(key=lambda e: (kind_rank[e["kind"]], e["text"]))
    return exprs, dropped


def anchor_phrases(anchors, pool):
    """Referring phrase for door/window anchors used as relation operands."""
    by_label = defaultdict(list)
    for a in anchors:
        if a["raw_label"] in ("door", "window"):
            by_label[a["raw_label"]].append(a)
    pool_by = defaultdict(list)
    for o in pool:
        pool_by[o["raw_label"]].append(o)
    phrases = {}
    for alab in sorted(by_label):
        items = by_label[alab]
        if len(items) == 1:
            phrases[items[0]["id"]] = {"noun": alab, "labels": [alab]}
            continue
        for hlab in sorted(pool_by):                   # "the door near the fridge"
            if len(pool_by[hlab]) != 1:
                continue
            m, why = unique_match(items, pool_by[hlab], hdist, NEAR_THR)
            if m is not None and m["id"] not in phrases:
                phrases[m["id"]] = {"noun": f"{alab} (the one near the {hlab})",
                                    "labels": [alab, hlab]}
    return phrases


# ----------------------------------------------------------------------------
# answerability vs scannet200 detector vocabulary
def load_vocab():
    with open(VOCAB_FILE) as f:
        return {l.strip().lower() for l in f if l.strip()}


def label_answerable(label, vocab):
    l = label.strip().lower()
    cands = [l, SYNONYMS.get(l, l)]
    if l.endswith("es"):
        cands.append(l[:-2])
    if l.endswith("s"):
        cands.append(l[:-1])
    return any(c in vocab for c in cands)


def labels_answerable(labels, vocab):
    return all(label_answerable(l, vocab) for l in labels)


# ----------------------------------------------------------------------------
# episode builders
def prov(scene, *entities):
    return {"aggregation": f"{scene}.aggregation.json",
            "box_source": f"scannet_val_gt_box.json[scannet/{scene}] "
                          "(objectId-indexed; == pcd_with_object_aabbs AABBs)",
            "objectIds": [e["objectId"] for e in entities]}


def rel_episode(scene, a, b, a_noun, b_noun, a_labels, b_labels, pred, truth,
                margin, probe_type, vocab, dist=None):
    q = f"Is the {a_noun} {pred} the {b_noun}?"
    yn = "yes" if truth else "no"
    stmt = (f"Yes — the {a_noun} is {pred} the {b_noun}." if truth else
            f"No — the {a_noun} is not {pred} the {b_noun}.")
    return {"task": "relation", "scene": scene,
            "A": a["id"], "A_label": a_noun, "B": b["id"], "B_label": b_noun,
            "relation_gt": pred, "query": q,
            "answer_gt": yn, "gt_answer": stmt,
            "probe_type": probe_type,
            "dist_m": None if dist is None else round(dist, 2),
            "margin_m": round(margin, 3),
            "needs_verify": False,
            "answerable_scannet200": labels_answerable(set(a_labels) | set(b_labels),
                                                       vocab),
            "A_raw_label": a["raw_label"], "B_raw_label": b["raw_label"],
            "A_objectId": a["objectId"], "B_objectId": b["objectId"],
            "source": "scannet_official", "provenance": prov(scene, a, b)}


def gen_relation(scene, pool, anchors, exprs, aphrases, vocab, stats):
    rng = random.Random(f"{SEED}|{scene}|relation")
    referable = [o for o in pool if exprs.get(o["id"])]
    noun = {o["id"]: exprs[o["id"]][0]["noun"] for o in referable}
    nlabels = {o["id"]: exprs[o["id"]][0]["labels"] for o in referable}
    ref_anchors = [a for a in anchors if a["id"] in aphrases]
    excluded = 0
    pos_near, pos_vert, pos_anchor = [], [], []
    neg_miss, neg_wrong = [], []

    # ---- object-object candidates
    for a, b in combinations(referable, 2):            # referable is id-sorted
        truth, margin = predicate_state(a, b, "near")
        d = hdist(a, b)
        if truth:
            if margin >= AMBIG_MARGIN:
                pos_near.append(("near", a, b, margin, d))
            else:
                excluded += 1
        else:
            if margin < AMBIG_MARGIN:
                excluded += 1
            elif d <= NEAR_MISS_MAX:
                neg_miss.append(("near", a, b, margin, d))
        r = vertical_relation(a, b)
        if r is None:
            r2 = vertical_relation(b, a)
            if r2 is not None:
                a2, b2, r = b, a, r2
        else:
            a2, b2 = a, b
        if r is not None:
            truth, margin = predicate_state(a2, b2, r)
            if margin >= AMBIG_MARGIN:
                pos_vert.append((r, a2, b2, margin, None))
            else:
                excluded += 1

    # ---- object-to-door/window candidates
    for o in referable:
        for anc in ref_anchors:
            truth, margin = predicate_state(o, anc, "near")
            d = hdist(o, anc)
            if truth:
                if margin >= AMBIG_MARGIN:
                    pos_anchor.append(("near", o, anc, margin, d))
                else:
                    excluded += 1
            else:
                if margin < AMBIG_MARGIN:
                    excluded += 1
                elif d <= NEAR_MISS_MAX:
                    neg_miss.append(("near", o, anc, margin, d))
            for r in ("above", "below"):
                truth, margin = predicate_state(o, anc, r)
                if truth:
                    if margin >= AMBIG_MARGIN:
                        pos_anchor.append((r, o, anc, margin, None))
                    else:
                        excluded += 1

    # ---- wrong-predicate hard negatives from true pairs
    for pred, a, b, _, _ in pos_near + pos_vert + pos_anchor:
        is_anchor = b["raw_label"] in ANCHOR_LABELS
        for q in ALLOWED_WRONG[pred]:
            if is_anchor and q == "on":
                continue                                # "on the door/window" nonsense
            truth, margin = predicate_state(a, b, q)
            if truth:
                continue                                # true elsewhere, not a negative
            if margin < AMBIG_MARGIN:
                excluded += 1
                continue
            neg_wrong.append((q, a, b, margin, None, pred))

    def take(cands, k):
        c = list(cands)
        rng.shuffle(c)
        return c[:max(k, 0)]

    n_pos_all = len(pos_near) + len(pos_vert) + len(pos_anchor)
    n_neg_all = len(neg_miss) + len(neg_wrong)
    k = min(REL_PER_SIDE, n_pos_all, n_neg_all)

    sel_pos = take(pos_vert, min(REL_VERT_QUOTA, k))
    sel_pos += take(pos_anchor, min(REL_ANCHOR_QUOTA, k - len(sel_pos)))
    sel_pos += take(pos_near, k - len(sel_pos))
    if len(sel_pos) < k:
        used = {id(c) for c in sel_pos}
        left = [c for c in pos_vert + pos_anchor + pos_near if id(c) not in used]
        sel_pos += take(left, k - len(sel_pos))

    sel_neg = take(neg_wrong, min(REL_WRONGPRED_QUOTA, k))
    sel_neg += take(neg_miss, k - len(sel_neg))
    if len(sel_neg) < k:
        used = {id(c) for c in sel_neg}
        left = [c for c in neg_wrong + neg_miss if id(c) not in used]
        sel_neg += take(left, k - len(sel_neg))

    def operand(e):
        if e["raw_label"] in ANCHOR_LABELS:
            return aphrases[e["id"]]["noun"], aphrases[e["id"]]["labels"]
        return noun[e["id"]], nlabels[e["id"]]

    eps, seen = [], set()
    for cand in sel_pos:
        pred, a, b, margin, d = cand[:5]
        key = (a["id"], b["id"], pred)
        if key in seen:
            continue
        seen.add(key)
        an, al = operand(a)
        bn, bl = operand(b)
        eps.append(rel_episode(scene, a, b, an, bn, al, bl, pred, True, margin,
                               "positive", vocab, dist=d))
    for cand in sel_neg:
        pred, a, b, margin, d = cand[:5]
        key = (a["id"], b["id"], pred)
        if key in seen:
            continue
        seen.add(key)
        ptype = ("hard_negative_wrong_predicate" if len(cand) == 6
                 else "hard_negative_near_miss")
        an, al = operand(a)
        bn, bl = operand(b)
        eps.append(rel_episode(scene, a, b, an, bn, al, bl, pred, False, margin,
                               ptype, vocab, dist=d))
    rng.shuffle(eps)

    stats["relation"] = {
        "n": len(eps),
        "n_pos": sum(1 for e in eps if e["answer_gt"] == "yes"),
        "n_neg": sum(1 for e in eps if e["answer_gt"] == "no"),
        "by_predicate": dict(Counter(e["relation_gt"] for e in eps)),
        "by_probe_type": dict(Counter(e["probe_type"] for e in eps)),
        "n_excluded_ambiguous": excluded,
        "n_candidates": {"pos": n_pos_all, "neg": n_neg_all},
    }
    return eps


def gen_retrieval(scene, pool, anchors, exprs, vocab, stats, dropped):
    rng = random.Random(f"{SEED}|{scene}|retrieval")
    objs = [o for o in pool if exprs.get(o["id"])]
    order = list(objs)
    rng.shuffle(order)
    eps, seen_q = [], set()
    for depth in range(RET_EXPR_PER_OBJ):               # round-robin across objects
        for o in order:
            if len(eps) >= RET_TARGET:
                break
            cand = exprs[o["id"]]
            if depth >= len(cand):
                continue
            e = cand[depth]
            q = f"Find {e['text']}."
            if q in seen_q:
                continue
            seen_q.add(q)
            anc, gap = nearest_anchor(o, anchors)
            eps.append({
                "task": "retrieval", "scene": scene,
                "target": o["id"], "target_label": o["raw_label"],
                "query": q, "query_kind": e["kind"],
                "parent_gt": anc["id"] if anc else "room",
                "path_gt": [scene, "room", anc["id"] if anc else "room", o["id"]],
                "target_box": {"center": [round(x, 4) for x in o["center"]],
                               "size": [round(x, 4) for x in o["size"]]},
                "anchor_gap_m": round(gap, 3) if anc else None,
                "anchor_label": anc["raw_label"] if anc else None,
                "has_description": False, "needs_verify": True,
                "answerable_scannet200": labels_answerable(e["labels"], vocab),
                "target_objectId": o["objectId"],
                "anchor_objectId": anc["objectId"] if anc else None,
                "source": "scannet_official", "provenance": prov(scene, o),
            })
        if len(eps) >= RET_TARGET:
            break
    eps.sort(key=lambda e: (e["target"], e["query"]))
    stats["retrieval"] = {
        "n": len(eps),
        "n_objects_in_pool": len(pool),
        "n_objects_referable": len(objs),
        "n_unique_targets": len({e["target"] for e in eps}),
        "by_query_kind": dict(Counter(e["query_kind"] for e in eps)),
        "n_dropped_nonunique": dropped.get("nonunique", 0),
        "n_dropped_ambiguous_band": dropped.get("ambiguous", 0),
    }
    return eps


def gen_description(scene, pool, anchors, vocab, stats):
    rng = random.Random(f"{SEED}|{scene}|description")
    by_label = defaultdict(list)
    for o in pool:
        by_label[o["raw_label"]].append(o)
    labels = sorted(by_label)
    rng.shuffle(labels)
    for lab in labels:
        rng.shuffle(by_label[lab])
    picked, depth = [], 0
    while len(picked) < min(DESC_TARGET, len(pool)):    # label-diverse round-robin
        advanced = False
        for lab in labels:
            if depth < len(by_label[lab]) and len(picked) < DESC_TARGET:
                picked.append(by_label[lab][depth])
                advanced = True
        if not advanced:
            break
        depth += 1
    eps = []
    for o in sorted(picked, key=lambda x: x["id"]):
        anc, gap = nearest_anchor(o, anchors)
        walls = [a for a in anchors if a["raw_label"] == "wall"]
        attached = walls and min(center_to_box_xy(o, w) for w in walls) <= ATTACH_THR
        loc = []
        if attached:
            loc.append("against the wall")
        if anc:
            loc.append(f"nearest anchor: {anc['id']} ({round(gap, 2)} m)")
        eps.append({
            "task": "description", "scene": scene,
            "object": o["id"], "label": o["raw_label"],
            "color_gt": [], "attribute": None, "needs_human_label": True,
            "loc_gt": loc,
            "box": {"center": [round(x, 4) for x in o["center"]],
                    "size": [round(x, 4) for x in o["size"]]},
            "summary_excerpt": None, "summary_file": None,
            "needs_verify": True,
            "answerable_scannet200": label_answerable(o["raw_label"], vocab),
            "objectId": o["objectId"],
            "source": "scannet_official", "provenance": prov(scene, o),
        })
    stats["description"] = {"n": len(eps),
                            "needs_human_label": sum(e["needs_human_label"]
                                                     for e in eps)}
    return eps


# ----------------------------------------------------------------------------
# outputs
def write_outputs(out_dir, scene, rel, ret, desc):
    os.makedirs(out_dir, exist_ok=True)
    for name, data in (("relation", rel), ("retrieval", ret),
                       ("description", desc)):
        with open(os.path.join(out_dir, f"{scene}_{name}.json"), "w") as f:
            json.dump(data, f, indent=2)
    rng = random.Random(f"{SEED}|{scene}|verify")
    rel_n = max(1, round(VERIFY_FRACTION * len(rel))) if rel else 0
    ret_n = max(1, round(VERIFY_FRACTION * len(ret))) if ret else 0
    rel_s = sorted(rng.sample(range(len(rel)), rel_n)) if rel else []
    ret_s = sorted(rng.sample(range(len(ret)), ret_n)) if ret else []
    sheet = os.path.join(out_dir, f"{scene}_verify.csv")
    with open(sheet, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["task", "id", "query", "gt_proposal", "needs_verify",
                     "VERIFY(ok/no/fix)", "corrected_answer", "notes"])
        for i in rel_s:
            e = rel[i]
            wr.writerow(["relation", f"{e['A']}|{e['B']}", e["query"],
                         e["gt_answer"], e["needs_verify"], "", "", ""])
        for i in ret_s:
            e = ret[i]
            wr.writerow(["retrieval", e["target"], e["query"],
                         " -> ".join(e["path_gt"]), e["needs_verify"], "", "", ""])
        for e in desc:
            wr.writerow(["description", e["object"],
                         f"color/loc of {e['label']} [{e['object']}]",
                         f"color={e['color_gt']} loc={e['loc_gt']}",
                         e["needs_verify"], "", "", ""])
    return sheet, len(rel_s) + len(ret_s) + len(desc)


def answerability_stats(rel, ret, desc, vocab):
    def rate(eps):
        return (round(sum(1 for e in eps if e["answerable_scannet200"]) / len(eps), 3)
                if eps else None)
    involved = ({l for e in rel for l in (e["A_raw_label"], e["B_raw_label"])}
                | {e["target_label"] for e in ret} | {e["label"] for e in desc})
    unans = sorted(l for l in involved if not label_answerable(l, vocab))
    n_all = len(rel) + len(ret) + len(desc)
    n_ok = sum(1 for e in rel + ret + desc if e["answerable_scannet200"])
    return {"relation": rate(rel), "retrieval": rate(ret), "description": rate(desc),
            "overall": round(n_ok / n_all, 3) if n_all else None,
            "unanswerable_labels_involved": unans}


# ----------------------------------------------------------------------------
def run_scene(scene, box_db, vocab, out_dir):
    inst = load_instances(scene, box_db)
    alignment = "native"
    if not alignment_ok(inst):
        inst = apply_axis_align(inst, scene)
        alignment = "axis_align_applied"
        if not alignment_ok(inst):
            alignment = "FAILED"
    if alignment == "FAILED":
        return {"scene": scene, "alignment": "FAILED", "error":
                "boxes fail floor/wall alignment sanity check in both frames"}
    pool, anchors, excluded_pool = build_entities(inst)
    exprs, dropped = build_expressions(pool, anchors)
    aphr = anchor_phrases(anchors, pool)
    stats = {}
    rel = gen_relation(scene, pool, anchors, exprs, aphr, vocab, stats)
    ret = gen_retrieval(scene, pool, anchors, exprs, vocab, stats, dropped)
    desc = gen_description(scene, pool, anchors, vocab, stats)
    sheet, n_verify = write_outputs(out_dir, scene, rel, ret, desc)
    stats["answerability"] = answerability_stats(rel, ret, desc, vocab)
    anchor_counts = dict(Counter(a["raw_label"] for a in anchors))
    summary = {"scene": scene, "alignment": alignment,
               "n_instances": len(inst), "n_pool": len(pool),
               "n_anchors": anchor_counts,
               "n_excluded_from_pool": excluded_pool,
               "verify_csv_rows": n_verify, **stats}
    r, t, d = stats["relation"], stats["retrieval"], stats["description"]
    print(f"[{scene}] align={alignment} pool={len(pool)} anchors={anchor_counts} | "
          f"relation={r['n']} (yes={r['n_pos']}/no={r['n_neg']}, "
          f"ambig-excluded={r['n_excluded_ambiguous']}) "
          f"retrieval={t['n']} (dropped nonunique={t['n_dropped_nonunique']}"
          f"+band={t['n_dropped_ambiguous_band']}) "
          f"description={d['n']} | answerable={stats['answerability']['overall']} "
          f"| verify_rows={n_verify} -> {os.path.basename(sheet)}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="scene ids; default = suite_candidates_top20[:12]")
    ap.add_argument("--selection", default=SELECTION_JSON)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    if args.scenes:
        scenes = args.scenes
    else:
        with open(args.selection) as f:
            sel = json.load(f)
        scenes = [c["scene"] for c in sel["suite_candidates_top20"][:12]]
    with open(BOX_JSON) as f:
        box_db = json.load(f)
    vocab = load_vocab()
    per_scene, failed = {}, []
    for s in scenes:
        try:
            per_scene[s] = run_scene(s, box_db, vocab, args.out)
        except Exception as ex:                          # keep the batch going
            per_scene[s] = {"scene": s, "error": f"{type(ex).__name__}: {ex}"}
            failed.append(s)
            print(f"[{s}] ERROR {type(ex).__name__}: {ex}")
    ok = [v for v in per_scene.values() if "error" not in v]
    totals = {
        "n_scenes_ok": len(ok), "n_scenes_failed": len(failed),
        "relation": sum(v["relation"]["n"] for v in ok),
        "relation_excluded_ambiguous": sum(v["relation"]["n_excluded_ambiguous"]
                                           for v in ok),
        "retrieval": sum(v["retrieval"]["n"] for v in ok),
        "retrieval_dropped_nonunique": sum(v["retrieval"]["n_dropped_nonunique"]
                                           for v in ok),
        "description": sum(v["description"]["n"] for v in ok),
        "verify_csv_rows": sum(v["verify_csv_rows"] for v in ok),
    }
    summary = {
        "suite": "spatialmem_scannet_suite",
        "source": "scannet_official",
        "generator": "benchmarks/scannet_suite/gen_gt_scannet.py",
        "config": {
            "seed": SEED, "NEAR_THR": NEAR_THR, "ATTACH_THR": ATTACH_THR,
            "ON_Z_TOL": ON_Z_TOL, "AMBIG_MARGIN": AMBIG_MARGIN,
            "NEAR_MISS_MAX": NEAR_MISS_MAX,
            "relation_semantics": "relation_gt is the PROBED predicate; answer_gt "
                                  "('yes'/'no') states whether it holds; balanced "
                                  "50/50 with hard negatives; margin_m = metres to "
                                  "the decision threshold; |margin| < AMBIG_MARGIN "
                                  "auto-excluded",
            "paths": {"aggregation": SCANS, "boxes": BOX_JSON,
                      "axis_align": POSED, "vocab": VOCAB_FILE,
                      "selection": SELECTION_JSON},
        },
        "scenes": per_scene,
        "totals": totals,
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== SUMMARY ({len(ok)}/{len(scenes)} scenes ok) ===")
    for s in scenes:
        v = per_scene[s]
        if "error" in v:
            print(f"  {s:14s} ERROR: {v['error']}")
            continue
        print(f"  {s:14s} pool={v['n_pool']:3d} rel={v['relation']['n']:4d} "
              f"(excl={v['relation']['n_excluded_ambiguous']:3d}) "
              f"ret={v['retrieval']['n']:3d} desc={v['description']['n']:3d} "
              f"answerable={v['answerability']['overall']}")
    print(f"  -> {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
