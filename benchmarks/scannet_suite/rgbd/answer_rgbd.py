#!/usr/bin/env python3
"""Answer the 12-scene suite from the SpatialMem-RGBD memories, NO registration.

Thin wrapper over suite/answer_ours_suite.py: it swaps the memory root to the
RGB-D tree and disables the scoring-time frame alignment, because a memory fused
from official posed RGB-D + the GT axis-align matrix is already expressed in the
ScanNet GT frame -- exactly like the ConceptGraphs baseline's map.  Predicates,
thresholds, label matching and the SR_obj / Acc_parent criteria are inherited
unchanged from the RGB-only answerer, so the three paper rows differ only in the
geometry frontend.

Usage:
  python answer_rgbd.py [--out ...] [--no-sweep]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import glob
import json
import os
import sys

paths.use("scannet_suite")

import answer_ours_suite as ans  # noqa: E402

SCENES_ROOT = paths.RGBD_SCENES_ROOT
OUT = os.path.join(paths.SUITE_RESULTS, "ours_rgbd_pred.json")
RGB_ONLY = os.path.join(paths.SUITE_RESULTS, "ours_pred.json")
CG_ANSWERS = os.path.join(paths.CG, "answers")
SUBSET = os.path.join(paths.SUITE_RESULTS, "eval_subset.json")


def identity_fit(ours, gt, **kw):
    """Registration disabled: tf=None makes the answerer score raw centres."""
    return None, {"registration": "disabled (memory native to ScanNet GT frame)",
                  "n_pairs": len(ours)}


def frac(rows, key):
    return sum(bool(r.get(key)) for r in rows) / max(1, len(rows))


def summarise(path):
    out = json.load(open(path))
    rel, ret = out["relation"], out["retrieval"]
    answered = [r for r in rel if not r.get("absent")]
    matched = [r for r in ret if r.get("match_mode") in ("exact", "synonym")]

    return {
        "relation_n": len(rel),
        "relation_acc_all": round(frac(rel, "correct"), 4),
        "relation_answered_n": len(answered),
        "relation_acc_answered": round(frac(answered, "correct"), 4),
        "relation_absent": sum(bool(r.get("absent")) for r in rel),
        "retrieval_n": len(ret),
        "sr_obj_all": round(frac(ret, "sr_obj"), 4),
        "retrieval_label_matched_n": len(matched),
        "sr_obj_label_matched": round(frac(matched, "sr_obj"), 4),
        "acc_parent": round(frac(ret, "parent_correct"), 4),
        "retrieval_absent": sum(bool(r.get("absent")) for r in ret),
        "median_dist_to_gt_m": round(sorted(
            r["dist_to_gt_m"] for r in ret if r.get("dist_to_gt_m") is not None
        )[max(0, sum(1 for r in ret if r.get("dist_to_gt_m") is not None) // 2)],
            3) if any(r.get("dist_to_gt_m") is not None for r in ret) else None,
    }


def cg_summary():
    """ConceptGraphs on THIS eval subset (its own run covers more episodes).

    The CG predictions are keyed by (scene, query) rather than the suite key,
    and its answered set is everything (it never abstains), so relation
    all == answered and SR_obj all == label-matched.
    """
    if not os.path.isdir(CG_ANSWERS):
        return None
    sub = json.load(open(SUBSET))
    want_rel = {(e["scene"], e["query"]) for e in sub["relation"]}
    want_ret = {(e["scene"], e["query"]) for e in sub["retrieval"]}
    rel, ret = [], []
    for path in sorted(glob.glob(os.path.join(CG_ANSWERS,
                                              "*_relation_pred.json"))):
        scene = os.path.basename(path).split("_relation")[0]
        rel += [r for r in json.load(open(path))
                if (scene, r["query"]) in want_rel]
    for path in sorted(glob.glob(os.path.join(CG_ANSWERS,
                                              "*_retrieval_pred.json"))):
        scene = os.path.basename(path).split("_retrieval")[0]
        ret += [r for r in json.load(open(path))
                if (scene, r["query"]) in want_ret]
    if not rel or not ret:
        return None
    return {"relation_n": len(rel), "relation_acc_all": round(frac(rel, "correct"), 4),
            "relation_acc_answered": round(frac(rel, "correct"), 4),
            "retrieval_n": len(ret), "sr_obj_all": round(frac(ret, "sr_obj"), 4),
            "sr_obj_label_matched": round(frac(ret, "sr_obj"), 4),
            "acc_parent": round(frac(ret, "parent_correct"), 4)}


def oracle_diagnostic(scenes_root):
    """Split the residual SR_obj gap into localisation vs instance choice.

    SR_obj scores the ONE instance the answerer commits to (first label-match
    tier, no oracle).  The oracle column asks whether ANY label-matched memory
    object lies within the 0.5 m radius -- i.e. whether the representation
    localised the object at all.  A large oracle-minus-deployed gap means the
    memory holds the object but the retrieval policy picks the wrong instance;
    a low oracle means the geometry itself missed it.
    """
    import math
    subset = json.load(open(SUBSET))
    mems, n_oracle, n_deployed, n_total = {}, 0, 0, 0
    for e in subset["retrieval"]:
        scene = e["scene"]
        if scene not in mems:
            mems[scene] = ans.sm.SceneMemory(os.path.join(scenes_root, scene))
        hits, mode = ans.match_objects(mems[scene], e["target_label"])
        n_total += 1
        if not hits:
            continue
        gtc = e["target_box"]["center"]
        dists = [math.dist([o.cx, o.cy, o.cz], gtc) for o in hits]
        if dists[0] <= ans.SR_RADIUS:
            n_deployed += 1
        if min(dists) <= ans.SR_RADIUS:
            n_oracle += 1
    return {"retrieval_n": n_total,
            "sr_obj_deployed_pick": round(n_deployed / max(1, n_total), 4),
            "sr_obj_oracle_pick": round(n_oracle / max(1, n_total), 4)}


def print_table(rows):
    hdr = ("%-30s %8s %8s %8s %8s %8s" %
           ("system", "rel_all", "rel_ans", "SR_all", "SR_lblm", "parent"))
    print(hdr)
    print("-" * len(hdr))
    for name, s in rows:
        if s is None:
            print("%-30s   (unavailable)" % name)
            continue
        print("%-30s %8.3f %8.3f %8.3f %8.3f %8.3f"
              % (name, s["relation_acc_all"], s["relation_acc_answered"],
                 s["sr_obj_all"], s["sr_obj_label_matched"], s["acc_parent"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--scenes_root", default=SCENES_ROOT)
    ap.add_argument("--no-sweep", action="store_true")
    a = ap.parse_args()

    ans.SCENES_ROOT = a.scenes_root
    ans.register.fit = identity_fit
    argv = [sys.argv[0], "--out", a.out] + (["--no-sweep"] if a.no_sweep else [])
    old, sys.argv = sys.argv, argv
    try:
        ans.main()
    finally:
        sys.argv = old

    s = summarise(a.out)
    print()
    print("=== SpatialMem-RGBD (matched input to ConceptGraphs, NO registration) ===")
    print(json.dumps(s, indent=1))
    print()
    rows = [("SpatialMem-RGBD (this run)", s)]
    if os.path.isfile(RGB_ONLY):
        rows.append(("SpatialMem (RGB-only)", summarise(RGB_ONLY)))
    rows.append(("ConceptGraphs (matched input)", cg_summary()))
    print_table(rows)
    print()
    print("All rows are micro-averaged over the same %d relation / %d retrieval "
          "episodes of eval_subset.json." % (s["relation_n"], s["retrieval_n"]))
    print()
    print("retrieval diagnostic (SpatialMem-RGBD):",
          json.dumps(oracle_diagnostic(a.scenes_root)))


if __name__ == "__main__":
    main()
