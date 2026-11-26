#!/usr/bin/env python3
"""
Scorer for OUR system against HUMAN-VERIFIED GT (eval/gt/verify_results.json).

Applies verification overrides:
  relation  : 'no' -> drop; 'fix' -> use the relation word found in the correction
              (disambiguation notes that keep the same relation are preserved).
  retrieval : 'no' -> drop; 'fix' -> use the corrected root->...->leaf path.

Reports Acc_rel / SR_obj / Acc_parent / Acc_path per scene + pooled with 95% CIs.
NOTE: Acc_rel / Acc_parent / Acc_path for OUR system are reconstruction-limited
(answered from the metric memory's geometry); the contrast vs VLMs is in score_baselines.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import os, sys, json, re, argparse, random
HERE = os.path.dirname(os.path.abspath(__file__))
GT = paths.EGO_GT; PRED = paths.EGO_PRED
REL_WORDS = ["attached", "above", "below", "behind", "front", "left", "right", "near", "on"]


def bootstrap_ci(vals, iters=2000, seed=12345):
    """Seeded (reproducible) percentile bootstrap 95% CI for a list of 0/1 (or real) values."""
    if not vals:
        return (float("nan"), 0.0, 0.0)
    n = len(vals); rng = random.Random(seed); means = []
    for _ in range(iters):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (sum(vals) / n, means[int(0.025 * iters)], means[int(0.975 * iters)])

def norm(s):
    return (s or "").strip().lower().replace(" ", "_")

def load_overrides():
    p = os.path.join(GT, "verify_results.json")
    return (json.load(open(p)), True) if os.path.exists(p) else ({}, False)


def verified_relation(scene, ep, ov):
    """True relation after human verification, or None if the episode was rejected."""
    o = ov.get(f"{scene}|rel|{ep['A']}|{ep['B']}|{ep['relation_gt']}")
    if not o:
        return ep["relation_gt"]
    if o["verdict"] == "no":
        return None
    if o["verdict"] == "fix" and o.get("corr"):
        c = o["corr"].lower()
        for r in REL_WORDS:                       # correction names a relation word
            if re.search(rf"\b{r}\b", c):
                return r
        return ep["relation_gt"]                   # disambiguation note -> relation unchanged
    return ep["relation_gt"]


def verified_path(scene, ep, ov):
    """(parent, path, keep) after verification."""
    o = ov.get(f"{scene}|ret|{ep['target']}")
    if not o:
        return ep["parent_gt"], ep["path_gt"], True
    if o["verdict"] == "no":
        return None, None, False
    if o["verdict"] == "fix" and o.get("corr"):
        ids = re.findall(r"root|wall_\d+|bbox_\d+", o["corr"])
        if len(ids) >= 3:
            return ids[-2], ids, True
    return ep["parent_gt"], ep["path_gt"], True


def score(scenes=("ht", "yellow_dog", "Replica_room")):
    ov, has = load_overrides()
    print(f"GT: {'HUMAN-VERIFIED' if has else 'raw geometric (provisional)'}\n")
    agg = {"rel": [], "sr": [], "parent": [], "path": []}
    def line(name, v):
        m, lo, hi = bootstrap_ci(v)
        return f"  {name:11s} {m:.3f} [{lo:.3f},{hi:.3f}] n={len(v)}"
    for s in scenes:
        rp = os.path.join(PRED, f"{s}_relation_ours.json")
        if not os.path.exists(rp):
            continue
        gt_rel = json.load(open(os.path.join(GT, f"{s}_relation.json")))
        pr = {(p["A"], p["B"], p["relation_gt"]): p for p in json.load(open(rp))}
        rel = []
        for e in gt_rel:
            tr = verified_relation(s, e, ov)
            if tr is None:
                continue
            p = pr.get((e["A"], e["B"], e["relation_gt"]))
            if p:
                rel.append(1 if norm(p["relation"]) == norm(tr) else 0)
        gt_ret = json.load(open(os.path.join(GT, f"{s}_retrieval.json")))
        prr = json.load(open(os.path.join(PRED, f"{s}_retrieval_ours.json")))
        prr = {p["target"]: p for p in prr}
        sr, par, pth = [], [], []
        for e in gt_ret:
            parent, path, keep = verified_path(s, e, ov)
            if not keep:
                continue
            p = prr.get(e["target"], {})
            sr.append(1 if (p.get("found") and norm(p.get("object_label")) == norm(e["target_label"])) else 0)
            par.append(1 if p.get("parent") == parent else 0)
            pth.append(1 if p.get("path") == path else 0)
        print(f"=== {s} ===")
        for nm, v in (("Acc_rel", rel), ("SR_obj", sr), ("Acc_parent", par), ("Acc_path", pth)):
            print(line(nm, v))
        print()
        agg["rel"] += rel; agg["sr"] += sr; agg["parent"] += par; agg["path"] += pth
    print("=== POOLED ===")
    for nm, k in (("Acc_rel", "rel"), ("SR_obj", "sr"), ("Acc_parent", "parent"), ("Acc_path", "path")):
        print(line(nm, agg[k]))


if __name__ == "__main__":
    score()
