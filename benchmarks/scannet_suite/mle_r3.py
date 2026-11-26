#!/usr/bin/env python3
"""Localisation error (mLE) and top-3 recall (R@3) for the suite's Tab. 4.

Additive only: nothing here re-scores SR/parent -- those stay exactly as
recorded in the current generation's prediction files.

mLE reads the recorded per-episode `dist_to_gt_m`, on the audited episode set,
for the three systems that return a 3D instance (ConceptGraphs joined by query
text, the same join score_suite.py uses). Median is primary (registration
failures put a long tail on the RGB row); mean is recorded alongside.

R@3 asks how much of the miss rate is candidate *selection* rather than
localisation: it re-ranks the answerer's own label-matched candidates with the
answerer's own hint scoring and asks whether any of the top 3 lands within the
radius. It exists only for our two rows -- ConceptGraphs' answering script
records a single prediction, not a ranking. Trust gate: the recomputed top-1
must reproduce the recorded `pred_center` on >=99% of episodes, else abort.

CPU only. Run on the remote host:
  python mle_r3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402


import glob
import json
import math
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

paths.use("scannet_suite")

import answer_ours_suite as ans  # noqa: E402
import register  # noqa: E402
from spatialmem import spatial_memory as sm  # noqa: E402

SR = paths.SUITE_RESULTS
CG_DIR = os.path.join(paths.CG, "answers")
RGB_ROOT = paths.SCENES_ROOT
RGBD_ROOT = paths.RGBD_SCENES_ROOT
OUT = os.path.join(SR, "mle_r3.json")

SEED, N_BOOT = 42, 1000
TOP1_GATE = 0.99          # recomputed top-1 must match recorded this often
CENTER_TOL = 1e-2         # metres; recorded centres are rounded to 3 decimals


# ------------------------------------------------- audited episode set ----

def load_keep():
    """Same exclusion semantics as score_suite.py: audit keys for retrieval
    are scene|ret|target while subset keys append the query kind, so matching
    is by prefix."""
    audit = json.load(open(os.path.join(SR, "audit_applied.json")))
    ret_prefixes = {e["key"] for e in audit["excluded"]
                    if e.get("kind") == "ret"}

    def keep_ret(key: str) -> bool:
        return not any(key.startswith(p) for p in ret_prefixes)

    return keep_ret


# --------------------------------------------------------------- stats ----

def boot_ci(vals: List[float], stat, n=N_BOOT) -> List[float]:
    if not vals:
        return [float("nan")] * 2
    rng = random.Random(SEED)
    k = len(vals)
    outs = sorted(stat([vals[rng.randrange(k)] for _ in range(k)])
                  for _ in range(n))
    return [round(outs[int(0.025 * n)], 3),
            round(outs[min(int(0.975 * n), n - 1)], 3)]


def med(v: List[float]) -> float:
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def dist_summary(dists: List[float], n_kept: int) -> dict:
    return {
        "n_episodes_kept": n_kept,
        "n_answered_with_distance": len(dists),
        "median_m": round(med(dists), 3) if dists else None,
        "median_ci": boot_ci(dists, med),
        "mean_m": round(sum(dists) / len(dists), 3) if dists else None,
        "mean_ci": boot_ci(dists, lambda v: sum(v) / len(v)),
    }


# ----------------------------------------------------------------- mLE ----

def mle_ours(pred_path: str, keep_ret) -> dict:
    d = json.load(open(pred_path))
    kept = [r for r in d["retrieval"] if keep_ret(r["key"])]
    dists = [r["dist_to_gt_m"] for r in kept
             if r.get("dist_to_gt_m") is not None]
    return dist_summary(dists, len(kept))


def mle_cg(subset: dict, keep_ret) -> dict:
    """Join by (scene, query text) to the kept audited episodes."""
    wanted: Dict[Tuple[str, str], bool] = {}
    for e in subset["retrieval"]:
        if keep_ret(e["key"]):
            wanted[(e["scene"], e["query"].strip())] = True
    dists = []
    matched = 0
    for f in sorted(glob.glob(os.path.join(CG_DIR, "*_retrieval_pred.json"))):
        scene = os.path.basename(f).replace("_retrieval_pred.json", "")
        for e in json.load(open(f)):
            if (scene, (e.get("query") or "").strip()) not in wanted:
                continue
            matched += 1
            if e.get("dist_to_gt_m") is not None:
                dists.append(e["dist_to_gt_m"])
    return dist_summary(dists, matched)


# ----------------------------------------------------------------- R@3 ----

def rank_candidates(mem, query: str, hits: List) -> List:
    """The answerer's own selection logic, extended from argmin to a sort.

    disambiguate() scores candidates by distance to the hinted reference and
    returns the argmin; sorting by the same score is the unique consistent
    extension to a ranking. Without a parseable hint the answerer takes the
    match-tier order, so that order is the ranking.
    """
    if len(hits) < 2:
        return list(hits)
    m = ans.HINT_RE.search(query or "")
    if not m:
        return list(hits)
    ref = ans.base_label(m.group(1))
    if ref in ("wall", "walls"):
        return sorted(hits, key=lambda o: ans.nearest_anchor(mem, o)[2])
    refs, _ = ans.match_objects(mem, ref, fuzzy=False)
    refs = [r for r in refs if r not in hits]
    if not refs:
        return list(hits)
    return sorted(hits, key=lambda o: min(sm.surface_distance(o, r)
                                          for r in refs))


def r_at_3(subset: dict, keep_ret, pred_path: str, scenes_root: str,
           identity_tf: bool) -> dict:
    # Positional join: episode keys are scene|ret|target|kind and are NOT
    # unique (the same target can carry two differently-hinted queries), but
    # the answerer appends one record per subset episode in file order, so
    # position is the identity.
    rec_list = json.load(open(pred_path))["retrieval"]
    assert len(rec_list) == len(subset["retrieval"]), (
        f"{pred_path}: {len(rec_list)} records vs "
        f"{len(subset['retrieval'])} subset episodes")
    for r, e in zip(rec_list, subset["retrieval"]):
        assert r["key"] == e["key"], f"order broken at {r['key']}"
    gt_labels = ans.load_gt_labels()
    all_gt = json.load(open(ans.GT_BOXES))

    mems: Dict[str, tuple] = {}

    def memory(scene: str):
        if scene not in mems:
            mem = sm.SceneMemory(os.path.join(scenes_root, scene))
            if identity_tf:
                tf = None
            else:
                ours = [(ans.norm(o.label), (o.cx, o.cy, o.cz))
                        for o in ans.all_objects(mem)]
                tf, _ = register.fit(ours, gt_labels.get(scene, []))
            mems[scene] = (mem, tf)
        return mems[scene]

    n = top1_ok = 0
    hit3_05, hit3_10 = [], []
    mismatches = []
    for e, rec in zip(subset["retrieval"], rec_list):
        if not keep_ret(e["key"]):
            continue
        n += 1
        mem, tf = memory(e["scene"])
        hits, _ = ans.match_objects(mem, e["target_label"])
        if not hits:
            # recorded row must agree that the entity was absent
            top1_ok += 1 if rec.get("absent") else 0
            hit3_05.append(0)
            hit3_10.append(0)
            continue
        ranked = rank_candidates(mem, e.get("query", ""), hits)
        gtc = e["target_box"]["center"]

        def gt_dist(o) -> float:
            p = [o.cx, o.cy, o.cz]
            if tf is not None:
                p = [float(v) for v in register.apply(tf, p)]
            return math.dist(p, gtc)

        # trust gate: recomputed top-1 == recorded prediction
        p1 = [ranked[0].cx, ranked[0].cy, ranked[0].cz]
        if tf is not None:
            p1 = [float(v) for v in register.apply(tf, p1)]
        rc = rec.get("pred_center")
        if rc is not None and math.dist(p1, rc) <= CENTER_TOL:
            top1_ok += 1
        else:
            mismatches.append(e["key"])
        best3 = min(gt_dist(o) for o in ranked[:3])
        hit3_05.append(1 if best3 <= 0.5 else 0)
        hit3_10.append(1 if best3 <= 1.0 else 0)

    agree = top1_ok / max(1, n)
    result = {
        "n_episodes": n,
        "top1_agreement": round(agree, 4),
        "top1_mismatch_keys": mismatches[:20],
        "r_at_3@0.5m": round(sum(hit3_05) / max(1, n), 3),
        "r_at_3@0.5m_ci": boot_ci([float(v) for v in hit3_05],
                                  lambda v: sum(v) / len(v)),
        "r_at_3@1.0m": round(sum(hit3_10) / max(1, n), 3),
        "r_at_3@1.0m_ci": boot_ci([float(v) for v in hit3_10],
                                  lambda v: sum(v) / len(v)),
    }
    if agree < TOP1_GATE:
        result["UNTRUSTED"] = (f"top-1 agreement {agree:.3f} < {TOP1_GATE}: "
                               "ranking does not reproduce the recorded run")
    return result


def main() -> int:
    keep_ret = load_keep()
    subset = json.load(open(os.path.join(SR, "eval_subset.json")))

    out = {"mle": {}, "r_at_3": {}}
    out["mle"]["spatialmem_rgb"] = mle_ours(
        os.path.join(SR, "ours_pred.json"), keep_ret)
    out["mle"]["spatialmem_rgbd"] = mle_ours(
        os.path.join(SR, "ours_rgbd_pred.json"), keep_ret)
    out["mle"]["conceptgraphs"] = mle_cg(subset, keep_ret)

    print("[mle]", json.dumps(out["mle"], indent=1))

    out["r_at_3"]["spatialmem_rgb"] = r_at_3(
        subset, keep_ret, os.path.join(SR, "ours_pred.json"),
        RGB_ROOT, identity_tf=False)
    print("[r@3 rgb]", json.dumps(out["r_at_3"]["spatialmem_rgb"], indent=1))

    out["r_at_3"]["spatialmem_rgbd"] = r_at_3(
        subset, keep_ret, os.path.join(SR, "ours_rgbd_pred.json"),
        RGBD_ROOT, identity_tf=True)
    print("[r@3 rgbd]", json.dumps(out["r_at_3"]["spatialmem_rgbd"], indent=1))

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("[mle_r3] wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
