#!/usr/bin/env python3
"""Compute every cell the four main-text tables need, from the prediction files.

The tables mirror the submitted version's layout: four column groups over the
same seven systems. Three of the groups need breakdowns that were not scored
before -- relation accuracy per predicate family, hierarchy accuracy per
ground-truth parent type, and retrieval at the relaxed radius for the baseline --
so they are derived here from the stored per-episode records rather than re-run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os
import random
import re
import sys
from collections import defaultdict

SR = paths.SUITE_RESULTS
CG_DIR = os.path.join(paths.CG, "answers")
BASE_RAW = os.path.join(SR, "baselines_raw.jsonl")
VSI_RUN = os.path.join(paths.OUTPUTS, "vsi_memory_answers_v2.jsonl")
MODELS = [("gpt4o", "GPT-4o"), ("gemini", "Gemini-2.5-Flash"),
          ("qwen", "Qwen2.5-VL-72B"), ("gpt4omini", "GPT-4o-mini")]
YES = re.compile(r"\b(yes|yeah|correct|true)\b", re.I)
NO = re.compile(r"\b(no|not|isn'?t|false|incorrect)\b", re.I)
VERT = {"on", "above", "below"}


def ci(v, n_boot=1000, seed=42):
    if not v:
        return (float("nan"), 0)
    rng = random.Random(seed)
    n = len(v)
    return (sum(v) / n, n)


def f2(t):
    return "n/a" if t[1] == 0 else "%.2f" % t[0]


def parse_yes_no(text):
    t = (text or "").strip()
    if not t or t.startswith("Error"):
        return None
    for probe in (t[:40], t):
        if YES.search(probe):
            return "yes"
        if NO.search(probe):
            return "no"
    return None


def base(lbl):
    return str(lbl).split("#")[0].split("(")[0].replace("_", " ").strip().lower()


def main():
    aud = json.load(open(os.path.join(SR, "audit_applied.json")))
    ex_rel = {e["key"] for e in aud["excluded"] if e.get("kind") == "rel"}
    ex_ret = {e["key"] for e in aud["excluded"] if e.get("kind") == "ret"}
    sub = json.load(open(os.path.join(SR, "eval_subset.json")))
    rel = [e for e in sub["relation"] if e["key"] not in ex_rel]
    pred_of = {e["key"]: e["relation_gt"] for e in rel}
    gt_of = {e["key"]: e["answer_gt"] for e in rel}
    q_rel = {e["key"]: (e["scene"], e["query"].strip()) for e in rel}
    ret = [e for e in sub["retrieval"]
           if not any(e["key"].startswith(p) for p in ex_ret)]
    ptype_of, ptype_by_key = {}, {}
    for e in ret:
        t = base(e["parent_gt"])
        ptype_of[(e["scene"], e["query"].strip())] = t
        ptype_by_key[e["key"]] = t

    rows = {}

    def rel_split(correct_by_key):
        """all / proximity / vertical accuracy over the shared relation set."""
        out = {"all": [], "prox": [], "vert": []}
        for k, ok in correct_by_key.items():
            if k not in pred_of:
                continue
            out["all"].append(1.0 if ok else 0.0)
            fam = "vert" if pred_of[k] in VERT else "prox"
            out[fam].append(1.0 if ok else 0.0)
        return {k: ci(v) for k, v in out.items()}

    # ---- our two memories -------------------------------------------------
    for name, path in (("SpatialMem-RGBD", "ours_rgbd_pred.json"),
                       ("SpatialMem", "ours_pred.json")):
        d = json.load(open(os.path.join(SR, path)))
        rl = [r for r in d["relation"] if r["key"] not in ex_rel]
        r = rel_split({x["key"]: x.get("correct") for x in rl})
        answered = [1.0 if x["correct"] else 0.0 for x in rl if not x.get("absent")]
        rt = [x for x in d["retrieval"]
              if not any(x["key"].startswith(p) for p in ex_ret)]
        par = defaultdict(list)
        for x in rt:
            # An abstention is a miss, not an exclusion, so the type comes from
            # the annotation rather than from the prediction record.
            t = ptype_by_key.get(x["key"])
            v = 1.0 if x.get("parent_correct") else 0.0
            if t:
                par[t].append(v)
            par["all"].append(v)
        rows[name] = {
            "rel": r, "answ": ci(answered),
            "sr05": ci([1.0 if x.get("sr_obj") else 0.0 for x in rt]),
            "sr10": ci([1.0 if x.get("sr_obj_1m") else 0.0 for x in rt]),
            "par": {k: ci(v) for k, v in par.items()}}

    # ---- ConceptGraphs ----------------------------------------------------
    cg_rel, cg_sr05, cg_sr10 = {}, [], []
    cg_par = defaultdict(list)
    for fn in sorted(os.listdir(CG_DIR)):
        scene = fn.split("_relation_pred")[0].split("_retrieval_pred")[0]
        recs = json.load(open(os.path.join(CG_DIR, fn)))
        if fn.endswith("_relation_pred.json"):
            byq = {(scene, (e.get("query") or "").strip()): e for e in recs}
            for k, q in q_rel.items():
                if q in byq:
                    cg_rel[k] = byq[q].get("correct")
        elif fn.endswith("_retrieval_pred.json"):
            for e in recs:
                key = (scene, (e.get("query") or "").strip())
                if key not in ptype_of:
                    continue
                cg_sr05.append(1.0 if e.get("sr_obj") else 0.0)
                dm = e.get("dist_to_gt_m")
                cg_sr10.append(1.0 if (dm is not None and dm <= 1.0) else 0.0)
                v = 1.0 if e.get("parent_correct") else 0.0
                cg_par[ptype_of[key]].append(v)
                cg_par["all"].append(v)
    rows["ConceptGraphs"] = {
        "rel": rel_split(cg_rel), "answ": (float("nan"), 0),
        "sr05": ci(cg_sr05), "sr10": ci(cg_sr10),
        "par": {k: ci(v) for k, v in cg_par.items()}}

    # ---- frame-based models ----------------------------------------------
    got = defaultdict(dict)
    for line in open(BASE_RAW):
        try:
            r = json.loads(line)
        except Exception:
            continue
        got[r["model"]][r["key"]] = r["answer"]
    for mk, disp in MODELS:
        d = got.get(mk, {})
        rows[disp] = {
            "rel": rel_split({k: (parse_yes_no(d.get(k)) == gt_of[k])
                              for k in gt_of if k in d}),
            "answ": (float("nan"), 0), "sr05": (float("nan"), 0),
            "sr10": (float("nan"), 0), "par": {}}

    print("### Tab.2 cells (relation all/prox/vert, answ, parent by type, SR) ###")
    hdr = ("%-18s %-6s %-6s %-6s %-6s | %-6s %-6s %-6s %-6s | %-6s %-6s"
           % ("system", "all", "answ", "prox", "vert",
              "wall", "door", "window", "all", "SR@.5", "SR@1"))
    print(hdr)
    order = [d for _, d in MODELS] + ["ConceptGraphs", "SpatialMem-RGBD",
                                      "SpatialMem"]
    for name in order:
        r = rows[name]
        p = r["par"]
        print("%-18s %-6s %-6s %-6s %-6s | %-6s %-6s %-6s %-6s | %-6s %-6s"
              % (name, f2(r["rel"]["all"]), f2(r["answ"]), f2(r["rel"]["prox"]),
                 f2(r["rel"]["vert"]),
                 f2(p.get("wall", (0, 0))), f2(p.get("door", (0, 0))),
                 f2(p.get("window", (0, 0))), f2(p.get("all", (0, 0))),
                 f2(r["sr05"]), f2(r["sr10"])))
    print("\nn per column: all=%d prox=%d vert=%d | wall=%d door=%d window=%d all=%d"
          % (rows["SpatialMem"]["rel"]["all"][1],
             rows["SpatialMem"]["rel"]["prox"][1],
             rows["SpatialMem"]["rel"]["vert"][1],
             rows["SpatialMem"]["par"].get("wall", (0, 0))[1],
             rows["SpatialMem"]["par"].get("door", (0, 0))[1],
             rows["SpatialMem"]["par"].get("window", (0, 0))[1],
             rows["SpatialMem"]["par"].get("all", (0, 0))[1]))

    # ---- Tab.3: per-task ablation and per-task entity coverage ------------
    paths.use("vsi_bench")
    import metrics as M
    CANON = {"object_rel_direction_easy": "object_rel_direction",
             "object_rel_direction_medium": "object_rel_direction",
             "object_rel_direction_hard": "object_rel_direction"}
    cov = defaultdict(list)
    for line in open(VSI_RUN):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        qt = CANON.get(r.get("question_type"), r.get("question_type"))
        if qt is None:
            continue
        det = r.get("detail")
        if isinstance(det, str):
            try:
                det = json.loads(det.replace("'", '"'))
            except Exception:
                det = {}
        ents = det.get("entities") if isinstance(det, dict) else None
        if isinstance(ents, dict) and ents:
            cov[qt].append(1.0 if all(bool(v) for v in ents.values()) else 0.0)
        else:
            cov[qt].append(0.0 if (isinstance(det, dict) and det.get("absent"))
                           else 1.0)
    vsi = json.load(open(os.path.join(SR, "vsi_ci.json")))
    TASKS = [("object_counting", "Object count"),
             ("object_abs_distance", "Absolute distance"),
             ("object_size_estimation", "Object size"),
             ("room_size_estimation", "Room size"),
             ("object_rel_distance", "Relative distance"),
             ("object_rel_direction", "Relative direction"),
             ("route_planning", "Route planning"),
             ("obj_appearance_order", "Appearance order"),
             ("overall", "Overall")]
    print("\n### Tab.3 cells (per-task ablation + entity coverage) ###")
    print("%-20s %7s %9s %7s %10s" % ("task", "full", "w/o obj", "delta", "cov %"))
    allcov = []
    for k, disp in TASKS:
        a = vsi["SpatialMem"][k]["mean"]
        b = vsi["SpatialMem w/o sweep"][k]["mean"]
        if k == "overall":
            c = 100.0 * sum(allcov) / len(allcov) if allcov else float("nan")
        else:
            v = cov.get(k, [])
            allcov.extend(v)
            c = 100.0 * sum(v) / len(v) if v else float("nan")
        # Rounded first, so a reader re-deriving the delta from the printed
        # values gets exactly this number.
        ar, br = round(a, 1), round(b, 1)
        print("%-20s %7.1f %9.1f %+7.1f %9.0f" % (disp, ar, br, ar - br, c))


if __name__ == "__main__":
    main()
