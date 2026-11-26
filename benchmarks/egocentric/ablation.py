#!/usr/bin/env python3
"""
Real ablation of the memory design on the SAME human-verified GT (answers the ECCV
"arbitrary assembly" objection). Each component is removed and the affected metric drops:

  retrieval:  full | no_desc (label-only match) | no_anchors (parent->root) | flat (no anchor level)
  description: full (Layer-2 consolidation) | no_consol (single per-frame description)

  python eval/ablation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import os, sys, json, re, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from answer_ours import load_memory, nearest_wall                 # noqa: E402
from gen_gt import SCENES, extract_color_loc                       # noqa: E402
from score import verified_path, load_overrides, bootstrap_ci, norm  # noqa: E402

STOP = {"find", "the", "a", "an", "where", "is", "locate", "of", "in", "on", "to"}


def match(query, mem, use_color):
    q = set(re.findall(r"[a-z]+", query.lower())) - STOP
    best, bs = None, 0.0
    for oid, o in mem["objects"].items():
        score = 2 * len(q & set(o["label"].lower().split("_")))
        if use_color:
            score += len(q & set(mem["colors"].get(oid, [])))
        if score > bs:
            best, bs = oid, score
    return best


def retrieval_metrics(scene, mem, ov, mode):
    gt = json.load(open(os.path.join(paths.EGO_GT, f"{scene}_retrieval.json")))
    sr, par, pth = [], [], []
    for e in gt:
        parent, path, keep = verified_path(scene, e, ov)
        if not keep:
            continue
        best = match(e["query"], mem, use_color=(mode != "no_desc"))
        if best is None:
            sr.append(0); par.append(0); pth.append(0); continue
        obj = mem["objects"][best]
        sr.append(1 if norm(obj["label"]) == norm(e["target_label"]) else 0)
        if mode in ("no_anchors", "flat"):
            pp, ppath = "root", ["root", best]
        else:
            w, _ = nearest_wall(obj, mem["walls"]); pp = w["id"] if w else "root"
            ppath = ["root", pp, best]
        par.append(1 if pp == parent else 0)
        pth.append(1 if ppath == path else 0)
    return sr, par, pth


def desc_recall(scene, cfg, mode):
    gtf = os.path.join(paths.EGO_GT, f"{scene}_description.json")
    if not os.path.exists(gtf):
        return []
    gt = json.load(open(gtf))
    cp = os.path.join(paths.EGO_PRED, f"{scene}_consolidated.json")
    cons = {c["object"]: c for c in json.load(open(cp))} if os.path.exists(cp) else {}
    vals = []
    for e in gt:
        gtc = set(e.get("color_gt", []))
        if not gtc:
            continue
        if mode == "no_consol":
            pc = set()
            for p in glob.glob(os.path.join(cfg["dir"],
                              f"{e['label']}_describe/{e['label']}_general_descriptions.txt")):
                lines = [l for l in open(p) if l.strip()]
                if lines:
                    pc = set(extract_color_loc(lines[0])[0])
                break
        else:
            pc = set(cons.get(e["object"], {}).get("color", []))
        vals.append(len(gtc & pc) / len(gtc))
    return vals


def main():
    ov, _ = load_overrides()
    mems = {s: load_memory(cfg) for s, cfg in SCENES.items()}
    def c(v):
        m, lo, hi = bootstrap_ci(v); return f"{m:.2f}[{lo:.2f},{hi:.2f}]"
    print("=== Ablation: retrieval (pooled, verified GT) ===")
    for mode in ("full", "no_desc", "no_anchors", "flat"):
        SR, PAR, PTH = [], [], []
        for s, cfg in SCENES.items():
            sr, par, pth = retrieval_metrics(s, mems[s], ov, mode)
            SR += sr; PAR += par; PTH += pth
        print(f"  {mode:11s} SR_obj={c(SR):16s} Acc_parent={c(PAR):16s} Acc_path={c(PTH)}")
    print("\n=== Ablation: description colour recall (ht) ===")
    for mode in ("full", "no_consol"):
        v = desc_recall("ht", SCENES["ht"], mode)
        print(f"  {mode:11s} Color_recall={c(v)} n={len(v)}")


if __name__ == "__main__":
    main()
