#!/usr/bin/env python3
"""
Unified contrast scorer: OUR system vs VLM baselines on the SAME GT episodes.

Loads our predictions (eval/pred/*_ours.json) and the VLM raw answers
(eval/pred/baselines_raw.jsonl), parses the VLM free text (parse_vlm), and reports
Acc_rel (8-way: left/right/front/behind/near/on/above/below — 'attached' excluded
since VLMs weren't offered it), SR_obj, and (ht) description Colour/Loc overlap, each
with 95% bootstrap CIs, per scene and pooled.

Applies human-verification overrides from eval/gt/verify_results.json when present.

  python eval/score_baselines.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score import bootstrap_ci, norm, load_overrides, verified_relation, verified_path  # noqa: E402
from parse_vlm import parse_vlm                          # noqa: E402

GT = paths.EGO_GT; PRED = paths.EGO_PRED
EIGHT = {"left", "right", "front", "behind", "near", "on", "above", "below"}
SCENES = ["ht", "yellow_dog", "Replica_room"]
MODELS = ["ours", "gpt4o", "gemini", "qwen", "gpt4omini", "qwen2vl"]  # llama dropped (API errors at scale)


def load_vlm_raw():
    raw = {}
    p = os.path.join(PRED, "baselines_raw.jsonl")
    if os.path.exists(p):
        for line in open(p):
            try:
                r = json.loads(line)
                raw[(r["model"], r["key"])] = r["answer"]
            except Exception:
                pass
    return raw


def true_relation(ep, ov):
    key = f"{ep['scene']}|rel|{ep['A']}|{ep['B']}|{ep['relation_gt']}"
    o = ov.get(key)
    if o and o["verdict"] == "no":
        return None  # drop
    if o and o["verdict"] == "fix" and o.get("corr"):
        return norm(o["corr"]).split("_")[-1]
    return ep["relation_gt"]


def score_system(model, scene, gt_rel, gt_ret, gt_desc, ours_rel, ours_ret, vlm, ov):
    rel, sr, col, loc = [], [], [], []
    # ---- relation (8-way) ----
    for ep in gt_rel:
        tr = verified_relation(scene, ep, ov)
        if tr is None or tr not in EIGHT:
            continue
        if model == "ours":
            p = ours_rel.get((ep["A"], ep["B"], ep["relation_gt"]), {})
            pred = norm(p.get("relation"))
        else:
            ans = vlm.get((model, f"{scene}|relation|{ep['A']}|{ep['B']}|{ep['relation_gt']}"))
            pr = parse_vlm(ans, "relation")["parsed"] if ans else None
            pred = norm(pr.get("relation")) if pr and pr.get("relation") else "__none__"
        rel.append(1 if pred == norm(tr) else 0)
    # ---- retrieval (SR_obj) ----
    for ep in gt_ret:
        if model == "ours":
            p = next((x for x in ours_ret if x["target"] == ep["target"]), {})
            ok = bool(p.get("found")) and norm(p.get("object_label")) == norm(ep["target_label"])
        else:
            ans = vlm.get((model, f"{scene}|retrieval|{ep['target']}"))
            pr = parse_vlm(ans, "retrieval", {"candidate_labels": [ep["target_label"]]})["parsed"] if ans else None
            ok = bool(pr and pr.get("present") is True)
        sr.append(1 if ok else 0)
    # ---- description (ht only) ----
    for ep in gt_desc:
        gtc = set(ep.get("color_gt", []))
        if model == "ours":
            # our consolidated description, if produced
            cpath = os.path.join(PRED, f"{scene}_consolidated.json")
            pc = set()
            if os.path.exists(cpath):
                cons = {c["object"]: c for c in json.load(open(cpath))}
                pc = set(cons.get(ep["object"], {}).get("color", []))
        else:
            ans = vlm.get((model, f"{scene}|description|{ep['object']}"))
            pr = parse_vlm(ans, "description")["parsed"] if ans else None
            pc = set((pr or {}).get("colors", []))
        if gtc:
            col.append(len(gtc & pc) / len(gtc))      # recall over GT colour tokens
    return rel, sr, col, loc


def main():
    ov, has_ov = load_overrides()
    vlm = load_vlm_raw()
    n_vlm = len(vlm)
    print(f"VLM raw answers loaded: {n_vlm} | overrides: {'YES' if has_ov else 'NO (provisional)'}\n")
    agg = {m: {"rel": [], "sr": [], "col": []} for m in MODELS}
    for scene in SCENES:
        gtf = lambda t: os.path.join(GT, f"{scene}_{t}.json")
        if not os.path.exists(gtf("relation")):
            continue
        gt_rel = json.load(open(gtf("relation")))
        gt_ret = json.load(open(gtf("retrieval")))
        gt_desc = json.load(open(gtf("description"))) if os.path.exists(gtf("description")) else []
        orp = os.path.join(PRED, f"{scene}_relation_ours.json")
        ours_rel = {(p["A"], p["B"], p["relation_gt"]): p
                    for p in json.load(open(orp))} if os.path.exists(orp) else {}
        otp = os.path.join(PRED, f"{scene}_retrieval_ours.json")
        ours_ret = json.load(open(otp)) if os.path.exists(otp) else []
        print(f"=== {scene} ===")
        print(f"  {'model':8s} {'Acc_rel(8way)':22s} {'SR_obj':22s} {'Color_recall':18s}")
        for m in MODELS:
            rel, sr, col, _ = score_system(m, scene, gt_rel, gt_ret, gt_desc,
                                           ours_rel, ours_ret, vlm, ov)
            agg[m]["rel"] += rel; agg[m]["sr"] += sr; agg[m]["col"] += col
            def c(v):
                mn, lo, hi = bootstrap_ci(v) if v else (float("nan"), 0, 0)
                return f"{mn:.2f} [{lo:.2f},{hi:.2f}] n={len(v)}" if v else "-"
            print(f"  {m:8s} {c(rel):22s} {c(sr):22s} {c(col):18s}")
        print()
    print("=== POOLED (all scenes) ===")
    print(f"  {'model':8s} {'Acc_rel(8way)':22s} {'SR_obj':22s} {'Color_recall':18s}")
    for m in MODELS:
        def c(v):
            mn, lo, hi = bootstrap_ci(v) if v else (float("nan"), 0, 0)
            return f"{mn:.2f} [{lo:.2f},{hi:.2f}] n={len(v)}" if v else "-"
        a = agg[m]
        print(f"  {m:8s} {c(a['rel']):22s} {c(a['sr']):22s} {c(a['col']):18s}")
    json.dump({m: {k: agg[m][k] for k in agg[m]} for m in MODELS},
              open(os.path.join(PRED, "contrast_results.json"), "w"), indent=2)
    if not has_ov:
        print("\nNote: 'ours' Acc_rel is reconstruction-limited (geometry) -> high by "
              "construction; the meaningful comparison is the VLMs' Acc_rel/SR_obj vs ours.")


if __name__ == "__main__":
    main()
