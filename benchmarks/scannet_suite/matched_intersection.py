#!/usr/bin/env python3
"""One matched column with one denominator for every system.

Reporting our answerable-episode accuracy against a baseline's all-episode
accuracy compares two question sets. Restricting every system to the episodes
that BOTH our memories resolve gives a single denominator, so the abstention
asymmetry cannot flatter us and the column is defined for every row.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os
import random
import re

SR = paths.SUITE_RESULTS
CG_DIR = os.path.join(paths.CG, "answers")
MODELS = [("gpt4o", "GPT-4o"), ("gemini", "Gemini-2.5-Flash"),
          ("qwen", "Qwen2.5-VL-72B"), ("gpt4omini", "GPT-4o-mini")]
YES = re.compile(r"\b(yes|yeah|correct|true)\b", re.I)
NO = re.compile(r"\b(no|not|isn'?t|false|incorrect)\b", re.I)


def ci(v, n_boot=1000, seed=42):
    if not v:
        return (float("nan"), float("nan"), float("nan"), 0)
    rng = random.Random(seed)
    n = len(v)
    b = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (sum(v) / n, b[int(0.025 * n_boot)], b[int(0.975 * n_boot)], n)


def yn(t):
    t = (t or "").strip()
    if not t or t.startswith("Error"):
        return None
    for probe in (t[:40], t):
        if YES.search(probe):
            return "yes"
        if NO.search(probe):
            return "no"
    return None


aud = json.load(open(os.path.join(SR, "audit_applied.json")))
ex = {e["key"] for e in aud["excluded"] if e.get("kind") == "rel"}
sub = json.load(open(os.path.join(SR, "eval_subset.json")))
rel = [e for e in sub["relation"] if e["key"] not in ex]
gt = {e["key"]: e["answer_gt"] for e in rel}
qof = {e["key"]: (e["scene"], e["query"].strip()) for e in rel}

resolved, correct = {}, {}
for name, path in (("SpatialMem", "ours_pred.json"),
                   ("SpatialMem-RGBD", "ours_rgbd_pred.json")):
    d = json.load(open(os.path.join(SR, path)))
    rows = [r for r in d["relation"] if r["key"] in gt]
    resolved[name] = {r["key"] for r in rows if not r.get("absent")}
    correct[name] = {r["key"]: bool(r.get("correct")) for r in rows}
inter = resolved["SpatialMem"] & resolved["SpatialMem-RGBD"]
print("episodes both memories resolve: %d / %d (%.0f%%)"
      % (len(inter), len(rel), 100 * len(inter) / len(rel)))

cg = {}
for f in sorted(os.listdir(CG_DIR)):
    if not f.endswith("_relation_pred.json"):
        continue
    scene = f[:-len("_relation_pred.json")]
    for e in json.load(open(os.path.join(CG_DIR, f))):
        cg[(scene, (e.get("query") or "").strip())] = bool(e.get("correct"))
mllm = {}
for line in open(os.path.join(SR, "baselines_raw.jsonl")):
    try:
        r = json.loads(line)
    except Exception:
        continue
    mllm.setdefault(r["model"], {})[r["key"]] = r["answer"]

out = {}
print("\n%-20s %-26s %s" % ("system", "matched (both resolve)", "all episodes"))
for name in [d for _, d in MODELS] + ["ConceptGraphs", "SpatialMem-RGBD", "SpatialMem"]:
    if name in correct:
        vm = [1.0 if correct[name][k] else 0.0 for k in inter]
        va = [1.0 if correct[name][k] else 0.0 for k in gt if k in correct[name]]
    elif name == "ConceptGraphs":
        vm = [1.0 if cg[qof[k]] else 0.0 for k in inter if qof[k] in cg]
        va = [1.0 if cg[qof[k]] else 0.0 for k in gt if qof[k] in cg]
    else:
        mk = dict((d, k) for k, d in MODELS)[name]
        g = mllm.get(mk, {})
        vm = [1.0 if yn(g.get(k)) == gt[k] else 0.0 for k in inter]
        va = [1.0 if yn(g.get(k)) == gt[k] else 0.0 for k in gt]
    tm, ta = ci(vm), ci(va)
    out[name] = {"matched": list(tm), "all": list(ta)}
    print("%-20s %.3f [%.3f,%.3f] n=%-4d  %.3f n=%d"
          % (name, tm[0], tm[1], tm[2], tm[3], ta[0], ta[3]))
out["_n_matched"] = len(inter)
json.dump(out, open(os.path.join(SR, "matched_intersection.json"), "w"), indent=1)

# ---- ablation cells on the suite, all variants, one metric set --------------
print("\n### suite ablation cells ###")
print("%-24s %-8s %-8s %-8s %-8s %-8s" % ("variant", "Ver.all", "Ver.answ", "SR@.5", "SR@1", "Acc_par"))
ex_ret = {e["key"] for e in aud["excluded"] if e.get("kind") == "ret"}
for label, path, pk in (("Full", "ours_pred.json", "parent_correct"),
                        ("w/o object nodes", "ours_nosweep_pred.json", "parent_correct"),
                        ("w/o wall anchors", "ours_pred.json", "parent_correct_no_walls"),
                        ("flat hierarchy", "ours_pred.json", "parent_correct_flat")):
    d = json.load(open(os.path.join(SR, path)))
    rl = [r for r in d["relation"] if r["key"] not in ex]
    rt = [r for r in d["retrieval"] if not any(r["key"].startswith(p) for p in ex_ret)]
    ans = [1.0 if r["correct"] else 0.0 for r in rl if not r.get("absent")]
    print("%-24s %-8.3f %-8.3f %-8.3f %-8.3f %-8.3f"
          % (label,
             sum(1.0 if r.get("correct") else 0.0 for r in rl) / len(rl),
             (sum(ans) / len(ans)) if ans else float("nan"),
             sum(1.0 if r.get("sr_obj") else 0.0 for r in rt) / len(rt),
             sum(1.0 if r.get("sr_obj_1m") else 0.0 for r in rt) / len(rt),
             sum(1.0 if r.get(pk) else 0.0 for r in rt) / len(rt)))
