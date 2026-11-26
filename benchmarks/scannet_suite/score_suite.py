#!/usr/bin/env python3
"""Score every system on the shared 12-scene suite subset and emit T1.

Systems: SpatialMem (RGB), SpatialMem-RGBD (matched input), ConceptGraphs
(matched input, restricted to the shared episodes), and frame-based MLLMs.
Bootstrap confidence intervals: 1000 resamples, seed 42.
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
AUDIT_APPLIED = os.path.join(SR, "audit_applied.json")
SUBSET = os.path.join(SR, "eval_subset.json")
BASE_RAW = os.path.join(SR, "baselines_raw.jsonl")
CG_DIR = os.path.join(paths.CG, "answers")
MODEL_NAMES = {"gpt4o": "GPT-4o", "gemini": "Gemini-2.5-Flash",
               "qwen": "Qwen2.5-VL-72B", "gpt4omini": "GPT-4o-mini"}
YES = re.compile(r"\b(yes|yeah|correct|true)\b", re.I)
NO = re.compile(r"\b(no|not|isn'?t|false|incorrect)\b", re.I)


def ci(flags, n_boot=1000, seed=42):
    """Mean with a 95% bootstrap interval."""
    if not flags:
        return (float("nan"), float("nan"), float("nan"), 0)
    rng = random.Random(seed)
    n = len(flags)
    mean = sum(flags) / n
    means = []
    for _ in range(n_boot):
        means.append(sum(flags[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (mean, means[int(0.025 * n_boot)], means[int(0.975 * n_boot)], n)


def parse_yes_no(text):
    t = (text or "").strip()
    if not t or t.startswith("Error"):
        return None
    head = t[:40]
    if YES.search(head):
        return "yes"
    if NO.search(head):
        return "no"
    if YES.search(t):
        return "yes"
    if NO.search(t):
        return "no"
    return None


def fmt(t):
    if t[3] == 0:
        return "--"
    return "%.3f [%.3f,%.3f]" % (t[0], t[1], t[2])


def load_exclusions():
    """Episode keys the human auditor rejected as wrong or ambiguous.

    Audit keys are scene|rel|A|B|relation_gt and scene|ret|target, while the
    evaluation subset appends the query kind to retrieval keys, so retrieval
    exclusions are matched on the scene|ret|target prefix.
    """
    if not os.path.isfile(AUDIT_APPLIED):
        return set(), set()
    d = json.load(open(AUDIT_APPLIED))
    rel = {e["key"] for e in d.get("excluded", []) if e.get("kind") == "rel"}
    ret = {e["key"] for e in d.get("excluded", []) if e.get("kind") == "ret"}
    return rel, ret


def main():
    subset = json.load(open(SUBSET))
    excl_rel, excl_ret = load_exclusions()

    def keep_rel(key):
        return key not in excl_rel

    def keep_ret(key):
        return not any(key.startswith(p) for p in excl_ret)

    subset["relation"] = [e for e in subset["relation"] if keep_rel(e["key"])]
    subset["retrieval"] = [e for e in subset["retrieval"] if keep_ret(e["key"])]
    print("# audited subset: %d relation / %d retrieval "
          "(excluded %d/%d by human audit)"
          % (len(subset["relation"]), len(subset["retrieval"]),
             len(excl_rel), len(excl_ret)))
    rel_keys = [e["key"] for e in subset["relation"]]
    rel_gt = {e["key"]: e["answer_gt"] for e in subset["relation"]}
    ret_keys = {e["key"] for e in subset["retrieval"]}
    # ConceptGraphs stores labels, not instance ids, so the shared-episode join
    # uses the query text, which is unique per episode on both sides.
    rel_queries = {(e["scene"], e["query"].strip()) for e in subset["relation"]}
    ret_queries = {(e["scene"], e["query"].strip()) for e in subset["retrieval"]}
    rows = {}

    # ---- our two systems -------------------------------------------------
    for name, path in (("SpatialMem", "ours_pred.json"),
                       ("SpatialMem-RGBD", "ours_rgbd_pred.json")):
        p = os.path.join(SR, path)
        if not os.path.isfile(p):
            continue
        d = json.load(open(p))
        rel = [r for r in d["relation"] if keep_rel(r["key"])]
        d["retrieval"] = [r for r in d["retrieval"] if keep_ret(r["key"])]
        rows[name] = {
            "relation_all": ci([1 if r.get("correct") else 0 for r in rel]),
            "relation_answered": ci([1 if r["correct"] else 0 for r in rel
                                     if not r.get("absent")]),
            "sr_obj": ci([1 if r.get("sr_obj") else 0 for r in d["retrieval"]]),
            "acc_parent": ci([1 if r.get("parent_correct") else 0
                              for r in d["retrieval"]]),
        }

    # ---- ConceptGraphs, restricted to the shared episodes ----------------
    cg_rel, cg_sr, cg_par = [], [], []
    for f in sorted(os.listdir(CG_DIR)):
        if f.endswith("_relation_pred.json"):
            scene = f[:-len("_relation_pred.json")]
            for e in json.load(open(os.path.join(CG_DIR, f))):
                if (scene, (e.get("query") or "").strip()) in rel_queries:
                    cg_rel.append(1 if e.get("correct") else 0)
        elif f.endswith("_retrieval_pred.json"):
            scene = f[:-len("_retrieval_pred.json")]
            for e in json.load(open(os.path.join(CG_DIR, f))):
                if (scene, (e.get("query") or "").strip()) not in ret_queries:
                    continue
                cg_sr.append(1 if e.get("sr_obj") else 0)
                cg_par.append(1 if e.get("parent_correct") else 0)
    print("# ConceptGraphs matched %d relation / %d retrieval shared episodes"
          % (len(cg_rel), len(cg_sr)))
    if cg_rel:
        rows["ConceptGraphs"] = {
            "relation_all": ci(cg_rel), "relation_answered": ci(cg_rel),
            "sr_obj": ci(cg_sr), "acc_parent": ci(cg_par),
        }

    # ---- frame-based MLLMs ----------------------------------------------
    answers = {}
    if os.path.isfile(BASE_RAW):
        for line in open(BASE_RAW):
            try:
                r = json.loads(line)
            except Exception:
                continue
            answers.setdefault(r["model"], {})[r["key"]] = r["answer"]
    for mk, disp in MODEL_NAMES.items():
        got = answers.get(mk, {})
        if not got:
            continue
        flags, unparsed = [], 0
        for k in rel_keys:
            pred = parse_yes_no(got.get(k))
            if pred is None:
                unparsed += 1
                flags.append(0)          # unparseable counts as incorrect
            else:
                flags.append(1 if pred == rel_gt[k] else 0)
        presence = []
        for k in ret_keys:
            pred = parse_yes_no(got.get(k))
            presence.append(1 if pred == "yes" else 0)  # all targets exist
        rows[disp] = {
            "relation_all": ci(flags), "relation_answered": ci(flags),
            "sr_obj": (float("nan"),) * 3 + (0,),
            "acc_parent": (float("nan"),) * 3 + (0,),
            "presence": ci(presence),
            "unparsed": unparsed,
        }

    order = ["ConceptGraphs", "SpatialMem-RGBD", "SpatialMem"] + \
            [v for v in MODEL_NAMES.values()]
    lines = ["| system | relation verify (all) | relation (answerable) | "
             "SR_obj | Acc_parent | presence |",
             "|---|---|---|---|---|---|"]
    for name in order:
        if name not in rows:
            continue
        r = rows[name]
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            name, fmt(r["relation_all"]), fmt(r["relation_answered"]),
            fmt(r["sr_obj"]), fmt(r["acc_parent"]),
            fmt(r["presence"]) if "presence" in r else "--"))
    table = "\n".join(lines)
    print(table)
    for name in order:
        if name in rows and "unparsed" in rows[name]:
            print("# %s unparsed relation answers: %d/%d"
                  % (name, rows[name]["unparsed"], len(rel_keys)))
    json.dump({k: {kk: list(vv) if isinstance(vv, tuple) else vv
                   for kk, vv in v.items()} for k, v in rows.items()},
              open(os.path.join(SR, "T1_aggregate.json"), "w"), indent=1)
    open(os.path.join(SR, "T1_aggregate.md"), "w").write(table + "\n")
    print("->", os.path.join(SR, "T1_aggregate.md"))


if __name__ == "__main__":
    main()
