#!/usr/bin/env python3
"""Fixed evaluation subset for the 12-scene ScanNet suite (T1 table).

Every system (SpatialMem, ConceptGraphs, frame-based MLLMs) is scored on the
same episodes so the columns are directly comparable, while keeping the API
arm affordable: 50 relation probes + 40 retrieval queries per scene, seed 42,
relation sampling stratified over the yes/no answer.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os
import random
from collections import Counter

GT = paths.SUITE_GT
OUT = os.path.join(paths.SUITE_RESULTS, "eval_subset.json")
SUITE = ["scene0207_02", "scene0645_00", "scene0591_01", "scene0608_00",
         "scene0643_00", "scene0697_01", "scene0353_00", "scene0580_01",
         "scene0653_00", "scene0426_00", "scene0593_00", "scene0231_00"]
N_REL, N_RET, SEED = 50, 40, 42


def rel_key(scene, e):
    return "|".join([scene, "rel", e["A"], e["B"], e["relation_gt"]])


def ret_key(scene, e):
    return "|".join([scene, "ret", e["target"], e.get("query_kind", "")])


def build():
    out = {"relation": [], "retrieval": []}
    for scene in SUITE:
        rng = random.Random("%d:%s" % (SEED, scene))
        rel = json.load(open(os.path.join(GT, scene + "_relation.json")))
        pos = [e for e in rel if e["answer_gt"] == "yes"]
        neg = [e for e in rel if e["answer_gt"] == "no"]
        rng.shuffle(pos)
        rng.shuffle(neg)
        half = N_REL // 2
        take = pos[:half] + neg[:half]
        target = min(N_REL, len(rel))
        if len(take) < target:  # top up when one side is short
            chosen = {id(e) for e in take}
            rest = [e for e in rel if id(e) not in chosen]
            rng.shuffle(rest)
            take += rest[:target - len(take)]
        for e in take:
            rec = dict(e)
            rec.update({"scene": scene, "key": rel_key(scene, e)})
            out["relation"].append(rec)

        ret = json.load(open(os.path.join(GT, scene + "_retrieval.json")))
        rng.shuffle(ret)
        for e in ret[:N_RET]:
            rec = dict(e)
            rec.update({"scene": scene, "key": ret_key(scene, e)})
            out["retrieval"].append(rec)
    return out


if __name__ == "__main__":
    sub = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(sub, open(OUT, "w"))
    counts = Counter(e["answer_gt"] for e in sub["relation"])
    print("relation", len(sub["relation"]), "yes/no", dict(counts))
    print("retrieval", len(sub["retrieval"]))
    print("->", OUT)
