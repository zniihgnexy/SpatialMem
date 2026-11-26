#!/usr/bin/env python3
"""Description quality on the 175 human-audited colour labels (12 suite scenes).

Analyses the two description layers directly:

  Layer-1  per-view captions of the masked crop, pooled over views
  Layer-2  the cross-view consolidation that only keeps what recurs
  MLLMs    the same question asked of frame-based models over 8 frames

Colour attributes are the one description field with human ground truth (ScanNet
does not annotate colour; the audit supplied it), and they are the field the
submitted paper scored on 5 objects. Here n=175 with bootstrap intervals.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import glob
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

paths.use("egocentric")  # OpenRouter transport and frame sampling
import run_baselines as rb  # noqa: E402  (OpenRouter transport + frame sampling)

AUDIT = os.path.join(paths.AUDIT, "results")
GT = paths.SUITE_GT
SCENES = paths.SCENES_ROOT
OUT = os.path.join(paths.SUITE_RESULTS, "description_quality.json")
RAW = os.path.join(paths.SUITE_RESULTS, "description_raw.jsonl")

# the palette the auditor chose from
COLOURS = ["white", "black", "gray", "grey", "brown", "beige", "red", "orange",
           "yellow", "green", "blue", "purple", "pink", "silver", "wood",
           "wooden", "dark", "light", "cream", "tan"]
SYN = {"grey": "gray", "wooden": "wood", "cream": "beige", "tan": "beige"}
CONSOLIDATE = ("You are consolidating multiple per-frame descriptions of the "
               "SAME object seen from different viewpoints. Report only the "
               "attributes that are consistent across the descriptions. "
               "Answer with a JSON object {\"color\": [up to 3 colour words]} "
               "drawn from: white, black, gray, brown, beige, red, orange, "
               "yellow, green, blue, purple, pink, wood.\n\nDescriptions:\n%s")


def norm_colour(word):
    w = word.lower().strip()
    return SYN.get(w, w)


def colours_in(text):
    found = []
    for c in COLOURS:
        if re.search(r"\b" + c + r"\b", (text or "").lower()):
            n = norm_colour(c)
            if n not in found:
                found.append(n)
    return found


def load_audit():
    """key -> (scene, object, [human colours])"""
    items = {}
    for f in sorted(glob.glob(os.path.join(AUDIT, "*.json"))):
        for key, v in json.load(open(f)).items():
            if not (v or {}).get("color"):
                continue
            parts = key.split("|")
            if len(parts) < 3 or parts[1] != "desc":
                continue
            cols = [norm_colour(c) for c in v["color"]
                    if norm_colour(c) in [norm_colour(x) for x in COLOURS]]
            if cols:
                items[key] = (parts[0], parts[2], cols)
    return items


try:
    from spatialmem.semantics import same_semantic_class
except Exception:                                    # pragma: no cover
    same_semantic_class = None


def _label_matches(a, b):
    a, b = a.replace("_", " ").lower(), b.replace("_", " ").lower()
    if a == b or a in b or b in a:
        return True
    return bool(same_semantic_class and same_semantic_class(a, b))


def layer1_texts(scene, obj):
    """Per-view DAM captions for an object label (synonym-tolerant)."""
    label = obj.split("#")[0]
    out = []
    for d in glob.glob(os.path.join(SCENES, scene, "*_describe")):
        if not _label_matches(os.path.basename(d)[:-len("_describe")], label):
            continue
        for t in sorted(glob.glob(os.path.join(d, "*.txt")))[:20]:
            try:
                s = open(t, errors="replace").read().strip()
            except OSError:
                continue
            if s and "descriptions of" not in s[:40]:   # skip boilerplate
                out.append(s)
    return out


def recall(pred, gold):
    """Fraction of human colours the prediction mentions."""
    if not gold:
        return None
    hit = sum(1 for g in gold if g in pred)
    return hit / len(gold)


def ci(vals, n_boot=1000, seed=42):
    vals = [v for v in vals if v is not None]
    if not vals:
        return (float("nan"),) * 3 + (0,)
    rng = random.Random(seed)
    n = len(vals)
    mean = sum(vals) / n
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(n_boot))
    return (mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)], n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt4o,gemini,qwen,gpt4omini")
    ap.add_argument("--consolidator", default="openai/gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rb.load_env()

    audit = load_audit()
    keys = sorted(audit)
    if a.limit:
        keys = keys[:a.limit]
    print("audited colour objects: %d" % len(keys), flush=True)

    cache = {}
    if os.path.isfile(RAW):
        for line in open(RAW):
            try:
                r = json.loads(line)
                cache[(r["system"], r["key"])] = r["answer"]
            except Exception:
                pass

    fout = open(RAW, "a")

    # ---- Layer-1: pooled per-view captions -----------------------------
    l1, l1_cov = [], 0
    texts = {}
    for k in keys:
        scene, obj, gold = audit[k]
        ts = layer1_texts(scene, obj)
        texts[k] = ts
        if ts:
            l1_cov += 1
        pred = colours_in(" ".join(ts))
        l1.append(recall(pred, gold) if ts else 0.0)

    # ---- Layer-2: cross-view consolidation ------------------------------
    def consolidate(k):
        if ("layer2", k) in cache:
            return cache[("layer2", k)]
        ts = texts.get(k) or []
        if not ts:
            return ""
        ans = rb.call_model(a.consolidator.split("/")[-1]
                            if a.consolidator in rb.MODELS else "gpt4omini",
                            CONSOLIDATE % "\n".join(ts[:12]), [])
        fout.write(json.dumps({"system": "layer2", "key": k,
                               "answer": ans}) + "\n")
        fout.flush()
        return ans

    l2 = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(consolidate, k): k for k in keys}
        got = {}
        for f in as_completed(futs):
            got[futs[f]] = f.result()
    for k in keys:
        gold = audit[k][2]
        l2.append(recall(colours_in(got.get(k, "")), gold))

    # ---- frame-based models --------------------------------------------
    models = a.models.split(",")
    frames = {}
    rows = {}
    mvals = {}
    for mk in models:
        vals = []
        jobs = []
        for k in keys:
            scene, obj, gold = audit[k]
            if (mk, k) in cache:
                continue
            frames.setdefault(scene, rb.sample_frames(
                os.path.join(SCENES, scene), 8))
            q = ("These are frames of ONE indoor room. What colour is the %s? "
                 "Answer with one or two colour words only."
                 % obj.split("#")[0].replace("_", " "))
            jobs.append((k, q, scene))
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(rb.call_model, mk, q, frames[s]): k
                    for k, q, s in jobs}
            for f in as_completed(futs):
                k = futs[f]
                try:
                    ans = f.result()
                except Exception as e:
                    ans = "Error: %s" % e
                cache[(mk, k)] = ans
                fout.write(json.dumps({"system": mk, "key": k,
                                       "answer": ans}) + "\n")
                fout.flush()
        for k in keys:
            vals.append(recall(colours_in(cache.get((mk, k), "")),
                               audit[k][2]))
        mvals[mk] = vals
        rows[mk] = ci(vals)
    fout.close()

    described = [i for i, k in enumerate(keys) if texts.get(k)]
    res = {
        "n_objects_audited": len(keys),
        "n_objects_our_memory_describes": len(described),
        "description_coverage": round(len(described) / max(1, len(keys)), 3),
        "-- on the objects our memory describes --": "",
        "Layer-1 (per-view captions)": list(ci([l1[i] for i in described])),
        "Layer-2 (cross-view consolidation)": list(ci([l2[i] for i in described])),
        **{("MLLM " + m + " (same objects)"): list(ci([mvals[m][i]
                                                      for i in described]))
           for m in rows},
        "-- on all audited objects --": "",
        **{("MLLM " + m + " (all)"): list(v) for m, v in rows.items()},
    }
    json.dump(res, open(OUT, "w"), indent=1)
    print("\ncolour recall on %d human-labelled objects "
          "(%d have per-view captions)" % (len(keys), l1_cov))
    for name, v in res.items():
        if isinstance(v, list):
            print("  %-38s %.3f [%.3f,%.3f] n=%d"
                  % (name, v[0], v[1], v[2], v[3]))
    print("->", OUT)


if __name__ == "__main__":
    main()
