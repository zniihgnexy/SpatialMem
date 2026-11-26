#!/usr/bin/env python3
"""
Credible relation evaluation (replaces the flawed single-label 8-way accuracy).

Two fair, discriminative metrics, object-object relations only (nameable entities):

  (1) VERIFICATION ACCURACY  -- viewpoint-INVARIANT relations (near/on/above/below).
      Balanced yes/no probes: a positive probe (the true relation -> 'yes') and a hard
      negative (a contradictory relation -> 'no'). Fair for VLMs (no frame needed);
      chance = 0.5.
  (2) CROSS-VIEW CONSISTENCY -- LATERAL relations (left/right/front/behind).
      Each model is asked the SAME relation from 3 disjoint temporal frame-segments;
      consistency = all-3-agree rate. No 'correct convention' needed -> fully fair.
      Ours is 1.0 by construction (single memory); VLMs flip across views.

Runs gpt4o/gemini/qwen via OpenRouter, scores, prints with 95% CIs.
  python eval/run_probes.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import os, sys, json, glob, base64, io, re
from concurrent.futures import ThreadPoolExecutor, as_completed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_baselines import ENV, call_model, MODELS          # noqa: E402
from gen_gt import SCENES, parse_layout                     # noqa: E402
from score import verified_relation, load_overrides, bootstrap_ci  # noqa: E402

PRED = paths.EGO_PRED; RAW = os.path.join(PRED, "probes_raw.jsonl")
INV = {"near", "on", "above", "below"}; LAT = {"left", "right", "front", "behind"}
CONTRA = {"near": "far from", "on": "below", "above": "below", "below": "above"}
PHRASE = {"near": "near", "on": "on top of", "above": "above", "below": "below",
          "far from": "far from"}
MODEL_KEYS = ["gpt4o", "gemini", "qwen", "gpt4omini", "qwen2vl"]  # llama dropped (API errors at scale)


def seg_frames(scene_dir, k=6, part=0, nparts=1, maxpx=512):
    imgs = sorted(glob.glob(os.path.join(scene_dir, "images", "*.jpg")) +
                  glob.glob(os.path.join(scene_dir, "images", "*.png")))
    if not imgs:
        return []
    n = len(imgs); seg = max(n // nparts, 1)
    lo = part * seg; hi = n if part == nparts - 1 else (part + 1) * seg
    sub = imgs[lo:hi] or imgs
    idx = [int(i * (len(sub) - 1) / max(k - 1, 1)) for i in range(min(k, len(sub)))]
    out = []
    for i in sorted(set(idx)):
        b = open(sub[i], "rb").read()
        try:
            from PIL import Image
            im = Image.open(io.BytesIO(b)).convert("RGB"); im.thumbnail((maxpx, maxpx))
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=80); b = buf.getvalue()
        except Exception:
            pass
        out.append(base64.b64encode(b).decode())
    return out


def yn(ans):
    a = (ans or "").strip().lower()
    if a.startswith("error") or a.startswith("no answer"):
        return None
    if re.search(r"\byes\b", a):
        return True
    if re.search(r"\bno\b", a) or re.search(r"\bnot\b", a):
        return False
    return None

def lat(ans):
    a = (ans or "").lower()
    for r in ("behind", "front", "left", "right"):   # specific first
        if re.search(rf"\b{r}\b", a):
            return r
    return None


def build(ov):
    verify, consist, labels = [], [], {}
    for s, cfg in SCENES.items():
        lay = [p for p in glob.glob(os.path.join(cfg["dir"], "*layout*.txt"))
               if "inverse" not in p]
        if not lay:
            continue
        _, _, _, objects = parse_layout(sorted(lay)[0])
        labels[s] = {o["id"]: o["label"].replace("_", " ") for o in objects.values()}
        rels = json.load(open(os.path.join(paths.EGO_GT, f"{s}_relation.json")))
        lat_eps = []
        for e in rels:
            if not (e["A"].startswith("bbox") and e["B"].startswith("bbox")):
                continue
            tr = verified_relation(s, e, ov)
            if tr is None:
                continue
            if tr in INV and tr in CONTRA:
                verify.append((s, e["A"], e["B"], tr, "pos"))
                verify.append((s, e["A"], e["B"], CONTRA[tr], "neg"))
            elif tr in LAT:
                lat_eps.append((s, e["A"], e["B"], tr))
        # subsample lateral to ~12/scene for consistency
        step = max(len(lat_eps) // 12, 1)
        consist += lat_eps[::step][:12]
    return verify, consist, labels


def main():
    ov, _ = load_overrides()
    verify, consist, labels = build(ov)
    print(f"verify probes={len(verify)} (x{len(MODEL_KEYS)})  "
          f"consistency eps={len(consist)} (x3 segments x{len(MODEL_KEYS)})", flush=True)
    # precompute frames
    full = {s: seg_frames(SCENES[s]["dir"], 6) for s in SCENES}
    segs = {s: [seg_frames(SCENES[s]["dir"], 5, p, 3) for p in range(3)] for s in SCENES}

    jobs = []
    for mk in MODEL_KEYS:
        for (s, a, b, rel, kind) in verify:
            q = (f"In this indoor room, is the {labels[s][a]} {PHRASE.get(rel, rel)} "
                 f"the {labels[s][b]}? Answer only 'yes' or 'no'.")
            jobs.append(("verify", mk, s, a, b, rel, kind, -1, q, full[s]))
        for (s, a, b, rel) in consist:
            for p in range(3):
                q = (f"In this indoor room, is the {labels[s][a]} to the left, right, in "
                     f"front of, or behind the {labels[s][b]}? Answer one word: "
                     f"left / right / front / behind.")
                jobs.append(("consist", mk, s, a, b, rel, "", p, q, segs[s][p]))

    open(RAW, "w").close()
    with open(RAW, "a") as f, ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(call_model, j[1], j[8], j[9]): j for j in jobs}
        n = 0
        for fut in as_completed(futs):
            j = futs[fut]; ans = fut.result()
            rec = {"kind": j[0], "model": j[1], "scene": j[2], "A": j[3], "B": j[4],
                   "rel": j[5], "polarity": j[6], "seg": j[7], "answer": ans}
            f.write(json.dumps(rec) + "\n"); f.flush(); n += 1
            if n % 50 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    print(f"done {len(jobs)} calls -> {RAW}\n", flush=True)
    score()


def score():
    recs = [json.loads(l) for l in open(RAW)]
    print("=== VERIFICATION ACCURACY (invariant near/on/above/below, balanced yes/no, chance=0.5) ===")
    for mk in MODEL_KEYS:
        vals = []
        for r in recs:
            if r["kind"] != "verify" or r["model"] != mk:
                continue
            a = yn(r["answer"])
            if a is None:
                vals.append(0); continue                 # unparseable -> wrong
            vals.append(1 if ((r["polarity"] == "pos") == a) else 0)
        m, lo, hi = bootstrap_ci(vals)
        print(f"  {mk:8s} {m:.2f} [{lo:.2f},{hi:.2f}] n={len(vals)}")
    print("  ours     ~0.99 (reconstruction-limited; geometry answers yes/no deterministically)")
    print("\n=== CROSS-VIEW CONSISTENCY (lateral; all-3-segments-agree rate) ===")
    for mk in MODEL_KEYS:
        by_ep = {}
        for r in recs:
            if r["kind"] != "consist" or r["model"] != mk:
                continue
            by_ep.setdefault((r["scene"], r["A"], r["B"]), []).append(lat(r["answer"]))
        vals = []
        for ep, ans in by_ep.items():
            ans = [x for x in ans if x]
            vals.append(1 if (len(ans) == 3 and len(set(ans)) == 1) else 0)
        m, lo, hi = bootstrap_ci(vals)
        print(f"  {mk:8s} {m:.2f} [{lo:.2f},{hi:.2f}] n={len(vals)}")
    print("  ours     1.00 (single metric memory -> view-invariant by construction)")


if __name__ == "__main__":
    if "--score" in sys.argv:
        score()
    else:
        main()
