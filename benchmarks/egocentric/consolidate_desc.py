#!/usr/bin/env python3
"""
Layer-2 description consolidation (makes the two-layer contribution real).

For each object, aggregates its inconsistent per-frame descriptions into ONE stable
scene-level description {color, material, location, summary} via an LLM call, choosing
the most consistent attributes. Replaces the vacuous boilerplate Layer-2.

Output: eval/pred/<scene>_consolidated.json  (scored by score_baselines.py).
  python eval/consolidate_desc.py            # scenes with per-frame descriptions
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import os, sys, json, glob, re, ast
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_baselines import ENV, _post          # reuse OpenRouter plumbing
from gen_gt import SCENES, parse_layout        # noqa: E402

PRED = paths.EGO_PRED
OR_BASE = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-4o"
VOCAB = ("white, black, gray, green, blue, red, brown, beige, dark, light, "
         "wooden, silver, tan, cream, orange, pink, gold, metallic, glass")

PROMPT = """You are consolidating multiple per-frame descriptions of the SAME object \
("{label}") seen from different viewpoints in one indoor room. They may disagree across \
frames. Produce ONE stable, scene-level description using the MOST CONSISTENT attributes \
(majority across frames).

Per-frame descriptions:
{descriptions}

Return ONLY a JSON object, no prose:
{{"color": [up to 3 most consistent colour words, drawn from: {vocab}],
  "material": "<one short phrase or ''>",
  "location": "<where in the room, one short phrase>",
  "summary": "<one sentence>"}}"""


def llm_json(prompt):
    key = ENV.get("OPENROUTER_API_KEY", "")
    r = _post(f"{OR_BASE}/chat/completions",
              {"model": MODEL, "temperature": 0, "max_tokens": 300,
               "messages": [{"role": "user", "content": prompt}]},
              {"Content-Type": "application/json", "Authorization": f"Bearer {key}",
               "HTTP-Referer": "https://spatialmem.eval", "X-Title": "spatialmem-eval"})
    txt = r["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", txt, re.S)
    s = m.group(0) if m else txt
    for fn in (json.loads, ast.literal_eval):
        try:
            return fn(s)
        except Exception:
            pass
    return {"color": [], "material": "", "location": "", "summary": txt[:160]}


def load_perframe(scene_dir, label):
    for pat in (f"{label}_describe/{label}_general_descriptions.txt",
                f"{label}_describe/{label}_multiplicity.txt"):
        for p in glob.glob(os.path.join(scene_dir, pat)):
            lines = [l.strip() for l in open(p) if l.strip()
                     and "Multiple descriptions" not in l]
            if lines:
                return lines
    return []


def consolidate(scene, cfg):
    lay = [p for p in glob.glob(os.path.join(cfg["dir"], "*layout*.txt"))
           if "inverse" not in p]
    if not lay:
        return
    _, _, _, objects = parse_layout(sorted(lay)[0])
    by_label = {}
    for o in objects.values():
        by_label.setdefault(o["label"], []).append(o["id"])
    out = []
    for label, ids in by_label.items():
        descs = load_perframe(cfg["dir"], label)
        if not descs:
            print(f"  [{scene}] {label}: no per-frame descriptions, skip")
            continue
        obj = llm_json(PROMPT.format(label=label.replace("_", " "),
                                     descriptions="\n".join(descs[:20]), vocab=VOCAB))
        obj["color"] = [c.lower().strip() for c in obj.get("color", []) if isinstance(c, str)]
        for oid in ids:
            out.append({"object": oid, "label": label, **obj})
        print(f"  [{scene}] {label}: color={obj.get('color')} loc={obj.get('location','')[:40]!r}")
    os.makedirs(PRED, exist_ok=True)
    json.dump(out, open(os.path.join(PRED, f"{scene}_consolidated.json"), "w"), indent=2)
    print(f"  -> {scene}_consolidated.json ({len(out)} objects)")


def main():
    for s, cfg in SCENES.items():
        print(f"=== {s} ===")
        try:
            consolidate(s, cfg)
        except Exception as e:
            print(f"  ERROR: {e}")


if __name__ == "__main__":
    main()
