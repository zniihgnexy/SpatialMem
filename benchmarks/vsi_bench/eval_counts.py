#!/usr/bin/env python3
"""Validate the sweep against VSI object_counting ground truth.

For every object_counting question of the given scenes, compare:
  layout  = count from the SpatialLM layout alone (Bbox classes + Door/Window)
  sweep   = count of matching sweep objects
  aug     = layout + sweep (what the answerer would see)
  gt      = VSI ground truth

Category matching uses semantics.same_semantic_class (synonym groups +
singularized head noun), i.e. the same rule the sweep uses for layout
suppression, so the eval measures what the pipeline actually delivers.

Usage:
  python3 eval_counts.py --scenes scene0207_02 scene0645_00 0d2ee665be c4c04e6d6c
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import json
import os
import re

from spatialmem.semantics import same_semantic_class  # noqa: E402

VSI_JSONL = paths.VSI_QUESTIONS
SCENES_ROOT = paths.SCENES_ROOT
BBOX_RE = re.compile(r"bbox_\d+=Bbox\(([^,]+),")
Q_RE = re.compile(r"How many (.+?)\(s\)", re.IGNORECASE)


def layout_classes(scene):
    path = os.path.join(SCENES_ROOT, scene, f"{scene}_images_layout.txt")
    classes = []
    if not os.path.isfile(path):
        return classes
    for ln in open(path):
        ln = ln.strip()
        m = BBOX_RE.match(ln)
        if m:
            classes.append(m.group(1).strip().lower().replace("_", " "))
        elif re.match(r"door_\d+=Door\(", ln):
            classes.append("door")
        elif re.match(r"window_\d+=Window\(", ln):
            classes.append("window")
    return classes


def sweep_labels(scene, tpl):
    path = tpl.format(root=SCENES_ROOT, scene=scene)
    if not os.path.isfile(path):
        return None
    d = json.load(open(path))
    return [o["label"] for o in d["objects"]]


def count_matching(labels, category):
    return sum(1 for lb in labels if same_semantic_class(lb, category))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--vsi", default=VSI_JSONL)
    ap.add_argument("--sweep_tpl",
                    default="{root}/{scene}/{scene}_sweep_objects.json",
                    help="path template for sweep files ({root}, {scene})")
    args = ap.parse_args()

    questions = []
    for ln in open(args.vsi):
        d = json.loads(ln)
        if (d.get("question_type") == "object_counting"
                and str(d.get("scene_name")) in set(args.scenes)):
            m = Q_RE.search(d["question"])
            if not m:
                continue
            questions.append((str(d["scene_name"]), m.group(1).strip().lower(),
                              int(d["ground_truth"])))

    rows = []
    for scene, cat, gt in sorted(questions):
        lay = layout_classes(scene)
        sw = sweep_labels(scene, args.sweep_tpl)
        n_lay = count_matching(lay, cat)
        n_sw = count_matching(sw, cat) if sw is not None else 0
        rows.append((scene, cat, gt, n_lay, n_sw, n_lay + n_sw,
                     "-" if sw is not None else "NO_SWEEP_FILE"))

    hdr = f"{'scene':<14} {'category':<12} {'GT':>3} {'layout':>6} {'sweep':>5} {'aug':>4}  note"
    print(hdr)
    print("-" * len(hdr))
    rel_before, rel_after, overshoot = [], [], 0
    for scene, cat, gt, n_lay, n_sw, n_aug, note in rows:
        print(f"{scene:<14} {cat:<12} {gt:>3} {n_lay:>6} {n_sw:>5} {n_aug:>4}  {note}")
        rel_before.append(abs(n_lay - gt) / max(gt, 1))
        rel_after.append(abs(n_aug - gt) / max(gt, 1))
        if n_aug > 2 * gt:
            overshoot += 1
    n = max(len(rows), 1)
    print("-" * len(hdr))
    print(f"questions={len(rows)}  mean_rel_err layout-only={sum(rel_before)/n:.3f}  "
          f"augmented={sum(rel_after)/n:.3f}  overshoots(>2xGT)={overshoot}")


if __name__ == "__main__":
    main()
