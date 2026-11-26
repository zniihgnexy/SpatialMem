#!/usr/bin/env python3
"""Scene preselection for the VSI-Bench and ScanNet-suite experiments.

Outputs <work>/scene_selection.json with:
  - per-source VSI scene inventory (questions per scene, video present)
  - suite_candidates: ScanNet scenes usable for the ScanNet suite
    (VSI questions + posed_images + aggregation GT, ranked by object count)
  - smoke_scenes: 2 scannet + 2 scannetpp + 2 arkitscenes for the D1 timing gate
Stdlib only; read-only except for the output JSON.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os
from collections import Counter, defaultdict

VSI_JSONL = paths.VSI_QUESTIONS
POSED = paths.SCANNET_POSED
SCANS = paths.SCANNET_SCANS
VIDEOS = {
    "scannet": os.path.join(paths.VSI_VIDEO_ROOT, "scannet"),
    "scannetpp": os.path.join(paths.VSI_VIDEO_ROOT, "scannetpp"),
    "arkitscenes": os.path.join(paths.VSI_VIDEO_ROOT, "arkitscenes"),
}
OUT = paths.SCENE_SELECTION

STRUCT_LABELS = {"wall", "floor", "ceiling", "door", "window", "doorframe"}


def main():
    per_scene_q = defaultdict(Counter)  # (dataset, scene) -> qtype counts
    with open(VSI_JSONL) as f:
        for line in f:
            r = json.loads(line)
            per_scene_q[(r["dataset"], r["scene_name"])][r["question_type"]] += 1

    inventory = {}
    for ds in VIDEOS:
        scenes = sorted({s for (d, s) in per_scene_q if d == ds})
        vids = set(os.listdir(VIDEOS[ds])) if os.path.isdir(VIDEOS[ds]) else set()
        inventory[ds] = {
            "n_scenes": len(scenes),
            "n_questions": sum(
                sum(per_scene_q[(ds, s)].values()) for s in scenes
            ),
            "missing_videos": [s for s in scenes if f"{s}.mp4" not in vids],
        }

    # --- ScanNet-suite candidates: scannet only (need GT) ---
    candidates = []
    for (ds, scene), qc in per_scene_q.items():
        if ds != "scannet":
            continue
        posed_dir = os.path.join(POSED, scene)
        agg = os.path.join(SCANS, scene, f"{scene}.aggregation.json")
        has_posed = os.path.isdir(posed_dir)
        has_agg = os.path.isfile(agg)
        n_obj = n_struct = 0
        labels = Counter()
        if has_agg:
            try:
                with open(agg) as f:
                    seg = json.load(f).get("segGroups", [])
                for g in seg:
                    lbl = (g.get("label") or "").lower()
                    labels[lbl] += 1
                    if lbl in STRUCT_LABELS:
                        n_struct += 1
                    else:
                        n_obj += 1
            except Exception:
                has_agg = False
        candidates.append(
            {
                "scene": scene,
                "vsi_questions": sum(qc.values()),
                "qtypes": dict(qc),
                "has_posed_images": has_posed,
                "has_aggregation": has_agg,
                "n_objects": n_obj,
                "n_structural": n_struct,
                "top_labels": labels.most_common(8),
            }
        )

    usable = [
        c
        for c in candidates
        if c["has_posed_images"] and c["has_aggregation"] and c["n_objects"] >= 10
    ]
    # rank: prefer many VSI questions and a mid-to-high object count
    usable.sort(key=lambda c: (c["vsi_questions"], c["n_objects"]), reverse=True)

    # --- smoke set: 2 per source; scannet from usable, others by video size spread ---
    smoke = {"scannet": [c["scene"] for c in usable[:2]]}
    for ds in ("scannetpp", "arkitscenes"):
        vids = sorted(
            (
                (os.path.getsize(os.path.join(VIDEOS[ds], v)), v[:-4])
                for v in os.listdir(VIDEOS[ds])
                if v.endswith(".mp4") and (ds, v[:-4]) in per_scene_q
            )
        )
        if vids:
            smoke[ds] = [vids[len(vids) // 4][1], vids[3 * len(vids) // 4][1]]

    out = {
        "inventory": inventory,
        "suite_candidates_top20": usable[:20],
        "n_usable_scannet": len(usable),
        "smoke_scenes": smoke,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(inventory, indent=2))
    print(f"usable scannet suite candidates: {len(usable)}")
    for c in usable[:14]:
        print(
            f"  {c['scene']}: vsi_q={c['vsi_questions']} obj={c['n_objects']} "
            f"struct={c['n_structural']}"
        )
    print("smoke:", json.dumps(smoke))
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
