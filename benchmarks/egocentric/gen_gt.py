#!/usr/bin/env python3
"""
Ground-truth episode generator for SpatialMem real evaluation (WACV).

Parses the consolidated 3D layout files (Wall/Door/Window/Bbox) of each scene and
derives GROUND-TRUTH PROPOSALS for three tasks, plus a human-verification sheet:

  * relation QA      : near / on / above / below / left / right / front / behind
  * object retrieval : object -> parent anchor (nearest wall) -> root->leaf path
  * description GT    : color + location phrase parsed from *_general_summary.txt

IMPORTANT (anti-circularity): geometry-derived relations are PROPOSALS only.
They must be human-verified against the original video (see the emitted *_verify.csv)
before being used as evaluation ground truth, and the comparison narrative should
lean on retrieval / nav / description / efficiency where this geometric prior does
not advantage our own system.

stdlib only. Usage:
  python eval/gen_gt.py                 # all configured scenes
  python eval/gen_gt.py --scene ht
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import os, re, json, math, glob, csv, argparse
from itertools import combinations

DATASET = paths.EGO_DATASET
OUT = paths.EGO_GT

SCENES = {
    "ht":           {"dir": f"{DATASET}/ht"},
    "yellow_dog":   {"dir": f"{DATASET}/yellow_dog"},
    "Replica_room": {"dir": f"{DATASET}/Replica_room"},
}

NEAR_THR = 1.2        # metres, centre-to-centre horizontal
ATTACH_THR = 0.6      # metres, object-to-wall
ON_Z_TOL = 0.25       # metres, bottom-of-A vs top-of-B
COLOR_WORDS = ["white","black","gray","grey","red","green","blue","yellow","brown",
               "beige","dark","light","wooden","wood","silver","gold","orange",
               "purple","pink","cream","tan","metallic","glass"]
LOC_PATTERNS = [r"against the wall", r"next to [\w\s]+", r"near (?:the |a )?[\w\s]+",
                r"in the corner", r"in the (?:center|centre)", r"beside [\w\s]+",
                r"under(?:neath)? [\w\s]+", r"on (?:the|top of) [\w\s]+",
                r"by the window", r"by the door"]


# ----------------------------- layout parsing -----------------------------
def _floats(s):
    return [float(x) for x in s.split(",") if x.strip() != ""]

def parse_layout(path):
    walls, doors, windows, objects = {}, {}, {}, {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            m = re.match(r"(\w+)=(Wall|Door|Window|Bbox)\((.*)\)\s*$", line)
            if not m:
                continue
            name, kind, body = m.group(1), m.group(2), m.group(3)
            if kind == "Wall":
                x1, y1, z1, x2, y2, z2, h, ang = _floats(body)
                walls[name] = {"id": name, "p1": (x1, y1), "p2": (x2, y2),
                               "z0": z1, "h": h}
            elif kind in ("Door", "Window"):
                parts = body.split(",", 1)
                ref = parts[0].strip()
                x, y, z, w, hh = _floats(parts[1])
                (doors if kind == "Door" else windows)[name] = {
                    "id": name, "wall": ref, "c": (x, y, z), "w": w, "h": hh}
            elif kind == "Bbox":
                parts = body.split(",")
                label = parts[0].strip()
                cx, cy, cz, ang, sx, sy, sz = _floats(",".join(parts[1:]))
                objects[name] = {"id": name, "label": label,
                                 "c": (cx, cy, cz), "ang": ang,
                                 "size": (sx, sy, sz)}
    return walls, doors, windows, objects


# ----------------------------- geometry -----------------------------
def hdist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def pt_seg_dist(p, s1, s2):
    vx, vy = s2[0] - s1[0], s2[1] - s1[1]
    wx, wy = p[0] - s1[0], p[1] - s1[1]
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, (wx * vx + wy * vy) / L2))
    px, py = s1[0] + t * vx, s1[1] + t * vy
    return math.hypot(p[0] - px, p[1] - py)

def nearest_wall(obj, walls):
    c = obj["c"][:2]
    best, bd = None, 1e9
    for w in walls.values():
        d = pt_seg_dist(c, w["p1"], w["p2"])
        if d < bd:
            best, bd = w, d
    return best, bd

def footprint_overlap(a, b):
    ax, ay, _ = a["c"]; asx, asy, _ = a["size"]
    bx, by, _ = b["c"]; bsx, bsy, _ = b["size"]
    return (abs(ax - bx) <= (asx + bsx) / 2) and (abs(ay - by) <= (asy + bsy) / 2)

def z_extent(o):
    cz = o["c"][2]; sz = o["size"][2]
    return cz - sz / 2, cz + sz / 2  # bottom, top

def vertical_relation(a, b):
    if not footprint_overlap(a, b):
        return None
    ab, at = z_extent(a); bb, bt = z_extent(b)
    if abs(ab - bt) <= ON_Z_TOL:
        return "on"           # A rests on top of B
    if ab >= bt - ON_Z_TOL:
        return "above"
    if at <= bb + ON_Z_TOL:
        return "below"
    return None

def entrance_frame(doors, objects):
    """Canonical viewpoint = a door, looking toward the object centroid."""
    if objects:
        gx = sum(o["c"][0] for o in objects.values()) / len(objects)
        gy = sum(o["c"][1] for o in objects.values()) / len(objects)
    else:
        gx = gy = 0.0
    if doors:
        d = next(iter(doors.values()))
        ex, ey = d["c"][0], d["c"][1]
    else:
        ex, ey = gx, gy - 3.0
    fx, fy = gx - ex, gy - ey
    n = math.hypot(fx, fy) or 1.0
    fwd = (fx / n, fy / n)
    right = (fwd[1], -fwd[0])          # rotate -90 deg in xy
    return (ex, ey), fwd, right

def lateral_relation(a, b, fwd, right):
    """A relative to B from the canonical entrance viewpoint."""
    dx = a["c"][0] - b["c"][0]; dy = a["c"][1] - b["c"][1]
    r = dx * right[0] + dy * right[1]
    f = dx * fwd[0] + dy * fwd[1]
    if abs(r) >= abs(f):
        return "right" if r > 0 else "left"
    return "front" if f > 0 else "behind"


# ----------------------------- descriptions -----------------------------
def load_summary(scene_dir, label):
    # NOTE: *_general_summary.txt / *_combined_summary.txt are vacuous boilerplate
    # ("Multiple descriptions ... shows consistent characteristics"). The real
    # attribute content lives in the per-frame description files, so prefer those.
    for pat in (f"{label}_describe/{label}_general_descriptions.txt",
                f"{label}_describe/{label}_multiplicity.txt",
                f"{label}_describe/{label}_detailed_descriptions.txt",
                f"{label}_describe/{label}_combined_summary.txt"):
        for p in glob.glob(os.path.join(scene_dir, pat)):
            try:
                txt = open(p).read().strip()
                if txt and "Multiple descriptions" not in txt[:60]:
                    return txt, p
            except OSError:
                pass
    return None, None

def extract_color_loc(text):
    """Aggregate colours by frequency across all per-frame mentions (the per-frame
    descriptions disagree, so we propose the most frequent and flag for verification)."""
    from collections import Counter
    low = text.lower()
    cnt = Counter()
    for c in COLOR_WORDS:
        n = len(re.findall(rf"\b{re.escape(c)}\b", low))
        if n:
            cnt[c] = n
    colors = [c for c, _ in cnt.most_common(3)]
    locs = []
    for pat in LOC_PATTERNS:
        m = re.search(pat, low)
        if m and m.group(0).strip() not in locs:
            locs.append(m.group(0).strip())
    return colors, locs[:2]


# ----------------------------- episode generation -----------------------------
def base_label(o):
    return o["label"].replace("_", " ")

def gen_relations(scene, walls, doors, windows, objects):
    eps = []
    _, fwd, right = entrance_frame(doors, objects)
    objs = list(objects.values())
    # object-object
    for a, b in combinations(objs, 2):
        d = hdist(a["c"], b["c"])
        if d <= NEAR_THR:
            eps.append(_rel(scene, a, b, "near",
                            f"Is the {base_label(a)} near the {base_label(b)}?",
                            needs_verify=False, dist=round(d, 2)))
        v = vertical_relation(a, b)
        if v:
            eps.append(_rel(scene, a, b, v,
                            f"Is the {base_label(a)} {v} the {base_label(b)}?",
                            needs_verify=False))
        lat = lateral_relation(a, b, fwd, right)
        eps.append(_rel(scene, a, b, lat,
                        f"From the entrance, is the {base_label(a)} to the "
                        f"{lat} of the {base_label(b)}?",
                        needs_verify=True))
    # object-anchor (attached / near wall, near window)
    for a in objs:
        w, wd = nearest_wall(a, walls)
        if w and wd <= ATTACH_THR:
            eps.append(_rel(scene, a, w, "attached",
                            f"Is the {base_label(a)} against {w['id']}?",
                            needs_verify=False, dist=round(wd, 2)))
        for win in windows.values():
            if hdist(a["c"], win["c"]) <= NEAR_THR + 0.5:
                eps.append(_rel(scene, a, win, "near",
                                f"Is the {base_label(a)} near {win['id']}?",
                                needs_verify=True))
    return eps

def _rel(scene, a, b, rel, q, needs_verify, dist=None):
    return {"task": "relation", "scene": scene,
            "A": a["id"], "A_label": a.get("label", a["id"]),
            "B": b["id"], "B_label": b.get("label", b["id"]),
            "relation_gt": rel, "query": q,
            "gt_answer": f"The {a.get('label', a['id'])} is {rel} the {b.get('label', b['id'])}.",
            "dist_m": dist, "needs_verify": needs_verify, "source": "geometry"}

def gen_retrieval(scene, walls, objects, scene_dir):
    eps = []
    for o in objects.values():
        w, _ = nearest_wall(o, walls)
        parent = w["id"] if w else "root"
        colors, locs = ([], [])
        summ, _ = load_summary(scene_dir, o["label"])
        if summ:
            colors, locs = extract_color_loc(summ)
        desc_q = (f"Find the {' '.join(colors)} {base_label(o)}".strip()
                  if colors else f"Find the {base_label(o)}")
        eps.append({"task": "retrieval", "scene": scene, "target": o["id"],
                    "target_label": o["label"], "query": desc_q,
                    "parent_gt": parent,
                    "path_gt": ["root", parent, o["id"]],
                    "has_description": bool(summ), "needs_verify": True,
                    "source": "geometry+desc"})
    return eps

def gen_description(scene, objects, scene_dir):
    eps = []
    for o in objects.values():
        summ, path = load_summary(scene_dir, o["label"])
        if not summ:
            continue
        colors, locs = extract_color_loc(summ)
        eps.append({"task": "description", "scene": scene, "object": o["id"],
                    "label": o["label"], "color_gt": colors, "loc_gt": locs,
                    "summary_excerpt": summ[:200], "summary_file": path,
                    "needs_verify": True, "source": "parsed_summary"})
    return eps


# ----------------------------- output -----------------------------
def write_outputs(scene, rel, ret, desc):
    os.makedirs(OUT, exist_ok=True)
    for name, data in (("relation", rel), ("retrieval", ret), ("description", desc)):
        with open(os.path.join(OUT, f"{scene}_{name}.json"), "w") as f:
            json.dump(data, f, indent=2)
    # one flat human-verification sheet
    sheet = os.path.join(OUT, f"{scene}_verify.csv")
    with open(sheet, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["task", "id", "query", "gt_proposal", "needs_verify",
                     "VERIFY(ok/no/fix)", "corrected_answer", "notes"])
        for e in rel:
            wr.writerow(["relation", f"{e['A']}|{e['B']}", e["query"],
                         e["gt_answer"], e["needs_verify"], "", "", ""])
        for e in ret:
            wr.writerow(["retrieval", e["target"], e["query"],
                         " -> ".join(e["path_gt"]), e["needs_verify"], "", "", ""])
        for e in desc:
            wr.writerow(["description", e["object"], f"color/loc of {e['label']}",
                         f"color={e['color_gt']} loc={e['loc_gt']}",
                         e["needs_verify"], "", "", ""])
    return sheet


def run_scene(scene, cfg):
    layouts = [p for p in glob.glob(os.path.join(cfg["dir"], "*layout*.txt"))
               if "inverse" not in p]
    if not layouts:
        print(f"[{scene}] no layout file -> skip"); return None
    layout = sorted(layouts)[0]
    walls, doors, windows, objects = parse_layout(layout)
    rel = gen_relations(scene, walls, doors, windows, objects)
    ret = gen_retrieval(scene, walls, objects, cfg["dir"])
    desc = gen_description(scene, objects, cfg["dir"])
    sheet = write_outputs(scene, rel, ret, desc)
    n_desc_objs = sum(1 for e in ret if e["has_description"])
    print(f"[{scene}] layout={os.path.basename(layout)} | "
          f"walls={len(walls)} doors={len(doors)} windows={len(windows)} "
          f"objects={len(objects)} ({n_desc_objs} with descriptions)")
    print(f"         relation={len(rel)}  retrieval={len(ret)}  "
          f"description={len(desc)}  -> {sheet}")
    auto = sum(1 for e in rel if not e["needs_verify"])
    print(f"         relation auto-confident={auto}  needs-human-verify={len(rel)-auto}")
    return {"scene": scene, "objects": len(objects), "walls": len(walls),
            "relation": len(rel), "retrieval": len(ret), "description": len(desc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=None)
    args = ap.parse_args()
    scenes = {args.scene: SCENES[args.scene]} if args.scene else SCENES
    summary = []
    for s, cfg in scenes.items():
        r = run_scene(s, cfg)
        if r:
            summary.append(r)
    print("\n=== SUMMARY ===")
    for r in summary:
        print(f"  {r['scene']:14s} obj={r['objects']:3d} walls={r['walls']:3d} "
              f"rel={r['relation']:4d} ret={r['retrieval']:3d} desc={r['description']:3d}")


if __name__ == "__main__":
    main()
