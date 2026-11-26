#!/usr/bin/env python3
"""Serialise one SpatialMem scene memory into a compact text context.

OpenEQA asks free-form questions, so unlike the VSI answerer (one handler per
templated question type) the memory is handed to the language model as text.
This is the same interface the published "ConceptGraphs captions" and "sparse
voxel map captions" rows of OpenEQA use, which is what makes those rows a fair
point of comparison: the difference is what the text contains, not how it is
consumed.

The serialisation is anchor-first, mirroring the representation: room extent,
then the structural layer (walls, doors, windows), then object nodes grouped
under the anchor each is nearest to, then the two description layers. Nothing
here reads the source frames -- only the queryable index.

Runs on the remote host; no GPU and no network.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402


import os
import sys
from typing import Dict, List, Optional, Sequence

from spatialmem import spatial_memory  # noqa: E402
from spatialmem.spatial_memory import Obj, SceneMemory, surface_distance  # noqa: E402

# An anchor is only named as a parent if the object is plausibly against it.
ANCHOR_MAX_DIST_M = 1.5
# Cap the object list so the context stays inside a sane prompt budget; the
# median memory holds ~60 nodes, so this only bites on the largest scenes.
MAX_OBJECTS = 120
# Sweep boxes below this many supporting views are lifted from too few
# correspondences to be worth naming.
MIN_SWEEP_VIEWS = 2


def load_memory(scene_dir: str, use_sweep: bool = True) -> SceneMemory:
    """Construct a SceneMemory, optionally without the object-node layer.

    `USE_SWEEP` is a module global in spatial_memory that gates whether the
    detection sweep is parsed at all, so the ablation is the same single
    switch the VSI runs use rather than a second code path.
    """
    prev = spatial_memory.USE_SWEEP
    spatial_memory.USE_SWEEP = use_sweep
    try:
        return SceneMemory(scene_dir)
    finally:
        spatial_memory.USE_SWEEP = prev


def _wall_span(w: dict) -> float:
    return ((w["x2"] - w["x1"]) ** 2 + (w["y2"] - w["y1"]) ** 2) ** 0.5


def _wall_as_obj(w: dict, index: int) -> Obj:
    """A wall as a thin box, so the same distance helpers apply to it."""
    return Obj(
        label="wall",
        cx=(w["x1"] + w["x2"]) / 2.0,
        cy=(w["y1"] + w["y2"]) / 2.0,
        cz=w.get("height", 2.5) / 2.0,
        rot=spatial_memory._wall_angle(w),
        sx=max(_wall_span(w), 1e-3),
        sy=max(w.get("thickness", 0.1), 1e-3),
        sz=max(w.get("height", 2.5), 1e-3),
        kind="wall",
        index=index,
    )


def anchors_of(mem: SceneMemory) -> List[Obj]:
    out = [_wall_as_obj(w, i) for i, w in enumerate(mem.layout.walls)]
    out.extend(mem.layout.doors)
    out.extend(mem.layout.windows)
    return out


def object_nodes(mem: SceneMemory) -> List[Obj]:
    """Layout boxes first, then sufficiently supported sweep boxes."""
    out = list(mem.layout.boxes)
    for o in getattr(mem, "sweep", []) or []:
        if o.n_views >= MIN_SWEEP_VIEWS:
            out.append(o)
    out.sort(key=lambda o: -o.volume)
    return out[:MAX_OBJECTS]


def nearest_anchor(obj: Obj, anchors: Sequence[Obj]) -> Optional[Obj]:
    best, best_d = None, float("inf")
    for a in anchors:
        d = surface_distance(obj, a)
        if d < best_d:
            best, best_d = a, d
    if best is None or best_d > ANCHOR_MAX_DIST_M:
        return None
    return best


def _anchor_name(a: Obj) -> str:
    return f"{a.kind}_{a.index}" if a.kind == "wall" else f"{a.label}_{a.index}"


def _room_line(mem: SceneMemory) -> str:
    area = mem.room_area()
    cands = [v for v in (area.get("walls"), area.get("allpts")) if v]
    if not cands:
        cands = [area["hull"]] if area.get("hull") else []
    if not cands:
        return "Room extent: unknown."
    heights = [w.get("height") for w in mem.layout.walls if w.get("height")]
    h = f", ceiling height about {max(heights):.1f} m" if heights else ""
    return f"Room floor area about {max(cands):.1f} m^2{h}."


def _anchor_block(anchors: Sequence[Obj]) -> List[str]:
    lines = []
    walls = [a for a in anchors if a.kind == "wall"]
    doors = [a for a in anchors if a.kind == "door"]
    wins = [a for a in anchors if a.kind == "window"]
    lines.append(
        f"Structural layer: {len(walls)} walls, {len(doors)} doors, "
        f"{len(wins)} windows.")
    for a in doors + wins:
        lines.append(
            f"  {_anchor_name(a)}: at ({a.cx:.1f}, {a.cy:.1f}) m, "
            f"width {a.sx:.1f} m, height {a.sz:.1f} m")
    return lines


def _object_line(o: Obj, anchor: Optional[Obj], desc: Optional[str]) -> str:
    dims = (f"{o.sx * 100:.0f}x{o.sy * 100:.0f}x{o.sz * 100:.0f} cm")
    parts = [
        f"  {o.label} (id {o.kind}_{o.index}): centre "
        f"({o.cx:.1f}, {o.cy:.1f}, {o.cz:.1f}) m, size {dims}"
    ]
    if anchor is not None:
        parts.append(f"against {_anchor_name(anchor)}")
    if o.n_views:
        parts.append(f"seen in {o.n_views} views")
    line = ", ".join(parts)
    if desc:
        line += f"\n      description: {desc.strip()}"
    return line


def serialize(mem: SceneMemory, with_descriptions: bool = True,
              layer: str = "both") -> str:
    """Render the queryable index as text.

    layer: "both" uses the consolidated Layer-2 text and falls back to a
    per-view Layer-1 caption; "layer1" forces the raw per-view captions;
    "none" omits descriptions entirely.
    """
    anchors = anchors_of(mem)
    objs = object_nodes(mem)

    descs: Dict[str, str] = {}
    if with_descriptions and layer != "none":
        if layer in ("both", "layer2"):
            try:
                descs = dict(mem.descriptions() or {})
            except Exception:                      # noqa: BLE001 - optional
                descs = {}
        if layer in ("layer1", "both"):
            try:
                per_view = mem.describe_texts() or {}
            except Exception:                      # noqa: BLE001 - optional
                per_view = {}
            for label, by_frame in per_view.items():
                if layer == "layer1" or label not in descs:
                    if by_frame:
                        first = sorted(by_frame)[0]
                        descs[label] = by_frame[first]

    lines = [f"Spatial memory of one indoor scene ({mem.scene}), built from "
             f"RGB video only. Coordinates are metric, z is up.",
             _room_line(mem)]
    lines.extend(_anchor_block(anchors))
    lines.append(f"Object layer: {len(objs)} nodes.")
    for o in objs:
        lines.append(_object_line(o, nearest_anchor(o, anchors),
                                  descs.get(o.label)))
    return "\n".join(lines)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene_dir")
    ap.add_argument("--no-sweep", action="store_true",
                    help="drop the open-vocabulary object-node layer")
    ap.add_argument("--layer", default="both",
                    choices=["both", "layer1", "layer2", "none"])
    args = ap.parse_args()
    mem = load_memory(args.scene_dir, use_sweep=not args.no_sweep)
    print(serialize(mem, layer=args.layer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
