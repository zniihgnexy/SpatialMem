#!/usr/bin/env python3
"""Copy the queryable index of built scenes out of a build tree.

A build tree holds frames, point clouds and reconstruction intermediates
(about 30 MB per scene).  The index a query reads is a few kilobytes:

    <scene>_images_layout.txt            anchors and coarse object boxes
    <scene>_images_layout_inverse.txt
    <scene>_sweep_objects.json           open-vocabulary object nodes
    build_report.json, transformation_parameters.txt, floor_plane_model.txt

These files are enough for the anchor / object / metric-geometry queries.  The
answerers read two kinds of evidence beyond them, which are opt-in here:

  --with-text      per-view captions and 2D detection boxes
                   (<label>_describe/*.txt, <label>_boxes/*.txt and the box
                   files under anno_result_image/); used for
                   descriptions and for "which appeared first" evidence
  --with-geometry  the aligned point cloud and sparse/points3D.txt (about
                   10 MB per scene); used for the room-area estimate from
                   points and for first-appearance evidence from tracks

With both flags an exported scene holds everything the text and geometry
answerers read (images are never copied, so the modes that attach frames
still need the build tree).  This equivalence has not been regression-tested:
keep the full tree when exact reproduction matters.  Only scenes whose build
report says "ok" are exported.

Usage:
  export_memory_index.py --out memories_index [--with-text] [--with-geometry]
                         [--scenes a b ...]
"""
import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from spatialmem import paths  # noqa: E402

FILES = ("{scene}_images_layout.txt", "{scene}_images_layout_inverse.txt",
         "{scene}_sweep_objects.json", "build_report.json",
         "transformation_parameters.txt", "floor_plane_model.txt")


def build_ok(scene_dir):
    try:
        return json.load(open(os.path.join(scene_dir, "build_report.json"))).get("status") == "ok"
    except (OSError, ValueError):
        return False


def export_scene(scene_dir, out_dir, with_text, with_geometry):
    scene = os.path.basename(scene_dir)
    dst = os.path.join(out_dir, scene)
    os.makedirs(dst, exist_ok=True)
    n_bytes = 0
    sources = [os.path.join(scene_dir, f.format(scene=scene)) for f in FILES]
    if with_text:
        sources += glob.glob(os.path.join(scene_dir, "*_describe", "*.txt"))
        sources += glob.glob(os.path.join(scene_dir, "*_boxes", "*.txt"))
        sources += glob.glob(os.path.join(scene_dir, "anno_result_image", "*", "*.txt"))
    if with_geometry:
        sources += [os.path.join(scene_dir, f"{scene}_images_aligned.ply"),
                    os.path.join(scene_dir, "sparse", "points3D.txt")]
    for src in sources:
        if not os.path.isfile(src):
            continue
        target = os.path.join(dst, os.path.relpath(src, scene_dir))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(src, target)
        n_bytes += os.path.getsize(src)
    return n_bytes


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenes-root", default=paths.SCENES_ROOT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-text", action="store_true")
    ap.add_argument("--with-geometry", action="store_true")
    ap.add_argument("--scenes", nargs="*", default=None)
    args = ap.parse_args()

    names = args.scenes or sorted(os.listdir(args.scenes_root))
    n_scenes = total = 0
    for name in names:
        scene_dir = os.path.join(args.scenes_root, name)
        if not build_ok(scene_dir):
            continue
        total += export_scene(scene_dir, args.out, args.with_text, args.with_geometry)
        n_scenes += 1
    print(f"exported {n_scenes} scenes, {total / 2**20:.2f} MB -> {args.out}")


if __name__ == "__main__":
    main()
