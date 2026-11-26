# Memory format

`pipeline/build_scene.sh <scene> <video>` writes one directory, `work/scenes/<scene>/`. That
directory *is* the memory: plain text, JSON, a point cloud and image crops, with no database
behind it. `spatialmem/spatial_memory.py` loads it with numpy and nothing else.

```
work/scenes/<scene>/
├── images/000001.jpg … 000064.jpg         sampled frames, in time order
├── sparse/                                reconstruction in COLMAP format
│   ├── cameras.{bin,txt}  images.{bin,txt}  points3D.{bin,txt}
│   └── points.ply                         point cloud before alignment
├── <scene>_images_aligned.ply             point cloud in the upright metric frame
├── floor_plane_model.txt                  floor plane a b c d (pre-alignment frame)
├── transformation_parameters.txt          floor_z, yaw, R_floor, metric scale
├── <scene>_images_layout.txt              ★ Level 1 + coarse Level 2: walls, doors, windows, boxes
├── <scene>_images_layout_inverse.txt      the boxes mapped back to the reconstruction frame
├── <scene>_sweep_objects.json             ★ Level 2: open-vocabulary object nodes
├── <label>_boxes/NNNNNN.jpg_boxes.txt     per-frame 2D detections of one layout class
├── <label>_describe/                      Level 3: per-view captions and evidence crops
├── anno_result_image/<label>/             annotated frames (visual check of the detections)
└── build_report.json                      status, counts, per-stage seconds
```

The two ★ files (with the inverse layout) are the **queryable index**: the anchors and
object nodes with their metric geometry. This is what the 14.3 KB median per scene in the
paper measures (`benchmarks/scannet_suite/scalability.py`; about 60 nodes). The captions,
2D boxes, crops and frames are evidence the index links to, and `sparse/` and the `.ply`
files are reconstruction intermediates.

Not every answer comes from the index alone. The VSI-Bench answerer also reads the aligned
point cloud (one of its room-area estimates) and `sparse/points3D.txt` (which frame first
observed an object), and descriptions and appearance order use the Level-3 text files.
`tools/export_memory_index.py` copies the index out of a build tree, with `--with-text` and
`--with-geometry` for those two kinds of evidence.

## Coordinate frame

After stage 3 the scene is in an upright, metric, allocentric frame: `+z` is up, the floor is
at `z ≈ 0`, the longest floor edge is aligned with `x`, and one unit is one metre. The scale
is set by stretching the reconstructed height to the ceiling-height prior (2.5 m unless
`CEILING_HEIGHT` is given); no dataset pose, depth or intrinsics enter the construction.

`sparse/` stays in VGGT's native frame. The similarity that relates the two is
`X_aligned = s · R_floor · X_orig + T`, with `R_floor` and `s` in
`transformation_parameters.txt`; `spatial_memory.read_transform_params` and
`pipeline/check_transform.py` recover and verify it.

## Level 1 — structural anchors: `<scene>_images_layout.txt`

One entity per line, written by SpatialLM on the aligned cloud:

```
wall_0=Wall(x1,y1,z1,x2,y2,z2,height,thickness)      two floor endpoints, metres
door_0=Door(wall_3,cx,cy,cz,width,height)            centre, attached to wall_3
window_0=Window(wall_6,cx,cy,cz,width,height)
bbox_0=Bbox(sofa,cx,cy,cz,rot_z,sx,sy,sz)            centre, yaw in radians, full extents
```

Walls, doors and windows are the anchors of the hierarchy. The `Bbox` lines are the coarse
furniture-level objects that seed Level 2; their extents are authoritative for metric
questions (size, distance).

## Level 2 — object nodes: `<scene>_sweep_objects.json`

SpatialLM names large furniture only. The detection sweep (stage 6) runs GroundingDINO with a
fixed 234-class vocabulary (`pipeline/sweep_vocab.json`) over 40 uniformly spaced frames,
lifts each detection to 3D through the sparse points that project into its box, and fuses
detections across views.

```json
{
  "scene": "scene0207_02", "sweep_version": "v2", "vocab_version": "sweepvocab_v1",
  "params": { "...": "thresholds used for this file" },
  "stats":  { "...": "detections kept and dropped at each filter" },
  "objects": [
    { "label": "refrigerator",
      "center": [3.03, -2.32, 0.82],     "size": [0.83, 0.50, 0.94],
      "n_views": 3, "first_frame": "000027.jpg", "conf": 0.86, "n_pts": 971 }
  ]
}
```

`center` and `size` are metres in the aligned frame (axis-aligned box from robust
percentiles of the lifted points). `n_views` is the number of distinct frames supporting the
node (at least 2 are required), and `first_frame` is its first sighting, which answers
"which appeared first" questions.

The loader pools both sources: layout boxes are `kind="bbox"`, sweep nodes `kind="sweep"`,
doors and windows `kind="door"` / `"window"`. Setting `SPATIALMEM_NO_SWEEP=1` (or passing
`--no-sweep` to an answering script) drops the sweep nodes, which is the object-layer
ablation.

## Level 3 — descriptions and evidence: `<label>_boxes/`, `<label>_describe/`

For each layout class the object stage finds the frames that observe it, detects it there,
masks it with SAM and captions the masked region with the Describe Anything Model.

- `<label>_boxes/NNNNNN.jpg_boxes.txt` — normalised `cx cy w h` boxes for frame `NNNNNN`. A
  file containing `[]` means the frame was checked and nothing was detected; only non-empty
  files count as evidence that the object is visible in that frame.
- `<label>_describe/NNNNNN.jpg` — the evidence crop: the frame with the mask contour and box
  drawn.
- `<label>_describe/<label>_NNNNNN.txt` — a per-view description of the object in that
  frame, written by the same pass that saves the evidence crop.
- `<label>_describe/<label>_general_descriptions.txt`,
  `<label>_detailed_descriptions.txt`, `<label>_multiplicity.txt` — the three prompts
  (appearance of the object, the object in its surroundings, how to tell instances apart),
  one `frame: text` entry per view.
- `<label>_describe/*_summary.txt` — placeholders. The build makes no API calls, so the
  scene-level text is not written here.

The two description layers of the paper map onto these files as follows. **Layer 1** is the
per-view text above: tied to a frame, free to change with viewpoint and occlusion.
**Layer 2** keeps only what recurs across views. It is computed from the Layer-1 files by a
language model after the build (`benchmarks/egocentric/consolidate_desc.py`; the same
consolidation is evaluated in `benchmarks/scannet_suite/description_quality.py`).

## Reading a memory

```python
from spatialmem import spatial_memory as sm

mem = sm.SceneMemory("work/scenes/my_room")
mem.layout.walls, mem.layout.doors, mem.layout.windows   # Level-1 anchors
mem.instances(["chair"])       # object nodes whose label matches
mem.count(["chair"])
mem.room_area()                # floor area estimates in m²
mem.evidence_frames()          # label -> frames in which it was detected
mem.describe_texts()           # label -> {frame -> per-view caption}

a, b = mem.instances(["sofa"])[0], mem.instances(["table"])[0]
sm.surface_distance(a, b)      # closest-surface distance between two boxes, metres
```

Two ready-made views of a memory:

```bash
# the text a language model is given (room, anchors, objects, descriptions)
python benchmarks/openeqa/serialize_memory.py work/scenes/my_room

# the same without the open-vocabulary nodes, or with raw per-view captions
python benchmarks/openeqa/serialize_memory.py work/scenes/my_room --no-sweep
python benchmarks/openeqa/serialize_memory.py work/scenes/my_room --layer layer1
```

Example output (ScanNet `scene0207_02`, built from its VSI-Bench video):

```
Spatial memory of one indoor scene (scene0207_02), built from RGB video only. Coordinates are metric, z is up.
Room floor area about 28.5 m^2, ceiling height about 2.9 m.
Structural layer: 18 walls, 3 doors, 2 windows.
  door_0: at (3.9, -1.5) m, width 1.2 m, height 2.3 m
  window_0: at (-0.2, 2.7) m, width 3.2 m, height 2.1 m
Object layer: 100 nodes.
  sofa (id bbox_0): centre (-0.4, -1.1, 0.4) m, size 259x156x88 cm, against wall_5
      description: A dark brown, upholstered sofa with a plush backrest and seat cushions, ...
  refrigerator (id bbox_5): centre (2.0, 1.6, 0.9) m, size 94x66x188 cm, against wall_13
  mini fridge (id sweep_31): centre (3.9, -1.9, 0.5) m, size 41x79x104 cm, against wall_3, seen in 2 views
```

## `build_report.json`

```json
{
  "scene": "scene0207_02", "status": "ok", "n_frames": 64, "geo_mode": "noba",
  "layout_counts": {"wall": 18, "door": 3, "window": 2, "bbox": 18},
  "bbox_labels": ["sofa", "dining_chair", "..."],
  "described_objects": ["sofa", "refrigerator", "..."],
  "stage_seconds": {"frames": 2, "vggt_ba": 39, "align": 3, "spatiallm": 23,
                    "convert_inverse": 7, "objects_dam": 171, "total": 245}
}
```

A failed build has `"status": "failed"` and the name of the stage that stopped
(`frames`, `vggt`, `vggt_too_sparse`, `align`, `align_degenerate_scale`, `spatiallm`,
`convert`, `inverse`, `objects`). `stage_seconds` covers stages 1–5; the sweep records its own
timing in the `stats` of its JSON file.

## Matched-input variant

`benchmarks/scannet_suite/rgbd/build_scene_rgbd.sh` writes the same layout under
`work/rgbd/scenes/<scene>/` from posed RGB-D instead of VGGT: the cloud is fused directly in
the ScanNet frame, `transformation_parameters.txt` is an identity stub, and there is no
`sparse/`. Every reader in this repository treats the two kinds of scene directory alike.
