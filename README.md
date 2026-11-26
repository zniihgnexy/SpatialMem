<h1 align="center">SpatialMem</h1>

<p align="center">
  <b>Metric-Aligned Long-Horizon Video Memory for Language Grounding and QA</b><br>
  WACV 2027
</p>

<p align="center">
  Xinyi Zheng*, Yunze Liu, Chi-Hao Wu, Fan Zhang, Hao Zheng, Wenqi Zhou,
  Walterio W. Mayol-Cuevas, Junxiao Shen†<br>
  University of Bristol · Memories.ai Research
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproducing-the-paper">Reproduce the paper</a> ·
  <a href="docs/INSTALL.md">Install</a> ·
  <a href="docs/DATA.md">Data</a> ·
  <a href="docs/MEMORY_FORMAT.md">Memory format</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/demo/spatialmem_demo.gif" width="800"
       alt="A room-tour video is rebuilt as a metric 3D room with walls, doors and windows; 77 objects are placed back into it; a question is answered from the frames the memory selects.">
</p>
<p align="center"><sub>
  Every panel, number and answer above is the real output for one VSI-Bench video
  (ScanNet <code>scene0645_00</code>).
  <a href="assets/demo/spatialmem_demo.mp4">Full-resolution video</a>
</sub></p>

SpatialMem turns a casually recorded RGB video of a room into a **persistent, queryable 3D
memory**. It rebuilds the room upright and in metres, finds the structural anchors (walls,
doors, windows), puts every object back into the room with its real size and place, and keeps
the frames and descriptions that support each of them. Questions are then answered from that
memory, not from a fresh pass over the video.

- **No special sensors.** Poses, depth and scale come from RGB alone; no dataset pose, depth or
  calibration enters the construction.
- **Metric and structured.** Objects hang off named anchors in one upright frame, so
  "how large", "how far", "left of the window" and "how many" are computed, not guessed.
- **Small.** The queryable index is about 14 KB per scene (around 60 nodes); building it takes
  a median of two minutes on one GPU and makes no API calls.
- **Grounded.** Every answer links back to 3D anchors and the frames that show them, and the
  memory can hand a vision-language model the few frames worth looking at.

## One video, end to end

<p align="center">
  <img src="assets/figures/real_example.jpg" width="100%"
       alt="The pipeline applied to a real capture: video frames, the rebuilt room with walls, doors and windows, per-view detection and description, objects placed in the room, and three uses of the memory.">
</p>

The top row is construction: **(1)** frames sampled from the walk-through, **(2)** the room
rebuilt with its walls, doors, window and the path the camera took, **(3)** each object found
in the frames that see it and described, **(4)** every object lifted back into the room.
The bottom row is what the memory then holds and does. For the question *"What is between the
two beds?"* it retrieves the frames linked to the beds, and the model answers *"a nightstand
with a lamp on it"*. Given the memory as text only, the same model says *"sofa"*; given eight
uniformly sampled frames, it replies that the images do not show what is between the beds.
Room area, object counts and egocentric directions are read off the geometry directly.

## How it works

<p align="center">
  <img src="assets/figures/pipeline_overview.png" width="100%"
       alt="Schematic of the pipeline: capture, recover camera and depth, alignment and metric scaling, spatial memory construction, object retrieval, navigation.">
</p>

| Stage | What happens | Built on |
|---|---|---|
| 1 · Frames | about 64 frames sampled uniformly from the video | ffmpeg |
| 2 · Geometry | camera poses, depth and a point cloud from RGB | [VGGT](https://github.com/facebookresearch/vggt) |
| 3 · Metric frame | floor plane fitted, scene turned upright, scale set by a 2.5 m ceiling-height prior | this repository |
| 4 · Anchors | walls, doors, windows and coarse furniture boxes | [SpatialLM](https://github.com/manycore-research/SpatialLM) |
| 5 · Objects | detected per view, masked, described, linked to evidence frames | [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO), [SAM](https://huggingface.co/facebook/sam-vit-huge), [Describe Anything](https://github.com/NVlabs/describe-anything) |
| 6 · Object nodes | open-vocabulary detections lifted to 3D and fused across views | this repository |

The geometry stage only has to deliver poses and a point cloud, so it is swappable; every
number in the paper uses VGGT. The guidance (navigation) use shown at the right of the
schematic is a qualitative demonstration in the paper and is not part of this release.

<table>
<tr>
<td width="44%" valign="top">
  <img src="assets/figures/memory_tree.png" alt="Tree-structured scene memory with structural anchors, objects and two-layer descriptions.">
</td>
<td valign="top">

**The memory is a tree, not a bag of frames.**

- **Level 1 — structure.** Walls, doors and windows as oriented planes and boxes. They are
  the anchors everything else is attached to, and they prune the search for any query.
- **Level 2 — objects.** 3D boxes with their supporting views: coarse furniture from the
  layout model, plus open-vocabulary nodes lifted from 2D detections.
- **Level 3 — descriptions.** Per-view text tied to a frame, and scene-level text that
  keeps only what recurs across views.

Because the frame is upright and metric, vertical relations (*on*, *above*, *below*) are
evaluated once in 3D, and distances, sizes and areas are plain geometry.
A built scene is a directory of text, JSON and crops with no database behind it;
[docs/MEMORY_FORMAT.md](docs/MEMORY_FORMAT.md) describes every file.

```python
from spatialmem import spatial_memory as sm

mem = sm.SceneMemory("work/scenes/my_room")
mem.count(["chair"])          # how many
mem.room_area()               # floor area, m²
a, b = mem.instances(["sofa"])[0], mem.instances(["table"])[0]
sm.surface_distance(a, b)     # metres
```

</td>
</tr>
</table>

## What the memory is good for, and where it is not

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/figures/results_dark.png">
    <img src="assets/figures/results_light.png" width="100%"
         alt="Three result panels: VSI-Bench score per task for SpatialMem, LLaVA-Video-7B and SpatialMem without object nodes; OpenEQA LLM-Match against the number of frames for memory-selected and uniformly sampled frames; ScanNet-suite parent accuracy and retrieval success for ConceptGraphs and the two SpatialMem variants.">
  </picture>
</p>

- **VSI-Bench** (288 videos, 5,130 questions, RGB only). 37.5 overall against 35.7 for a
  same-size frame-based model run through the same scorer. The intervals overlap, so this is
  a different task profile rather than a better average: the margin sits where a metric memory
  should earn it (room size 41.4 against 24.4), and counting is well behind, limited by how
  many objects the memory covers. Adding the open-vocabulary object nodes is worth +3.0.
- **OpenEQA, episodic memory** (953 questions). Serialised to text, the memory scores below
  the no-frames control (35.1 against 44.5): text alone is not enough for open-vocabulary
  questions. Used to **choose the evidence frames**, it matches uniform sampling at eight
  frames and pulls ahead as the budget tightens, with every answer tied to 3D evidence.
- **ScanNet suite** (12 scenes, official annotations). With matched input, the anchor
  hierarchy names the correct structural parent of a retrieved object in 24 % of queries;
  an open-vocabulary 3D scene graph essentially cannot (1 %). ConceptGraphs finds more
  objects outright, so this is a capability difference, not an overall win.

| Evaluation | Result | Code |
|---|---|---|
| VSI-Bench | 37.5 overall (34.5 without object nodes; LLaVA-Video-7B re-run 35.7) | [`benchmarks/vsi_bench/`](benchmarks/vsi_bench) |
| OpenEQA EM-EQA, ScanNet | 62.0 with 8 memory-selected frames vs 61.6 uniform; 52.7 vs 50.0 at 2 frames | [`benchmarks/openeqa/`](benchmarks/openeqa) |
| ScanNet suite | parent accuracy 0.24 (matched input) vs 0.01 for ConceptGraphs | [`benchmarks/scannet_suite/`](benchmarks/scannet_suite) |

The figure is drawn by `tools/make_readme_figures.py` from the stored prediction files in
[`results/`](results), which is also where every number above can be recomputed from.

## Quick start

Requirements: Linux, an NVIDIA GPU (developed on RTX A6000, 48 GB), conda, ffmpeg, git.

```bash
git clone https://github.com/zniihgnexy/SpatialMem.git && cd SpatialMem

# 1. third-party code at the pinned commits, then the environment
setup/install_third_party.sh core
#    -> follow docs/INSTALL.md to create the environment and install the checkouts

# 2. model weights
setup/download_checkpoints.sh core

# 3. configuration (paths have working defaults; the key is only for benchmarks)
cp .env.example .env
python3 -m spatialmem.paths --check

# 4. build the memory of your own video
pipeline/build_scene.sh my_room /path/to/my_room.mp4 0
#    -> work/scenes/my_room/   (docs/MEMORY_FORMAT.md describes the result)

# 5. look at it
python benchmarks/openeqa/serialize_memory.py work/scenes/my_room
```

Step 5 prints the memory the way a language model sees it: room extent, anchors, and every
object with its metric position, size, supporting anchor and description.

```
Spatial memory of one indoor scene (scene0207_02), built from RGB video only. Coordinates are metric, z is up.
Room floor area about 28.5 m^2, ceiling height about 2.9 m.
Structural layer: 18 walls, 3 doors, 2 windows.
  door_0: at (3.9, -1.5) m, width 1.2 m, height 2.3 m
Object layer: 100 nodes.
  sofa (id bbox_0): centre (-0.4, -1.1, 0.4) m, size 259x156x88 cm, against wall_5
      description: A dark brown, upholstered sofa with a plush backrest and seat cushions, ...
  mini fridge (id sweep_31): centre (3.9, -1.9, 0.5) m, size 41x79x104 cm, against wall_3, seen in 2 views
```

For a good capture, walk the room once, slowly, and let the floor and part of the ceiling
come into view. If you know the real ceiling height, pass it with `CEILING_HEIGHT=2.7`.

## Reproducing the paper

**Without a GPU, a dataset or an API key.** The prediction files behind every table are in
`results/`, so the tables can be recomputed directly:

```bash
pip install -r requirements.txt
setup/restore_paper_results.sh                  # results/ -> work/, unpack the LLM caches
python benchmarks/vsi_bench/metrics.py work/outputs/vsi_memory_answers_v2.jsonl --mode official
python benchmarks/scannet_suite/score_suite.py
python benchmarks/openeqa/score_llm_match.py work/openeqa/openeqa_ours_evidence_k8_notext.jsonl
```

**From scratch.** Full instructions, in order, are in [docs/REPRODUCE.md](docs/REPRODUCE.md).
In short:

```bash
setup/download_data.sh all                      # VSI-Bench + OpenEQA questions and videos
python tools/queue/enqueue.py vsi               # one build job per VSI-Bench scene
python tools/queue/queue_runner.py              # runs them on the free GPUs

python benchmarks/vsi_bench/answer_from_memory.py --scenes all --llm-fallback \
    --workers 16 --out work/outputs/vsi_memory_answers_v2.jsonl --score
```

Scoring is deterministic and answering is deterministic given the memories and the cached
model responses; building is not bit-reproducible (the layout model samples), so a rebuilt
memory differs slightly from ours.

## Repository layout

```
spatialmem/              shared library
  paths.py               every path, configurable by environment variable or .env
  spatial_memory.py      memory loader + deterministic metric geometry (no GPU, no LLM)
  semantics.py           open-vocabulary label matching
  llm_client.py          cached OpenAI-compatible client (OpenRouter by default)
pipeline/                memory construction
  build_scene.sh         video → memory, the one command to run
  vggt_to_colmap.py  point_cloud_align.py  inverse_align.py  convert_txt.py
  retrieve_objects.py  sweep_scene.py  sweep_vocab.json
benchmarks/
  vsi_bench/             answer from memory, official scorer, frame baseline, CIs
  openeqa/               text memory, evidence-frame retrieval, frame baselines, LLM-Match
  scannet_suite/         annotation-derived ground truth, answering, scoring, audit pages
    conceptgraphs/       ConceptGraphs baseline (posed RGB-D)
    rgbd/                SpatialMem-RGBD, the matched-input variant
  egocentric/            self-recorded captures: ground truth, verifier page, baselines
tools/                   multi-GPU job queue, memory export, README figures
results/                 the paper's stored predictions, suite ground truth and LLM caches
third_party/             git submodules: the upstream projects at the revisions we used
setup/                   third-party checkouts, checkpoints, benchmark downloads
envs/                    package versions of the environments used for the paper
tests/                   CPU-only checks (no data, GPU or API key needed)
docs/                    INSTALL · DATA · REPRODUCE · MEMORY_FORMAT
```

## Documentation

- [docs/INSTALL.md](docs/INSTALL.md) — environment, third-party code, checkpoints, verification
- [docs/DATA.md](docs/DATA.md) — where each dataset comes from and where to put it
- [docs/REPRODUCE.md](docs/REPRODUCE.md) — every table of the paper, step by step
- [docs/MEMORY_FORMAT.md](docs/MEMORY_FORMAT.md) — what a built scene contains
- [results/README.md](results/README.md) — the stored predictions and caches
- [third_party/README.md](third_party/README.md) — pinned commits and licences of what we build on

## Citation

```bibtex
@inproceedings{zheng2027spatialmem,
  title     = {SpatialMem: Metric-Aligned Long-Horizon Video Memory for Language Grounding and QA},
  author    = {Zheng, Xinyi and Liu, Yunze and Wu, Chi-Hao and Zhang, Fan and Zheng, Hao and
               Zhou, Wenqi and Mayol-Cuevas, Walterio W. and Shen, Junxiao},
  booktitle = {IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Acknowledgements and licences

SpatialMem builds on [VGGT](https://github.com/facebookresearch/vggt),
[SpatialLM](https://github.com/manycore-research/SpatialLM),
[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO),
[Segment Anything](https://huggingface.co/facebook/sam-vit-huge) and
[Describe Anything](https://github.com/NVlabs/describe-anything), and evaluates with
[VSI-Bench](https://github.com/vision-x-nyu/thinking-in-space),
[OpenEQA](https://github.com/facebookresearch/open-eqa),
[ScanNet](https://github.com/ScanNet/ScanNet),
[ConceptGraphs](https://github.com/concept-graphs/concept-graphs),
[3D-Mem](https://github.com/UMass-Embodied-AGI/3D-Mem),
[Video-3D-LLM](https://github.com/LaVi-Lab/Video-3D-LLM) and
[LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT). They are linked as git submodules
under `third_party/`; none of their code or weights is copied into this repository.

The code of this repository is released under the [MIT License](LICENSE), with two
exceptions that carry the licence of the project they are adapted from:
`pipeline/vggt_to_colmap.py` (VGGT, CC BY-NC 4.0, see `LICENSES/`) and
`pipeline/colmap_io.py` (COLMAP, BSD-3-Clause, notice in the file).

The third-party projects, model weights and datasets keep their own licences, and several
of them (VGGT-1B, the SpatialLM encoder, DAM-3B, ScanNet) are limited to non-commercial
research use, so a memory built with the default models is too. See
[third_party/README.md](third_party/README.md).
