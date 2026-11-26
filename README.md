# SpatialMem

**SpatialMem: Metric-Aligned Long-Horizon Video Memory for Language Grounding and QA** (WACV 2027)

Xinyi Zheng\*, Yunze Liu, Chi-Hao Wu, Fan Zhang, Hao Zheng, Wenqi Zhou, Walterio W. Mayol-Cuevas, Junxiao Shen†
University of Bristol · Memories.ai Research

SpatialMem turns a casually recorded RGB video of an indoor scene into a persistent, queryable
3D memory. It reconstructs the scene in an upright metric frame, detects the structural anchors
(walls, doors, windows), attaches open-vocabulary object nodes to them with evidence frames and
two layers of text, and answers spatial questions from that memory instead of from raw frames.

This repository contains the memory-construction pipeline and the code for every evaluation in
the paper: VSI-Bench, OpenEQA (episodic memory, ScanNet split), the 12-scene ScanNet suite with
its ConceptGraphs and matched-input baselines, and the casual egocentric captures.

## How it works

```
RGB video
  │  [1] sample ~64 frames                      ffmpeg
  │  [2] poses, depth, sparse points            VGGT (feed-forward; optional bundle adjustment)
  │  [3] upright metric frame                   floor-plane fit + 2.5 m ceiling-height prior
  │  [4] Level-1 anchors + coarse boxes         SpatialLM (walls, doors, windows, furniture)
  │  [5] Level-2 objects, Level-3 descriptions  GroundingDINO → SAM → Describe Anything
  │  [6] open-vocabulary object nodes           GroundingDINO sweep lifted to 3D, multi-view fused
  ▼
scene memory  (a directory; the queryable index is ~14 KB per scene)
  ├─ deterministic metric geometry: sizes, distances, room area, counts, directions
  ├─ text serialisation for an LLM
  └─ evidence-frame retrieval: the memory picks which frames a VLM should look at
```

Construction is offline and makes no API calls. Steps 1–5 take a median of 118 s per scene
on one RTX A6000. Answering reads only the memory.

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
tools/queue/             multi-GPU job queue for building hundreds of scenes
tools/export_memory_index.py   copy the few-KB queryable index out of a build tree
results/                 the paper's stored predictions, suite ground truth and LLM caches
third_party/             git submodules: the upstream projects at the revisions we used
setup/                   third-party checkouts, checkpoints, benchmark downloads
envs/                    package versions of the environments used for the paper
tests/                   CPU-only checks (no data, GPU or API key needed)
docs/                    INSTALL · DATA · REPRODUCE · MEMORY_FORMAT
```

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

| Evaluation | Result | Entry point |
|---|---|---|
| VSI-Bench, 288 videos / 5,130 questions | 37.5 overall (34.5 without the detection sweep; LLaVA-Video-7B re-run 35.7) | `benchmarks/vsi_bench/` |
| OpenEQA EM-EQA, ScanNet, 953 questions | 62.0 with 8 memory-selected frames vs 61.6 uniform; 52.7 vs 50.0 at 2 frames | `benchmarks/openeqa/` |
| ScanNet suite, 12 scenes | parent accuracy 0.24 (matched input) vs 0.01 for ConceptGraphs | `benchmarks/scannet_suite/` |

Scores are from the stored prediction files in `results/`; `docs/REPRODUCE.md` lists every
table with its command and the numbers to expect.

## Documentation

- [docs/INSTALL.md](docs/INSTALL.md) — environment, third-party code, checkpoints, verification
- [docs/DATA.md](docs/DATA.md) — where each dataset comes from and where to put it
- [docs/REPRODUCE.md](docs/REPRODUCE.md) — every table of the paper, step by step
- [docs/MEMORY_FORMAT.md](docs/MEMORY_FORMAT.md) — what a built scene contains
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
