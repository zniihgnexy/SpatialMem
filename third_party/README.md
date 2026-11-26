# Third-party code and weights

Every folder here is a **git submodule**: a link to the upstream repository at the exact
revision used for the paper. None of that code is copied into SpatialMem.

```bash
setup/install_third_party.sh core        # what the memory pipeline needs
setup/install_third_party.sh baselines   # what the baselines need
setup/install_third_party.sh backends    # alternative geometry back-ends (reference)
# or everything at once:  git submodule update --init
```

Each project keeps its own licence; check it before using SpatialMem outside non-commercial
research. `setup/download_checkpoints.sh` fetches the weights.

## Used by the memory-construction pipeline (`core`)

| Folder | Upstream | Revision | Role | Code licence |
|---|---|---|---|---|
| `vggt/` | [facebookresearch/vggt](https://github.com/facebookresearch/vggt) | `cd026752` | poses, depth and points from RGB (stage 2) | CC BY-NC 4.0 at this revision |
| `SpatialLM/` | [manycore-research/SpatialLM](https://github.com/manycore-research/SpatialLM) | `02d7e6e1` | walls, doors, windows, furniture boxes (stage 4) | Llama 3.2 Community License |
| `GroundingDINO/` | [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) | `856dde20` | open-vocabulary detection (stages 5, 6) | Apache-2.0 |
| `describe_anything/` | [NVlabs/describe-anything](https://github.com/NVlabs/describe-anything) | `153ad3d3` | region captions (stage 5) | Apache-2.0 |

All four are used unmodified. Two files of this repository are adapted from third-party
code and keep its licence: `pipeline/vggt_to_colmap.py` from VGGT's `demo_colmap.py`
(CC BY-NC 4.0, copy in `LICENSES/`) and `pipeline/colmap_io.py` from COLMAP's
`read_write_model.py` (BSD-3-Clause, notice in the file).

| Weights | Source | Licence |
|---|---|---|
| VGGT-1B | [`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B) | CC-BY-NC-4.0 |
| SpatialLM-Llama-1B | [`manycore-research/SpatialLM-Llama-1B`](https://huggingface.co/manycore-research/SpatialLM-Llama-1B) | Llama 3.2 Community License; the point-cloud encoder is CC-BY-NC-4.0 |
| DAM-3B | [`nvidia/DAM-3B`](https://huggingface.co/nvidia/DAM-3B) | NVIDIA Noncommercial License |
| GroundingDINO Swin-T OGC | [release `v0.1.0-alpha`](https://github.com/IDEA-Research/GroundingDINO/releases/tag/v0.1.0-alpha) | Apache-2.0 |
| SAM ViT-H | [`facebook/sam-vit-huge`](https://huggingface.co/facebook/sam-vit-huge) | Apache-2.0 |
| BERT base (GroundingDINO text encoder) | `bert-base-uncased` | Apache-2.0 |

VGGT-1B, the SpatialLM encoder and DAM-3B are limited to non-commercial use, so a memory
built with the default models is too.

## Used by the baselines (`baselines`)

| Folder | Upstream | Revision | Role | Code licence |
|---|---|---|---|---|
| `LLaVA-NeXT/` | [LLaVA-VL/LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) | `48890b0c` | LLaVA-Video-7B frame baseline on VSI-Bench | Apache-2.0 |
| `3D-Mem/` | [UMass-Embodied-AGI/3D-Mem](https://github.com/UMass-Embodied-AGI/3D-Mem) | `f445e082` | provides the ConceptGraphs mapping library used by the ScanNet-suite baseline | MIT |

The ConceptGraphs baseline follows the configuration of
[concept-graphs/concept-graphs](https://github.com/concept-graphs/concept-graphs) (MIT) at
revision `93277a02`; the deviations are listed at the top of
`benchmarks/scannet_suite/conceptgraphs/run_cg_scannet.py`.

| Weights | Source | Licence |
|---|---|---|
| LLaVA-Video-7B-Qwen2 | [`lmms-lab/LLaVA-Video-7B-Qwen2`](https://huggingface.co/lmms-lab/LLaVA-Video-7B-Qwen2) | Apache-2.0 |
| SigLIP so400m (its vision tower) | [`google/siglip-so400m-patch14-384`](https://huggingface.co/google/siglip-so400m-patch14-384) | Apache-2.0 |
| YOLO-World `yolov8x-world.pt`, SAM `sam_l.pt` | [Ultralytics assets `v8.3.0`](https://github.com/ultralytics/assets/releases/tag/v8.3.0) | used through the `ultralytics` package, which is AGPL-3.0 |
| CLIP ViT-B-32 (`laion2b_s34b_b79k`) | via `open_clip` | MIT |

## Alternative geometry back-ends (`backends`)

The method only needs poses and a point cloud from RGB, so the geometry stage is swappable.
Every quantitative result in the paper uses VGGT, and `pipeline/build_scene.sh` drives VGGT
only; these two are linked for reference as the other back-ends the paper mentions.

| Folder | Upstream | Revision | Code licence |
|---|---|---|---|
| `SLAM3R/` | [PKU-VCL-3DV/SLAM3R](https://github.com/PKU-VCL-3DV/SLAM3R) | `3831478e` | no licence file at this revision; see upstream |
| `StreamVGGT/` | [wzzheng/StreamVGGT](https://github.com/wzzheng/StreamVGGT) | `8e2aa901` | CC BY-NC-SA 4.0 |

## Evaluation code

`benchmarks/vsi_bench/metrics.py` contains the VSI-Bench metric functions vendored from
[vision-x-nyu/thinking-in-space](https://github.com/vision-x-nyu/thinking-in-space)
(`lmms_eval/tasks/vsibench/utils.py`, revision `51e089c3`, Apache-2.0) and the answer-matching
helpers it relies on from [EvolvingLMMs-Lab/lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval)
(revision `75571cfe`), with the provenance of each function noted in the file. The OpenEQA
prompts in `benchmarks/openeqa/` are quoted from
[facebookresearch/open-eqa](https://github.com/facebookresearch/open-eqa) (MIT).

## Datasets

See [docs/DATA.md](../docs/DATA.md). ScanNet and everything derived from it, including the
ScanNet videos of VSI-Bench, are for non-commercial research and educational use under the
ScanNet Terms of Use.
