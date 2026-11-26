# Installation

SpatialMem has two halves with very different requirements:

| What you want to do | What you need |
|---|---|
| Score predictions, answer questions from existing memories, run the analyses | Python 3.9–3.11 with `requirements.txt`, no GPU |
| Build memories from video (`pipeline/build_scene.sh`) | Linux, NVIDIA GPU, the environment below |
| Run the baselines (LLaVA-Video, ConceptGraphs) | extra checkouts and weights, section 6 |

The steps below were run on Ubuntu 22.04 with gcc 11.4, ffmpeg 4.4, NVIDIA driver 580 and
RTX A6000 cards (48 GB). We have not measured the minimum GPU memory.

## 1. Get the code

```bash
git clone https://github.com/zniihgnexy/SpatialMem.git
cd SpatialMem
```

Everything below is run from the repository root.

## 2. Third-party code

The projects SpatialMem builds on are git submodules under `third_party/`, pinned to the
revisions used for the paper. Fetch the ones the pipeline needs:

```bash
setup/install_third_party.sh core        # vggt, SpatialLM, GroundingDINO, describe_anything
```

(`git clone --recurse-submodules` fetches all eight instead, including the baselines.)
`third_party/README.md` lists the revisions and licences.

## 3. Environment for building memories

One conda environment is enough. The pins are those of the environment that ran the layout,
object and evaluation stages for the paper (`envs/frozen/perception_and_eval.txt`).

```bash
conda create -n spatialmem python=3.11 -y
conda activate spatialmem

# compiler toolchain for the CUDA extensions built below (torchsparse, GroundingDINO)
conda install -y -c nvidia/label/cuda-12.1.0 cuda-toolkit
conda install -y -c conda-forge sparsehash
export CUDA_HOME=$CONDA_PREFIX

# PyTorch
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121

# shared scientific stack (numpy < 2 is required by open3d 0.18)
pip install -r requirements.txt
pip install "transformers==4.46.1" "tokenizers==0.20.3" "accelerate==1.0.1" \
    "safetensors==0.4.5" sentencepiece einops timm ftfy "huggingface_hub[cli]" \
    scikit-learn pandas shapely bbox terminaltables toml

# stage 2 (VGGT geometry and COLMAP export)
pip install "pycolmap==3.10.0" trimesh hydra-core omegaconf

# stage 4 (SpatialLM): its point-cloud encoder needs torchsparse
pip install git+https://github.com/mit-han-lab/torchsparse.git

# stages 5-6 (GroundingDINO, built in place; needs CUDA_HOME)
pip install -e third_party/GroundingDINO
pip install "supervision==0.25.1" pycocotools addict yapf

# make the shared library importable everywhere (optional; scripts also find it by path)
pip install -e .
```

Notes on the individual stages:

- **VGGT** is imported straight from `third_party/vggt`; no install step. Bundle adjustment
  (`GEO=ba`, off by default and not used for any reported number) additionally needs
  `pip install git+https://github.com/cvg/LightGlue.git`.
- **SpatialLM** is run as `python inference.py` inside `third_party/SpatialLM`, so its own
  package does not need to be installed. We use `SpatialLM-Llama-1B` (the 1.0 model), which
  needs torchsparse and `transformers<=4.46.1`.
- **Describe Anything** is imported from `third_party/describe_anything`; its dependencies
  are covered by the packages above.
- **Segment Anything** is the `facebook/sam-vit-huge` checkpoint loaded through
  `transformers`.

### If a stage does not fit in the same environment

`pipeline/build_scene.sh` takes the interpreter of each stage group from three variables, so a
stage can live in its own environment without touching the script:

```bash
export PY_GEOMETRY=/path/to/envA/bin/python     # stage 2 and the COLMAP text export
export PY_ALIGN=/path/to/envB/bin/python        # stage 3 and the inverse alignment
export PY_PERCEPTION=/path/to/envC/bin/python   # stages 4, 5 and 6
```

This is in fact how the memories of the paper were built: for historical reasons the machine
ran stage 2 in an environment with a newer PyTorch and stage 3 in a Python 3.9 environment.
The three package lists are in `envs/frozen/`, and `envs/README.md` maps them to stages. We
know of no version conflict between the stages, but the single-environment recipe above is
assembled from those lists rather than snapshotted from one machine. If a build step
complains, move that stage to its own environment with the variables.

## 4. Model weights

```bash
setup/download_checkpoints.sh core
```

This places `groundingdino_swint_ogc.pth` in `checkpoints/` and pre-fetches the Hugging Face
models (`manycore-research/SpatialLM-Llama-1B`, `nvidia/DAM-3B`, `facebook/sam-vit-huge`,
`bert-base-uncased`) and the VGGT-1B weights into their caches. They would otherwise download
on first use. To work offline afterwards, export `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

To use local folders instead of the Hugging Face cache, set `SPATIALLM_MODEL`,
`DAM_MODEL_PATH` and `VGGT_WEIGHTS` in `.env`.

## 5. Configuration and checks

```bash
cp .env.example .env            # add OPENROUTER_API_KEY if you will run benchmarks
python3 -m spatialmem.paths     # prints every resolved path
python3 -m spatialmem.paths --check
tests/run_cpu_tests.sh          # path config, VSI-Bench scorer, memory geometry (or: pytest -q)
```

All paths default to folders inside the repository (`data/`, `work/`, `checkpoints/`,
`third_party/`). Point `SPATIALMEM_DATA_ROOT` and `SPATIALMEM_WORK_ROOT` at larger disks if
needed: 288 VSI-Bench memories take about 8 GB including intermediates.

A first end-to-end test is to build one scene:

```bash
pipeline/build_scene.sh my_room /path/to/video.mp4 0
cat work/scenes/my_room/build_report.json
```

`"status": "ok"` with non-zero wall and bbox counts means every stage ran. On failure the
report names the stage that stopped.

### API access

The benchmark scripts that query a hosted model (entity matching and fallback answers on
VSI-Bench, answering and judging on OpenEQA, the frame-based baselines) use
[OpenRouter](https://openrouter.ai) model ids through `spatialmem/llm_client.py`. Set
`OPENROUTER_API_KEY`; `SPATIALMEM_LLM_URL` redirects the client to any other
OpenAI-compatible chat-completions endpoint. Responses are cached on disk under
`work/cache/`, so repeated runs cost nothing and return the same answers.

Building memories never calls an API.

## 6. Baselines (optional)

```bash
setup/install_third_party.sh baselines     # LLaVA-NeXT, 3D-Mem
setup/download_checkpoints.sh baselines    # LLaVA-Video-7B-Qwen2, yolov8x-world.pt, sam_l.pt
```

- **LLaVA-Video-7B (VSI-Bench frame baseline).** Ran in the perception environment of
  section 3 with LLaVA-NeXT imported from `third_party/LLaVA-NeXT` and no extra packages;
  frames are decoded with OpenCV.
- **ConceptGraphs (ScanNet suite).** Uses the ConceptGraphs mapping code vendored in 3D-Mem
  and was run in a separate Python 3.9 environment (`envs/frozen/align_and_conceptgraphs.txt`):
  `torch==2.0.1+cu118`, `ultralytics==8.2.31`, `supervision==0.21.0`,
  `open_clip_torch==2.26.1`, `faiss`, `open3d==0.18.0`. Point `PY_CG` at that interpreter
  when calling `benchmarks/scannet_suite/conceptgraphs/run_scene.sh`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `No reconstruction can be built with BA` | Too little track support between sparsely sampled frames. Use the default `GEO=noba`; `GEO=ba` already falls back to it. |
| Out of memory in stage 2 with `GEO=ba` | Fine tracking; the script passes `--no_fine_tracking`, keep it. |
| Segmentation fault in stage 3 | open3d 0.18 with numpy 2. Use numpy 1.26 for the interpreter in `PY_ALIGN`. |
| `failed at vggt_too_sparse` | Fewer than 5,000 confident points even at the laxest threshold: the video is too short, too blurry or texture-less. |
| `failed at align_degenerate_scale` | The floor plane or ceiling was not found and the metric scale came out absurd. Check that the video shows floor and that `CEILING_HEIGHT` is plausible. |
| `No CUDA GPUs are available` with a valid index | A card in an error state shifts CUDA's numbering. Pass the GPU UUID from `nvidia-smi -L` instead of the index; `tools/queue/queue_runner.py` does this automatically. |
| GroundingDINO falls back to CPU ops / `_C` not found | It was installed without `CUDA_HOME`. Set it and reinstall with `pip install -e third_party/GroundingDINO`. |
