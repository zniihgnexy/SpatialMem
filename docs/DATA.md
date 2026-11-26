# Data

No dataset is redistributed with this repository. This page says where each one comes from,
which files the code reads, and where to put them. All locations are defaults relative to
`SPATIALMEM_DATA_ROOT` (`data/`); each can be overridden individually in `.env`.

```
data/
├── vsi_bench/
│   ├── test.jsonl                      VSI_QUESTIONS
│   ├── scannet/<scene>.mp4             VSI_VIDEO_ROOT (also OPENEQA_VIDEO_ROOT)
│   ├── scannetpp/<id>.mp4
│   └── arkitscenes/<id>.mp4
├── openeqa/
│   └── open-eqa-v0.json                OPENEQA_QUESTIONS
└── scannet/                            ScanNet suite only
    ├── scans/<scene>/<scene>.aggregation.json     SCANNET_SCANS
    ├── posed_images/<scene>/...                   SCANNET_POSED
    └── metadata/scannet_val_gt_box.json           SCANNET_GT_BOXES
```

| Evaluation | Needs |
|---|---|
| Your own videos | nothing here |
| VSI-Bench | `vsi_bench/` |
| OpenEQA | `openeqa/` and `vsi_bench/scannet/` |
| ScanNet suite | `vsi_bench/scannet/` (12 videos) and `scannet/` |

`python3 -m spatialmem.paths --check` shows which inputs are in place.

## VSI-Bench

Source: [`nyu-visionx/VSI-Bench`](https://huggingface.co/datasets/nyu-visionx/VSI-Bench) on
Hugging Face (not gated).

```bash
setup/download_data.sh vsi
```

which is equivalent to (the Hugging Face CLI is `hf download` in recent releases)

```bash
huggingface-cli download nyu-visionx/VSI-Bench --repo-type dataset --local-dir data/vsi_bench \
    --include test.jsonl scannet.zip scannetpp.zip arkitscenes.zip
cd data/vsi_bench && unzip -q scannet.zip && unzip -q scannetpp.zip && unzip -q arkitscenes.zip
```

What you get:

- `test.jsonl`: 5,130 questions, one JSON object per line with the fields `id`, `dataset`,
  `scene_name`, `question_type`, `question`, `ground_truth`, `options`. This is the file the
  code reads; its MD5 is `dc82a50fe3f5a13f5c39e4ab0dadd8f5`.
- 288 scenes are referenced by questions: 88 ScanNet, 50 ScanNet++, 150 ARKitScenes.
- `scannet.zip` contains the room tours of all 312 ScanNet validation scenes
  (640×480, 24 fps), of which VSI-Bench uses 88. The others matter for OpenEQA below.

A video is looked up as `<VSI_VIDEO_ROOT>/<dataset>/<scene_name>.mp4`.

## OpenEQA (episodic-memory task, ScanNet split)

Question file: [`data/open-eqa-v0.json`](https://github.com/facebookresearch/open-eqa/blob/main/data/open-eqa-v0.json)
of the OpenEQA repository (1,636 questions; MD5 `c0bd01fdce18206112a29fc3eab50cbb`).

```bash
setup/download_data.sh openeqa
```

Scope used in the paper:

- 1,079 questions belong to 89 ScanNet episodes (`scannet-v0/002-scannet-scene0709_00` →
  scene `scene0709_00`); the remaining 557 are HM3D episodes and are not evaluated.
- 79 of the 89 scenes are ScanNet validation scenes: **953 questions over 79 scenes**. Their
  room tours are the ScanNet videos of VSI-Bench's `scannet.zip`, so nothing else needs to be
  downloaded: `OPENEQA_VIDEO_ROOT` defaults to `data/vsi_bench/scannet`.
- The other 10 scenes (`scene0709_00`, `0714_00`, `0720_00`, `0724_00`, `0745_00`,
  `0747_00`, `0762_00`, `0763_00`, `0785_00`, `0787_00`) are ScanNet test scenes. They are
  not in that archive and are left out, for every system alike.

The memory of a scene is built from the same video whether the scene is evaluated on
VSI-Bench or on OpenEQA, so the 26 scenes the two benchmarks share are built once.

If you prefer to extract frames with OpenEQA's own tooling (`data/scannet/extract-frames.py`
in their repository, from the ScanNet `.sens` files), place the frames of each scene in
`work/scenes/<scene>/images/` before running `pipeline/build_scene.sh`; the script skips
frame sampling when that folder is not empty. Note that this is a different frame selection
from the one used for the reported numbers.

## ScanNet (ScanNet suite only)

The 12-scene suite scores against official ScanNet annotations. ScanNet requires a signed
Terms of Use form: follow the instructions at
[github.com/ScanNet/ScanNet](https://github.com/ScanNet/ScanNet) to obtain the download
script. ScanNet data is for non-commercial research and educational use and must not be
redistributed.

The suite scenes are

```
scene0207_02 scene0645_00 scene0591_01 scene0608_00 scene0643_00 scene0697_01
scene0353_00 scene0580_01 scene0653_00 scene0426_00 scene0593_00 scene0231_00
```

The code reads three things.

**1. Instance labels** — `scans/<scene>/<scene>.aggregation.json`, from the official release.
With the download script you receive from the ScanNet team (check its `-h`; the options
below are those of the commonly distributed version):

```bash
for s in scene0207_02 scene0645_00 scene0591_01 scene0608_00 scene0643_00 scene0697_01 \
         scene0353_00 scene0580_01 scene0653_00 scene0426_00 scene0593_00 scene0231_00; do
  python download-scannet.py -o data/scannet --id $s --type .aggregation.json
done
```

**2. Posed RGB-D frames** — `posed_images/<scene>/` with `00000.jpg` (colour), `00000.png`
(16-bit depth in millimetres), `00000.txt` (4×4 camera-to-world), every tenth frame, plus
`intrinsic.txt`, `depth_intrinsic.txt` and `axis_align_matrix.txt`.

**3. Per-instance ground-truth boxes** — `metadata/scannet_val_gt_box.json`, a dictionary
`{"scannet/<scene>": [[cx, cy, cz, sx, sy, sz], ...]}` of axis-aligned boxes in the
axis-aligned ScanNet frame, indexed by ScanNet object id.

Items 2 and 3 are the output of the ScanNet preprocessing of
[Video-3D-LLM](https://github.com/LaVi-Lab/Video-3D-LLM)
(`scripts/3d/preprocessing/generate_image_scannet.py --fast` and `extract_gt_box.py`; see
their preprocessing README). Its authors also host the processed files at
[`zd11024/Video-3D-LLM_data`](https://huggingface.co/datasets/zd11024/Video-3D-LLM_data)
(`posed_images_part_*`, about 50 GB for all scenes, and `metadata.zip`). Either route gives
the layout above. Those files are derived from ScanNet, so the ScanNet terms apply to them
too.

```bash
# after obtaining the two archives
cat posed_images_part_* > posed_images.tar.gz
tar -xzf posed_images.tar.gz -C data/scannet/          # -> data/scannet/posed_images/<scene>/
unzip metadata.zip -d data/scannet/                    # -> data/scannet/metadata/scannet_val_gt_box.json
```

Who uses what:

| Component | Reads |
|---|---|
| Ground-truth generator, audit pages | aggregation labels, GT boxes, posed frames (for the audit crops) |
| SpatialMem (RGB) | nothing from ScanNet: only the VSI-Bench video. GT boxes are used at scoring time. |
| SpatialMem-RGBD, ConceptGraphs | posed RGB-D frames, intrinsics, axis-align matrix |

The class list `assets/scannet200_classes.txt` (ScanNet200 vocabulary) ships with the
repository.

## Casual egocentric captures

The supplementary experiments use two self-recorded rooms and one Replica room, each built
with the same pipeline into `<SPATIALMEM_EGO_DATASET>/<scene>/` (default
`data/egocentric/`). The scripts in `benchmarks/egocentric/` generate the ground truth from a
built memory, produce a browser page for human verification, and score SpatialMem and the
frame-based models. The scene names are listed in `SCENES` at the top of
`benchmarks/egocentric/gen_gt.py`; edit that dictionary to run the same protocol on your own
captures.
