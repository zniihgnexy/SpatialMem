# Environments

`docs/INSTALL.md` gives a single-environment recipe. This folder records what actually ran
for the paper, as a reference when a version question comes up.

| File in `frozen/` | Python | PyTorch | Ran |
|---|---|---|---|
| `perception_and_eval.txt` | 3.11 | 2.5.1+cu121 | SpatialLM layout (stage 4), objects and captions (stage 5), detection sweep (stage 6), the LLaVA-Video baseline, and every CPU evaluation script |
| `geometry.txt` | 3.11 | 2.11.0 | VGGT geometry and the COLMAP text export (stage 2) |
| `align_and_conceptgraphs.txt` | 3.9 | 2.0.1+cu118 | floor alignment (stage 3) and the ConceptGraphs baseline |

They are `pip list --format=freeze` snapshots, not install files: packages that were
installed from a local checkout (`groundingdino`, `SAM-2`, `spatiallm`, `dam`, `lightglue`)
appear with placeholder versions and come from `third_party/`, and the lists contain
packages unrelated to SpatialMem.

Why three: the split is historical. Stage 3 needs open3d 0.18, which crashes with numpy 2,
and the environment that ran stage 2 had been upgraded to numpy 2; the layout and object
stages were then moved to a fresh environment with numpy 1.26. The recipe in
`docs/INSTALL.md` starts from that fresh environment and adds the few packages stage 2 needs.

`pipeline/build_scene.sh` reads `PY_GEOMETRY`, `PY_ALIGN` and `PY_PERCEPTION`, so the same
split can be reproduced exactly:

```bash
export PY_GEOMETRY=/envs/geometry/bin/python
export PY_ALIGN=/envs/align/bin/python
export PY_PERCEPTION=/envs/perception/bin/python
pipeline/build_scene.sh my_room video.mp4 0
```

Hardware and system used: Ubuntu 22.04, gcc 11.4, ffmpeg 4.4, NVIDIA driver 580,
RTX A6000 (48 GB).
