"""Central path configuration for SpatialMem.

Every location the code touches is defined here and can be overridden with an
environment variable of the same name, either exported in the shell or written
in a ``.env`` file at the repository root (see ``.env.example``).  Nothing else
in the repository hard-codes a machine path.

Two roots carry almost everything:

    SPATIALMEM_DATA_ROOT   read-only inputs you download (benchmarks, ScanNet)
    SPATIALMEM_WORK_ROOT   everything this code writes (memories, predictions)

Usage from Python::

    from spatialmem import paths
    paths.SCENES_ROOT            # <work>/scenes, one memory per scene

Usage from shell scripts (prints ``export NAME=value`` lines)::

    eval "$(python3 -m spatialmem.paths --export)"

Run ``python3 -m spatialmem.paths`` to print the resolved configuration and
``python3 -m spatialmem.paths --check`` to see which inputs are present.

Standard library only, so it imports in every environment of the pipeline.
"""

from __future__ import annotations

import os
import shlex
import sys
from typing import Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_dotenv(path: str) -> None:
    """Load KEY=VALUE lines into os.environ without overriding existing ones."""
    if not os.path.isfile(path):
        return
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if value[:1] in ("'", '"'):
                end = value.find(value[0], 1)
                value = value[1:end] if end > 0 else value[1:]
            else:
                value = value.split(" #", 1)[0].strip()
            if key and key not in os.environ:
                os.environ[key] = value


if os.environ.get("SPATIALMEM_NO_DOTENV") != "1":
    _load_dotenv(os.path.join(REPO_ROOT, ".env"))

_REGISTRY: Dict[str, str] = {}


def _path(name: str, default: str) -> str:
    """Resolve one configurable location; relative values are repo-relative."""
    value = os.environ.get(name, "") or default
    value = os.path.expanduser(value)
    if not os.path.isabs(value):
        value = os.path.join(REPO_ROOT, value)
    value = os.path.normpath(value)
    _REGISTRY[name] = value
    return value


def _value(name: str, default: str) -> str:
    """Resolve a setting that is a Hugging Face id or a local folder.

    A value starting with ``~`` or naming an existing repo-relative path is
    made absolute (scripts change directory before using it); anything else,
    such as ``nvidia/DAM-3B``, is passed through untouched.
    """
    value = os.environ.get(name, "") or default
    if value.startswith("~"):
        value = os.path.expanduser(value)
    elif not os.path.isabs(value) and os.path.exists(os.path.join(REPO_ROOT, value)):
        value = os.path.normpath(os.path.join(REPO_ROOT, value))
    _REGISTRY[name] = value
    return value


# ------------------------------------------------------------------ roots ----

DATA_ROOT = _path("SPATIALMEM_DATA_ROOT", "data")
WORK_ROOT = _path("SPATIALMEM_WORK_ROOT", "work")
THIRD_PARTY = _path("SPATIALMEM_THIRD_PARTY", "third_party")
CHECKPOINTS = _path("SPATIALMEM_CHECKPOINTS", "checkpoints")

# ------------------------------------------------- what this code produces ----

# One directory per scene: the memory (layout, objects, descriptions, evidence).
SCENES_ROOT = _path("SPATIALMEM_SCENES_ROOT", os.path.join(WORK_ROOT, "scenes"))
# Matched-input (posed RGB-D) memories used only by the ScanNet suite.
RGBD_SCENES_ROOT = _path("SPATIALMEM_RGBD_SCENES_ROOT",
                         os.path.join(WORK_ROOT, "rgbd", "scenes"))
# VSI-Bench prediction files.
OUTPUTS = _path("SPATIALMEM_OUTPUTS", os.path.join(WORK_ROOT, "outputs"))
# OpenEQA prediction, judge-mark and score files.
OPENEQA_OUTPUTS = _path("SPATIALMEM_OPENEQA_OUTPUTS",
                        os.path.join(WORK_ROOT, "openeqa"))
# ScanNet-suite ground truth generated from the official annotations.
SUITE_GT = _path("SPATIALMEM_SUITE_GT", os.path.join(WORK_ROOT, "gt"))
# ScanNet-suite predictions, scores and table data.
SUITE_RESULTS = _path("SPATIALMEM_SUITE_RESULTS",
                      os.path.join(WORK_ROOT, "suite_results"))
# Human-audit pages and the exported verdict files (audit/results/).
AUDIT = _path("SPATIALMEM_AUDIT", os.path.join(WORK_ROOT, "audit"))
# ConceptGraphs baseline maps and answers.
CG = _path("SPATIALMEM_CG", os.path.join(WORK_ROOT, "cg"))
# Disk caches of LLM calls (identical requests are free on re-runs).
CACHE = _path("SPATIALMEM_CACHE", os.path.join(WORK_ROOT, "cache"))
# Scene inventory written by benchmarks/scannet_suite/preselect_scenes.py.
SCENE_SELECTION = _path("SPATIALMEM_SCENE_SELECTION",
                        os.path.join(WORK_ROOT, "scene_selection.json"))
# Egocentric-capture ground truth and predictions.
EGO_GT = _path("SPATIALMEM_EGO_GT", os.path.join(WORK_ROOT, "egocentric", "gt"))
EGO_PRED = _path("SPATIALMEM_EGO_PRED",
                 os.path.join(WORK_ROOT, "egocentric", "pred"))
LOGS = _path("SPATIALMEM_LOGS", os.path.join(WORK_ROOT, "logs"))
QUEUE = _path("SPATIALMEM_QUEUE", os.path.join(WORK_ROOT, "queue"))

# ------------------------------------------------------ benchmark inputs ----

# VSI-Bench: questions as jsonl plus <root>/{scannet,scannetpp,arkitscenes}/*.mp4
VSI_QUESTIONS = _path("VSI_QUESTIONS",
                      os.path.join(DATA_ROOT, "vsi_bench", "test.jsonl"))
VSI_VIDEO_ROOT = _path("VSI_VIDEO_ROOT", os.path.join(DATA_ROOT, "vsi_bench"))

# OpenEQA: question file plus one room-tour video per ScanNet scene.
OPENEQA_QUESTIONS = _path("OPENEQA_QUESTIONS",
                          os.path.join(DATA_ROOT, "openeqa", "open-eqa-v0.json"))
OPENEQA_VIDEO_ROOT = _path("OPENEQA_VIDEO_ROOT",
                           os.path.join(VSI_VIDEO_ROOT, "scannet"))

# ScanNet official release: <scans>/<scene>/<scene>.aggregation.json etc.
SCANNET_SCANS = _path("SCANNET_SCANS", os.path.join(DATA_ROOT, "scannet", "scans"))
# Posed RGB-D frames: <posed>/<scene>/{00000.jpg,00000.png,00000.txt,...}
SCANNET_POSED = _path("SCANNET_POSED",
                      os.path.join(DATA_ROOT, "scannet", "posed_images"))
# Per-instance axis-aligned GT boxes: {"scannet/<scene>": [[cx,cy,cz,sx,sy,sz],...]}
SCANNET_GT_BOXES = _path(
    "SCANNET_GT_BOXES",
    os.path.join(DATA_ROOT, "scannet", "metadata", "scannet_val_gt_box.json"))
SCANNET200_CLASSES = _path("SCANNET200_CLASSES",
                           os.path.join("assets", "scannet200_classes.txt"))

# Casual egocentric captures: <root>/<scene>/ built with the same pipeline.
EGO_DATASET = _path("SPATIALMEM_EGO_DATASET",
                    os.path.join(DATA_ROOT, "egocentric"))

# ------------------------------------------- third-party code and weights ----

VGGT_DIR = _path("VGGT_DIR", os.path.join(THIRD_PARTY, "vggt"))
SPATIALLM_DIR = _path("SPATIALLM_DIR", os.path.join(THIRD_PARTY, "SpatialLM"))
GDINO_DIR = _path("GDINO_DIR", os.path.join(THIRD_PARTY, "GroundingDINO"))
DAM_DIR = _path("DAM_DIR", os.path.join(THIRD_PARTY, "describe_anything"))
LLAVA_NEXT_DIR = _path("LLAVA_NEXT_DIR", os.path.join(THIRD_PARTY, "LLaVA-NeXT"))
# 3D-Mem vendors the ConceptGraphs mapping code used by the baseline.
THREED_MEM_DIR = _path("THREED_MEM_DIR", os.path.join(THIRD_PARTY, "3D-Mem"))

GDINO_CONFIG = _path(
    "GDINO_CONFIG",
    os.path.join(GDINO_DIR, "groundingdino", "config",
                 "GroundingDINO_SwinT_OGC.py"))
GDINO_CKPT = _path("GDINO_CKPT",
                   os.path.join(CHECKPOINTS, "groundingdino_swint_ogc.pth"))
YOLO_WORLD_CKPT = _path("YOLO_WORLD_CKPT",
                        os.path.join(CHECKPOINTS, "yolov8x-world.pt"))
SAM_L_CKPT = _path("SAM_L_CKPT", os.path.join(CHECKPOINTS, "sam_l.pt"))

# Hugging Face ids by default; point them at local folders for offline use.
SPATIALLM_MODEL = _value("SPATIALLM_MODEL", "manycore-research/SpatialLM-Llama-1B")
DAM_MODEL_PATH = _value("DAM_MODEL_PATH", "nvidia/DAM-3B")
LLAVA_VIDEO_MODEL = _value("LLAVA_VIDEO_MODEL", "lmms-lab/LLaVA-Video-7B-Qwen2")

_OUTPUT_DIRS = [
    SCENES_ROOT, RGBD_SCENES_ROOT, OUTPUTS, OPENEQA_OUTPUTS, SUITE_GT,
    SUITE_RESULTS, AUDIT, os.path.join(AUDIT, "results"),
    os.path.join(AUDIT, "samples"), CG, CACHE, EGO_GT, EGO_PRED, LOGS, QUEUE,
]


def _prepare_outputs() -> None:
    """Create the output tree so every script can write without ceremony.

    Best effort: a read-only checkout is fine as long as the roots point
    somewhere writable.  Set SPATIALMEM_NO_MKDIR=1 to skip.
    """
    if os.environ.get("SPATIALMEM_NO_MKDIR") == "1":
        return
    for directory in _OUTPUT_DIRS:
        try:
            os.makedirs(directory, exist_ok=True)
        except OSError:
            pass


_prepare_outputs()

# Sub-directories holding scripts that import each other by bare module name.
MODULE_DIRS = {
    "pipeline": os.path.join(REPO_ROOT, "pipeline"),
    "vsi_bench": os.path.join(REPO_ROOT, "benchmarks", "vsi_bench"),
    "openeqa": os.path.join(REPO_ROOT, "benchmarks", "openeqa"),
    "scannet_suite": os.path.join(REPO_ROOT, "benchmarks", "scannet_suite"),
    "egocentric": os.path.join(REPO_ROOT, "benchmarks", "egocentric"),
}


def use(*names: str) -> None:
    """Put script directories on ``sys.path`` so their modules can be imported.

    ``paths.use("vsi_bench")`` makes ``import metrics`` resolve to
    ``benchmarks/vsi_bench/metrics.py`` from any working directory.
    """
    for name in names:
        directory = MODULE_DIRS[name]
        if directory not in sys.path:
            sys.path.insert(0, directory)


def ensure(*directories: str) -> None:
    """Create output directories on demand."""
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def as_dict() -> Dict[str, str]:
    return dict(_REGISTRY)


_INPUTS: List[str] = [
    "VSI_QUESTIONS", "VSI_VIDEO_ROOT", "OPENEQA_QUESTIONS", "OPENEQA_VIDEO_ROOT",
    "SCANNET_SCANS", "SCANNET_POSED", "SCANNET_GT_BOXES", "SCANNET200_CLASSES",
    "VGGT_DIR", "SPATIALLM_DIR", "GDINO_DIR", "DAM_DIR", "GDINO_CONFIG",
    "GDINO_CKPT", "LLAVA_NEXT_DIR", "THREED_MEM_DIR", "YOLO_WORLD_CKPT",
    "SAM_L_CKPT",
]


def _main(argv: List[str]) -> int:
    if "--export" in argv:
        for name, value in _REGISTRY.items():
            print(f"export {name}={shlex.quote(value)}")
        print(f"export SPATIALMEM_REPO={shlex.quote(REPO_ROOT)}")
        return 0
    if "--check" in argv:
        missing = 0
        for name in _INPUTS:
            present = os.path.exists(_REGISTRY[name])
            missing += 0 if present else 1
            print(f"[{'ok' if present else '--'}] {name:20s} {_REGISTRY[name]}")
        print(f"{len(_INPUTS) - missing}/{len(_INPUTS)} inputs present "
              "(only the ones your experiment uses are required)")
        return 0
    print(f"{'REPO_ROOT':28s} {REPO_ROOT}")
    for name, value in _REGISTRY.items():
        print(f"{name:28s} {value}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
