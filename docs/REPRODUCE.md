# Reproducing the paper

Commands are run from the repository root with the environment of
[INSTALL.md](INSTALL.md) active and the data of [DATA.md](DATA.md) in place. Outputs go to
`work/` (`SPATIALMEM_WORK_ROOT`).

What to expect from a re-run:

- **Scoring is deterministic.** Given the same prediction files, every point estimate in the
  tables is reproduced exactly. Bootstrap confidence bounds of the ScanNet-suite scripts can
  move in the third decimal between runs, because some resampling orders depend on Python's
  string hashing; export `PYTHONHASHSEED=0` to pin them.
- **Answering is deterministic given the memories and the LLM cache.** Hosted models are
  queried at temperature 0 and every response is cached under `work/cache/`.
- **Building is not bit-reproducible.** The floor fit uses RANSAC and the captioner samples
  at a low temperature, so a rebuilt memory differs slightly from ours, and so will the
  numbers computed from it.

The three stages below share the scene memories, so each scene is built once.

## 0. From the stored predictions (no GPU, no dataset, no API key)

`results/` holds the prediction files of the paper, the suite ground truth with its audit
verdicts, and the cached responses of the hosted models. Copy them into the work directory
and recompute the tables:

```bash
pip install -r requirements.txt
tests/run_cpu_tests.sh                    # sanity check of the scorer and the geometry
setup/restore_paper_results.sh            # results/ -> work/ (never overwrites your own files)
export PYTHONHASHSEED=0

# VSI-Bench: the three rows, their confidence intervals, the resolved-entity split
for f in vsi_memory_answers_v2 vsi_memory_answers_nosweep vsi_frames_llava_video_7b_qwen2; do
  python benchmarks/vsi_bench/metrics.py work/outputs/$f.jsonl --mode official
done
python benchmarks/vsi_bench/vsi_ci.py
python benchmarks/vsi_bench/resolved_subset.py

# OpenEQA: re-judge any row from the cached judge responses, or read its *.score.json
python benchmarks/openeqa/score_llm_match.py work/openeqa/openeqa_ours_evidence_k8_notext.jsonl

# ScanNet suite: main table, ablations, matched-set columns, table cells
python benchmarks/scannet_suite/score_suite.py
python benchmarks/scannet_suite/ablation_from_pred.py
python benchmarks/scannet_suite/matched_subset.py
python benchmarks/scannet_suite/matched_intersection.py
python benchmarks/scannet_suite/converged_split.py
python benchmarks/scannet_suite/table_cells.py
python benchmarks/scannet_suite/gen_ci_tables.py
```

The expected numbers are in the sections below. The remaining sections regenerate the
prediction files themselves, which needs the memories (GPU) and the hosted models (API).
Steps that reuse `work/` pick up the restored files, so a later step can be run on top of
the stored outputs of an earlier one.

## 1. VSI-Bench (main results table, object-layer ablation)

**Build one memory per video** (288 videos; GPU). Each build takes about two minutes for
stages 1–5 plus the detection sweep.

```bash
python tools/queue/enqueue.py vsi          # one job per scene that is not built yet
python tools/queue/queue_runner.py         # leave running in tmux; uses every free GPU
python tools/queue/enqueue.py list         # queue state
python pipeline/check_reports.py           # per-scene status and timing
```

`SPATIALMEM_GPUS=0,1` restricts the runner to those cards. To build a single scene by hand:
`pipeline/build_scene.sh scene0207_02 data/vsi_bench/scannet/scene0207_02.mp4 0`.

In the paper 287 of the 288 scenes build. ARKitScenes `47332908` fails reconstruction, so
the prediction files hold 5,127 of the 5,130 questions.

**Answer from memory** (CPU and API: `openai/gpt-4o-mini` for entity matching and fallback
answers, inexpensive and cached; the client prints its spend at the end):

```bash
python benchmarks/vsi_bench/answer_from_memory.py --scenes all --llm-fallback --workers 16 \
    --out work/outputs/vsi_memory_answers_v2.jsonl --score

# ablation: without the open-vocabulary object-node layer
python benchmarks/vsi_bench/answer_from_memory.py --scenes all --llm-fallback --workers 16 \
    --no-sweep --out work/outputs/vsi_memory_answers_nosweep.jsonl --score
```

`--scenes testbed` runs six scenes (209 questions) as a quick check.

**Frame-based baseline with the same scorer** (GPU; LLaVA-Video-7B-Qwen2, 32 frames):

```bash
python benchmarks/vsi_bench/run_frames_baseline.py \
    --output work/outputs/vsi_frames_llava_video_7b_qwen2.jsonl --gpu 0
```

**Score.** `metrics.py` is the benchmark's metric code, vendored: MRA for the numerical
tasks, first-token exact match for multiple choice, the three direction splits merged, and
the overall score as the macro mean over the eight tasks.

```bash
python benchmarks/vsi_bench/metrics.py work/outputs/vsi_memory_answers_v2.jsonl --mode official
python benchmarks/vsi_bench/vsi_ci.py              # bootstrap CIs for the three rows
python benchmarks/vsi_bench/resolved_subset.py     # metric tasks split by entity resolution
python benchmarks/vsi_bench/duration_analysis.py   # accuracy vs video duration
python benchmarks/vsi_bench/inspect_results.py work/outputs/vsi_memory_answers_v2.jsonl --worst 20
```

Expected (file names above are the ones the analysis scripts look for):

| Task | SpatialMem | w/o sweep | LLaVA-Video-7B (re-run) |
|---|---|---|---|
| object_counting | 24.85 | 13.91 | 48.60 |
| object_abs_distance | 27.52 | 28.91 | 13.87 |
| object_size_estimation | 52.09 | 54.51 | 47.59 |
| room_size_estimation | 41.39 | 41.39 | 24.44 |
| object_rel_distance | 36.06 | 32.54 | 43.94 |
| object_rel_direction | 44.53 | 44.52 | 42.56 |
| route_planning | 32.47 | 31.44 | 33.51 |
| obj_appearance_order | 41.10 | 28.48 | 31.07 |
| **overall** | **37.50** [36.10, 38.82] | 34.46 [33.15, 35.72] | 35.70 [34.25, 37.01] |

The published LLaVA-Video-7B-Qwen2 row is 35.6; our harness gives 35.70, which is the check
that prompt and scoring protocol match the benchmark's.

## 2. OpenEQA, episodic-memory task (ScanNet split, 953 questions)

**Build the remaining scenes.** 26 of the 79 scenes are VSI-Bench scenes and already built.

```bash
python tools/queue/enqueue.py openeqa      # reports 10 scenes without a video: the test split
python tools/queue/queue_runner.py
```

**Answer, run the controls, judge** (CPU and API):

```bash
benchmarks/openeqa/run_all.sh
```

The script runs, with `openai/gpt-4o` as the answering model:

| Row | Command inside the script | LLM-Match |
|---|---|---|
| Blind (no memory, no frames) | `answer_openeqa.py --blind` | 44.5 |
| Memory serialised to text | `answer_openeqa.py` | 35.1 |
| … without object nodes | `answer_openeqa.py --no-sweep` | 29.0 |
| Memory selects K frames, K = 2 / 4 / 8 | `answer_openeqa.py --evidence K --no-text` | 52.7 / 56.9 / 62.0 |
| Uniform K frames, K = 2 / 4 / 8 | `run_baselines_openeqa.py --frames K` | 50.0 / 55.9 / 61.6 |
| Uniform 50 frames, GPT-4o | `run_baselines_openeqa.py --frames 50` | 70.9 |
| Uniform 50 frames, Gemini-2.5-Flash | `--model google/gemini-2.5-flash` | 72.1 |
| Uniform 50 frames, Qwen2.5-VL-72B | `--model qwen/qwen2.5-vl-72b-instruct` | 63.1 |

`score_llm_match.py` implements the benchmark's LLM-Match protocol with an `openai/gpt-4o`
judge: a mark from 1 to 5 per answer, mapped to `(mark − 1) / 4` and reported on a 0–100
scale, with 1,000-sample bootstrap intervals. It writes `<predictions>.marks.jsonl` and
`<predictions>.score.json` next to each prediction file in `work/openeqa/`.

`benchmarks/openeqa/bench_latency.py` measures memory loading and evidence selection time.

## 3. ScanNet suite (hierarchy and retrieval against official annotations)

The suite asks how an answer is grounded: balanced yes/no relation probes and
single-instance retrieval queries on 12 scenes, generated from the ScanNet annotations and
never from a reconstruction.

**3a. Ground truth.** Deterministic (seed 42, namespaced per scene and task).

```bash
SUITE="scene0207_02 scene0645_00 scene0591_01 scene0608_00 scene0643_00 scene0697_01 \
scene0353_00 scene0580_01 scene0653_00 scene0426_00 scene0593_00 scene0231_00"

python benchmarks/scannet_suite/gen_gt_scannet.py --scenes $SUITE      # -> work/gt/
```

(`preselect_scenes.py` is the script that originally ranked the VSI-Bench ScanNet scenes
and chose these twelve; it is not needed when the list is given explicitly.)

**3b. Human audit.** A seeded 20 % sample of the episodes is checked by a person, who also
supplies the colour attributes ScanNet does not annotate.

```bash
python benchmarks/scannet_suite/audit/make_audit_pages.py    # -> work/audit/audit_<scene>.html
# open each page in a browser, mark the items, press "Export results",
# and move the exported audit_<scene>_results.json files into work/audit/results/
python benchmarks/scannet_suite/apply_audit.py               # exclusion list + colour labels
```

The paper's episode set (573 relation and 471 retrieval episodes after the audit) follows
from the authors' twelve verdict files, which are in `results/audit/results/` and are put in
place by `setup/restore_paper_results.sh`; skip the manual step to reproduce the paper, or
run your own audit to re-validate the generator (the set, and therefore the numbers, then
change slightly). In the paper's audit 98.6 % of the sampled episodes were confirmed.

**3c. Evaluation subset shared by every system** (50 relation probes and 40 retrieval
queries per scene, seed 42):

```bash
python benchmarks/scannet_suite/eval_subset.py
```

**3d. Systems.**

```bash
# SpatialMem, RGB only: uses the memories built in step 1 (CPU)
python benchmarks/scannet_suite/answer_ours_suite.py
python benchmarks/scannet_suite/answer_ours_suite.py --no-sweep \
    --out work/suite_results/ours_nosweep_pred.json
python benchmarks/scannet_suite/answer_ours_suite.py --no-hint \
    --out work/suite_results/ours_nohint_pred.json

# SpatialMem-RGBD, matched input: posed RGB-D instead of VGGT (GPU for layout and sweep)
for s in $SUITE; do benchmarks/scannet_suite/rgbd/build_scene_rgbd.sh $s 0; done
python benchmarks/scannet_suite/rgbd/sanity_gates.py
python benchmarks/scannet_suite/rgbd/answer_rgbd.py

# ConceptGraphs, matched input (GPU; see INSTALL.md section 6 for its environment)
for s in $SUITE; do benchmarks/scannet_suite/conceptgraphs/run_scene.sh $s 0 3; done
python benchmarks/scannet_suite/conceptgraphs/aggregate_report.py

# frame-based models: 8 uniformly sampled frames per scene (API)
python benchmarks/scannet_suite/run_baselines_suite.py
```

The RGB-only memory lives in its own self-estimated metric frame, so
`answer_ours_suite.py` registers it to the ScanNet frame with a 4-DoF similarity fitted at
scoring time from label-matched object centroids (`register.py`). The fit never enters the
answering path, and its residual is charged against our row.

**3e. Score.**

```bash
python benchmarks/scannet_suite/score_suite.py     # -> work/suite_results/T1_aggregate.{json,md}
```

Expected (95 % bootstrap intervals; n = 573 relation, 471 retrieval):

| System | Relation (all) | Relation (answerable) | SR_obj | Acc_parent | Presence |
|---|---|---|---|---|---|
| ConceptGraphs | 0.611 | 0.611 | 0.412 | 0.011 | – |
| SpatialMem-RGBD | 0.553 | 0.662 | 0.263 | 0.242 | – |
| SpatialMem | 0.433 | 0.611 | 0.176 | 0.149 | – |
| GPT-4o | 0.613 | 0.613 | – | – | 0.844 |
| Gemini-2.5-Flash | 0.604 | 0.604 | – | – | 0.894 |
| Qwen2.5-VL-72B | 0.586 | 0.586 | – | – | 0.757 |
| GPT-4o-mini | 0.548 | 0.548 | – | – | 0.722 |

**3f. Ablations and diagnostics** (all read the stored prediction files; CPU):

| Script | Produces |
|---|---|
| `ablation_from_pred.py` | layer ablation (wall anchors, flat hierarchy) and registration summary |
| `matched_subset.py`, `matched_intersection.py` | every system restricted to the episodes our memories resolve |
| `converged_split.py` | retrieval split by whether the scoring-time registration converged |
| `mle_r3.py` | localisation error and top-3 recall |
| `answer_scaled.py --scale 0.9` / `1.1` (`--no-register`) | metric-scale perturbation |
| `diagnostics.py` (`--rgbd`) | anchor ablation scored against annotations, candidate selection vs localisation |
| `description_quality.py` | colour recall of the description layers against the audited labels (API) |
| `scalability.py` | per-scene memory footprint and build cost from the build reports |
| `table_cells.py`, `gen_ci_tables.py` | every table cell and the LaTeX confidence-interval tables |

Footprint reported in the paper: median 14.3 KB per scene for the queryable index
(about 60 nodes), 4.07 MB over 287 scenes, median build time 118 s.

## 4. Casual egocentric captures (supplementary)

The same protocol on self-recorded rooms, with system-proposed, human-verified ground truth
(which is why no head-to-head claim rests on it). After building the scenes into
`data/egocentric/<scene>/`:

```bash
cd benchmarks/egocentric
python gen_gt.py                 # relation / retrieval / description episodes from the memory
python make_verifier.py          # browser page for human verification of the proposed GT
python consolidate_desc.py       # scene-level (Layer-2) descriptions from the per-view captions
python answer_ours.py && python score.py
python run_baselines.py && python score_baselines.py
python run_probes.py             # verification / consistency probes for the frame-based models
python ablation.py               # memory-layer ablation
```

## Running the build on your own video

```bash
pipeline/build_scene.sh living_room ~/videos/living_room.mp4 0
python benchmarks/openeqa/serialize_memory.py work/scenes/living_room
```

Guidelines for the capture: walk the room once, slowly, keep floor and at least part of the
ceiling in view at some point, and avoid motion blur. The metric scale comes from the
ceiling-height prior (`CEILING_HEIGHT`, default 2.5 m): set it if you know the real height.
