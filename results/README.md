# Stored results of the paper

The prediction files every table of the paper is computed from, laid out like the work
directory (`work/`), plus the cached language-model responses. `setup/restore_paper_results.sh`
copies them into place; `docs/REPRODUCE.md` section 0 lists the commands that turn them back
into the tables.

| Path | Contents |
|---|---|
| `outputs/` | VSI-Bench predictions: SpatialMem (`vsi_memory_answers_v2.jsonl`), without the detection sweep (`…_nosweep.jsonl`), and the LLaVA-Video-7B re-run (`vsi_frames_llava_video_7b_qwen2.jsonl`). One record per question with the prediction, the ground truth and the answering details. |
| `openeqa/` | OpenEQA episodic-memory predictions for every row (`*.jsonl`), the judge's per-question marks (`*.marks.jsonl`) and the aggregated LLM-Match scores (`*.score.json`). |
| `suite_results/` | ScanNet suite: the evaluation subset, predictions of SpatialMem (`ours_pred.json`), SpatialMem-RGBD (`ours_rgbd_pred.json`) and their ablations, raw answers of the frame-based models (`baselines_raw.jsonl`), and every derived table file. |
| `cg/` | ConceptGraphs baseline answers and metrics on the suite. |
| `gt/` | Suite ground truth: relation, retrieval and description episodes per scene, generated from the official ScanNet annotations by `benchmarks/scannet_suite/gen_gt_scannet.py`, and the audit sheets. |
| `audit/results/` | The human audit verdicts (and colour labels) that define the 573 relation / 471 retrieval episodes reported in the paper. |
| `scene_selection.json` | Scene inventory used to choose the twelve suite scenes. |
| `cache/*.tar.gz` | Responses of the hosted models, keyed by request hash (about 25,000 entries). With them, re-judging the OpenEQA predictions and re-answering from the original memories make no API calls. |
| `memories_index.tar.gz` | The queryable index (layout, object nodes, build report) of all 340 built scenes: the 287 VSI-Bench memories and the additional OpenEQA scenes. |

Notes

- Three OpenEQA ablation rows (`openeqa_ours_nodesc`, `openeqa_ours_layer1`, and
  `openeqa_ours_evidence_k8` with memory text) were run when 320 of the 953 questions had a
  built memory; their files hold those 320. All other rows hold 953.
- The memory index is enough to inspect the memories and to recompute the footprint
  statistics. Re-answering questions exactly as in the paper also needs each scene's point
  cloud, sparse points and caption files, which are too large for this repository; rebuild
  them with `pipeline/build_scene.sh`.
- The suite ground truth and audit files are annotations derived from ScanNet scenes (scene
  ids, object labels and box coordinates). They contain no ScanNet images or geometry; the
  ScanNet Terms of Use still govern the underlying data.
