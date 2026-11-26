#!/usr/bin/env python
"""VSI-Bench uniform-frames baseline: LLaVA-Video-7B-Qwen2.

Calibration arm for our scorer (metrics.py).  The local checkpoint
lmms-lab/LLaVA-Video-7B-Qwen2 is the SAME weights as
lmms-lab/LLaVA-NeXT-Video-7B-Qwen2 (HuggingFace repo was renamed; the old URL
redirects), i.e. the model published as "LLaVA-NeXT-Video-7B" in the official
VSI-Bench table (thinking-in-space docs/resources/eval-bench.png,
arXiv:2412.14171): overall 35.6 with 32 frames.

This script replicates the official evaluation protocol from
thinking-in-space @ 51e089c3ae69b9435e9489058610f5b3964c56a8:
  * prompt template:  lmms_eval/tasks/vsibench/utils.py::vsibench_doc_to_text
    with the yaml "default" kwargs.  NOTE the empty-string pre_prompt is falsy
    in the official code, so the effective pre-prompt is
    "These are frames of a video."
  * model harness:    lmms_eval/models/llava_vid.py (conv_template=qwen_1_5,
    "<image>\n" prefix, overwrite_config below, fp16, greedy,
    max_new_tokens=16 from vsibench.yaml generation_kwargs)
  * frame sampling:   np.linspace(0, total_frames-1, 32, dtype=int)
    (llava_vid.load_video with max_frames_num=32, as in
    evaluate_all_in_one.sh: llava_next_video_7b_qwen2_32f)

Documented deviations from the published run (paper footnotes):
  1. video decoding uses OpenCV instead of decord (decord has no cp311 wheel
     in this env); frame INDICES are computed identically, only the JPEG/H264
     decoder differs.
  2. attn_implementation="sdpa" instead of the builder default
     "flash_attention_2" (flash-attn not installed); mathematically the same
     attention, minor floating-point differences possible.
  3. transformers 4.46.1 instead of the repo's pinned transformers submodule.
  4. generation is batch-size 1 exactly like the official wrapper; throughput
     comes from grouping questions by scene so each video is decoded once.

Resumable: ids already present in --output are skipped on restart.

Usage (GPU visibility is set by the caller / queue, --gpu is log-only):
  python run_frames_baseline.py --output <work>/outputs/vsi_frames_llava_video_7b_qwen2.jsonl [--limit 20] [--gpu 4]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import json
import os
import time

# Once the weights are cached, export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# before launching: it removes hub traffic and the 30 s retry stall in
# llava.conversation.  They are not forced here so a first run can download.

VSI_DIR = Path(__file__).resolve().parent
sys.path.insert(0, paths.LLAVA_NEXT_DIR)
sys.path.insert(0, str(VSI_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

import metrics  # noqa: E402  (our vendored official scorer)

DEFAULT_QUESTIONS = paths.VSI_QUESTIONS
DEFAULT_MODEL = paths.LLAVA_VIDEO_MODEL
DEFAULT_VIDEO_ROOT = paths.VSI_VIDEO_ROOT

# vsibench.yaml lmms_eval_specific_kwargs["default"] + the falsy-"" fallbacks
# hardcoded in vsibench_doc_to_text:
PRE_PROMPT = "These are frames of a video."
MCA_POST_PROMPT = "Answer with the option's letter from the given choices directly."
NA_POST_PROMPT = "Please answer the question using a single word or phrase."

# vsibench.yaml generation_kwargs (as consumed by llava_vid.generate_until)
MAX_NEW_TOKENS = 16

# llava_vid.py __init__ defaults used by the published run (evaluate_all_in_one.sh
# only overrides conv_template / max_frames_num / video_decode_backend)
OVERWRITE_CONFIG = {
    "mm_resampler_type": "spatial_pool",
    "mm_spatial_pool_stride": 2,
    "mm_spatial_pool_out_channels": 1024,
    "mm_spatial_pool_mode": "average",
    "mm_pooling_position": "after",
    "mm_newline_position": "grid",
    "add_faster_video": False,
    "delay_load": False,
}


def doc_to_text(doc: dict) -> str:
    """Verbatim logic of vsibench_doc_to_text (thinking-in-space @ 51e089c)."""
    question = doc["question"]
    if doc["question_type"] in metrics.NA_QUESTION_TYPES:
        return PRE_PROMPT + "\n" + question + "\n" + NA_POST_PROMPT
    if doc["question_type"] in metrics.MCA_QUESTION_TYPES:
        options = "Options:\n" + "\n".join(doc["options"])
        return "\n".join([PRE_PROMPT, question, options, MCA_POST_PROMPT])
    raise ValueError(f"Unknown question type: {doc['question_type']}")


def load_video_cv2(video_path: str, max_frames_num: int) -> np.ndarray:
    """llava_vid.load_video with OpenCV decoding (deviation #1).

    Official: vr=VideoReader(path); idx=np.linspace(0, len(vr)-1,
    max_frames_num, dtype=int); vr.get_batch(idx) -> (T,H,W,C) RGB uint8.
    We compute identical indices and decode by sequential grab() (exact,
    no keyframe-seek approximation), then convert BGR->RGB.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise RuntimeError(f"bad frame count {total} for {video_path}")
    frame_idx = np.linspace(0, total - 1, max_frames_num, dtype=int)
    wanted = sorted(set(int(i) for i in frame_idx))
    got = {}
    pos = 0
    for target in wanted:
        while pos < target:
            if not cap.grab():
                break
            pos += 1
        ok, frame = cap.read()  # grab+retrieve at `target`
        if not ok:
            break
        pos += 1
        got[target] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()
    if not got:
        raise RuntimeError(f"decoded zero frames from {video_path}")
    # pad any tail indices the container under-delivered with the last frame
    last = got[max(got)]
    missing = [i for i in wanted if i not in got]
    for i in missing:
        got[i] = last
    if missing:
        print(f"[warn] {video_path}: padded {len(missing)} missing frames "
              f"(container reported {total})", file=sys.stderr)
    return np.stack([got[int(i)] for i in frame_idx])


class LlavaVideoRunner:
    """Minimal replication of lmms_eval/models/llava_vid.py generate_until."""

    def __init__(self, model_path: str, max_frames_num: int):
        from llava.constants import (  # noqa: F401
            DEFAULT_IM_END_TOKEN,
            DEFAULT_IM_START_TOKEN,
            DEFAULT_IMAGE_TOKEN,
            IMAGE_TOKEN_INDEX,
        )
        from llava.conversation import SeparatorStyle, conv_templates
        from llava.mm_utils import (
            KeywordsStoppingCriteria,
            get_model_name_from_path,
            tokenizer_image_token,
        )
        from llava.model.builder import load_pretrained_model

        self._c = {
            "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
            "DEFAULT_IM_START_TOKEN": DEFAULT_IM_START_TOKEN,
            "DEFAULT_IM_END_TOKEN": DEFAULT_IM_END_TOKEN,
            "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
        }
        self._conv_templates = conv_templates
        self._SeparatorStyle = SeparatorStyle
        self._tokenizer_image_token = tokenizer_image_token
        self._KeywordsStoppingCriteria = KeywordsStoppingCriteria

        self.max_frames_num = max_frames_num
        model_name = get_model_name_from_path(model_path)
        print(f"[load] {model_name} from {model_path} (sdpa, fp16)", file=sys.stderr)
        t0 = time.time()
        # llava_vid passes overwrite_config; the builder default
        # attn_implementation="flash_attention_2" is overridden (deviation #2)
        self.tokenizer, self.model, self.image_processor, self.max_length = load_pretrained_model(
            model_path,
            None,
            model_name,
            device_map="cuda:0",
            overwrite_config=OVERWRITE_CONFIG,
            attn_implementation="sdpa",
        )
        self.model.eval()
        self.model.tie_weights()
        print(f"[load] done in {time.time() - t0:.1f}s", file=sys.stderr)

    def preprocess_video(self, video_path: str) -> torch.Tensor:
        video = load_video_cv2(video_path, self.max_frames_num)
        return self.image_processor.preprocess(video, return_tensors="pt")["pixel_values"].half().cuda()

    @torch.inference_mode()
    def answer(self, video_tensor: torch.Tensor, context: str) -> str:
        c = self._c
        videos = [video_tensor]
        if getattr(self.model.config, "mm_use_im_start_end", False):
            qs = c["DEFAULT_IM_START_TOKEN"] + c["DEFAULT_IMAGE_TOKEN"] + c["DEFAULT_IM_END_TOKEN"] + "\n" + context
        else:
            qs = c["DEFAULT_IMAGE_TOKEN"] * len(videos) + "\n" + context

        conv = self._conv_templates["qwen_1_5"].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = self._tokenizer_image_token(
            prompt, self.tokenizer, c["IMAGE_TOKEN_INDEX"], return_tensors="pt"
        ).unsqueeze(0).cuda()
        pad_token_ids = (
            self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        )
        attention_masks = input_ids.ne(pad_token_ids).long().cuda()

        stop_str = conv.sep if conv.sep_style != self._SeparatorStyle.TWO else conv.sep2
        stopping_criteria = self._KeywordsStoppingCriteria([stop_str], self.tokenizer, input_ids)

        # gen kwargs exactly as llava_vid.generate_until receives them from
        # vsibench.yaml: temperature=0 -> do_sample=False, top_p=1.0,
        # num_beams=1, max_new_tokens=16
        output_ids = self.model.generate(
            inputs=input_ids,
            images=videos,
            attention_mask=attention_masks,
            modalities=["video"],
            use_cache=True,
            stopping_criteria=[stopping_criteria],
            do_sample=False,
            temperature=0,
            top_p=1.0,
            num_beams=1,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


def load_questions(path: str):
    docs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def load_done_ids(output_path: str):
    done = set()
    if os.path.isfile(output_path):
        with open(output_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--questions", default=DEFAULT_QUESTIONS)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--video-root", default=DEFAULT_VIDEO_ROOT)
    ap.add_argument("--frames", type=int, default=32,
                    help="uniform frames per video (official LLaVA-NeXT-Video setting: 32)")
    ap.add_argument("--limit", type=int, default=0, help="answer at most N pending questions (0 = all)")
    ap.add_argument("--gpu", default=None,
                    help="log-only; device visibility must be set via CUDA_VISIBLE_DEVICES by the caller/queue")
    args = ap.parse_args()

    print(f"[env] gpu-arg={args.gpu} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} "
          f"torch={torch.__version__} frames={args.frames}", file=sys.stderr)

    docs = load_questions(args.questions)
    done = load_done_ids(args.output)
    pending = [d for d in docs if d["id"] not in done]
    # group by scene so each video is decoded/preprocessed once
    pending.sort(key=lambda d: (d["dataset"], d["scene_name"], d["id"]))
    if args.limit > 0:
        pending = pending[: args.limit]
    print(f"[plan] total={len(docs)} done={len(done)} pending={len(pending)}", file=sys.stderr)
    if not pending:
        print("[plan] nothing to do", file=sys.stderr)
    else:
        runner = LlavaVideoRunner(args.model_path, args.frames)
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

        cache_key, cache_tensor = None, None
        n_err = 0
        with open(args.output, "a", buffering=1) as out:
            for doc in tqdm(pending, desc="vsi-frames", file=sys.stderr, mininterval=15):
                video_path = os.path.join(args.video_root, doc["dataset"], doc["scene_name"] + ".mp4")
                key = (doc["dataset"], doc["scene_name"])
                try:
                    if key != cache_key:
                        cache_tensor = runner.preprocess_video(video_path)
                        cache_key = key
                    prediction = runner.answer(cache_tensor, doc_to_text(doc))
                except Exception as exc:  # mirror llava_vid: log, emit sentinel, continue
                    n_err += 1
                    cache_key, cache_tensor = None, None
                    print(f"[error] id={doc['id']} {video_path}: {exc!r}", file=sys.stderr)
                    prediction = "__VIDEO_OR_MODEL_ERROR__"
                rec = {
                    "id": doc["id"],
                    "dataset": doc["dataset"],
                    "scene_name": doc["scene_name"],
                    "question_type": doc["question_type"],
                    "question": doc["question"],
                    "options": doc["options"],
                    "ground_truth": doc["ground_truth"],
                    "prediction": prediction,
                    "n_frames": args.frames,
                    "model": os.path.basename(args.model_path.rstrip("/")),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if n_err:
            print(f"[warn] {n_err} records errored (sentinel prediction, scored 0)", file=sys.stderr)

    # score whatever the output file now holds, with the vendored official scorer
    agg = metrics.score_jsonl(args.output, mode="official")
    n_scored = len(load_done_ids(args.output))
    print(f"\n[score] official-mode aggregate over {n_scored} answered questions "
          f"({args.output}):")
    print(metrics.tabulate(agg))
    print(json.dumps({k: round(v * 100.0, 3) for k, v in agg.items()}))


if __name__ == "__main__":
    main()
