#!/usr/bin/env python3
"""Object stage of the memory build: GroundingDINO -> SAM -> Describe Anything.

For every SpatialLM layout box the script

  1. finds the frames that observe it, by testing which sparse 3D points
     (each tagged with its source frame) fall inside the box;
  2. detects the object in those frames with GroundingDINO, prompted with the
     box's class name, and writes the 2D boxes to ``<label>_boxes/``;
  3. masks each detection with SAM and captions the masked region with the
     Describe Anything Model (DAM), writing the per-view Layer-1 text and the
     evidence crops to ``<label>_describe/``.

Inputs, all inside the scene directory (``--image_root_folder``):
    <scene>_images_layout_inverse.txt   layout boxes in the reconstruction frame
    sparse/points3D.txt, sparse/images.txt
    images/                             the sampled video frames

This stage makes no API calls.  The ``*_summary.txt`` files it writes are
placeholders that keep the on-disk layout stable; the scene-level (Layer-2)
description is consolidated from the per-view captions afterwards.

Third-party code is imported from ``third_party/GroundingDINO`` and
``third_party/describe_anything`` (see setup/install_third_party.sh).
"""
import argparse
import ast
import os
import re
import sys
from collections import namedtuple

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import SamModel, SamProcessor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spatialmem import paths  # noqa: E402

sys.path.insert(0, paths.THIRD_PARTY)
from GroundingDINO.groundingdino.util.inference import (  # noqa: E402
    annotate, load_image, load_model, predict,
)
from describe_anything.dam import DescribeAnythingModel, disable_torch_init  # noqa: E402

DAM_MODEL = paths.DAM_MODEL_PATH

# --- module-level model cache: load each heavy model once per process ---
_MODEL_CACHE = {}

def _cached_sam(device):
    if "sam" not in _MODEL_CACHE:
        _MODEL_CACHE["sam"] = (
            SamModel.from_pretrained("facebook/sam-vit-huge").to(device),
            SamProcessor.from_pretrained("facebook/sam-vit-huge"),
        )
    return _MODEL_CACHE["sam"]

def _cached_dam(model_path, conv_mode, prompt_mode, device):
    key = ("dam", model_path, conv_mode, prompt_mode)
    if key not in _MODEL_CACHE:
        disable_torch_init()
        _MODEL_CACHE[key] = DescribeAnythingModel(
            model_path=model_path,
            conv_mode=conv_mode,
            prompt_mode=prompt_mode,
        ).to(device)
    return _MODEL_CACHE[key]

def _cached_gdino(config_path, checkpoint_path):
    key = ("gdino", config_path, checkpoint_path)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = load_model(config_path, checkpoint_path)
    return _MODEL_CACHE[key]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the retrieve_obj pipeline (GroundingDINO → SAM → DAM)."
    )
    parser.add_argument(
        "--config_path", required=True,
        help="GroundingDINO config file"
    )
    parser.add_argument(
        "--checkpoint_path", required=True,
        help="GroundingDINO model weights"
    )
    parser.add_argument(
        "--device", default="cuda",
        help="‘cpu’ or ‘cuda’"
    )
    parser.add_argument(
        "--image_root_folder", required=True,
        help="scene directory, with a trailing slash (e.g. work/scenes/my_room/)"
    )
    parser.add_argument(
        "--image_path_folder", required=True,
        help="folder holding the sampled frames (e.g. work/scenes/my_room/images/)"
    )
    parser.add_argument(
        "--box_treshold", type=float, default=0.35,
        help="GroundingDINO box threshold"
    )
    parser.add_argument(
        "--text_threshold", type=float, default=0.25,
        help="GroundingDINO text threshold"
    )
    parser.add_argument(
        "--output_path", default=None,
        help="(optional) updated_labels.txt output file"
    )
    parser.add_argument(
        "--output_annotated_image_dir", required=True,
        help="where to save DINO‐annotated images"
    )
    return parser.parse_args()

args = parse_args()

# assign to your globals
CONFIG_PATH                = args.config_path
CHECKPOINT_PATH            = args.checkpoint_path
DEVICE                     = args.device
IMAGE_ROOT_FOLDER          = args.image_root_folder
IMAGE_PATH_FOLDER         = args.image_path_folder
BOX_THRESHOLD              = args.box_treshold
TEXT_THRESHOLD             = args.text_threshold
OUTPUT_PATH                = args.output_path
OUTPUT_ANNOTATED_IMAGE_DIR = args.output_annotated_image_dir


def process_images_with_groundingdino(image_paths, text_prompt, output_dir, config_path, checkpoint_path, device, box_threshold=0.35, text_threshold=0.25):
    """
    Processes a list of images using the GroundingDINO model to generate annotated images.
    
    Args:
        image_paths (list): List of image paths to be processed.
        text_prompt (str): Text prompt to guide the model in object detection.
        output_dir (str): Directory to save the annotated images.
        config_path (str): Path to the configuration file for the model.
        checkpoint_path (str): Path to the model checkpoint file.
        device (str): Device to run the model on, either "cpu" or "cuda".
        box_threshold (float): Threshold for object detection boxes.
        text_threshold (float): Threshold for text-based object detection.
    
    Returns:
        None
    """
    # Load model
    model = _cached_gdino(config_path, checkpoint_path)

    for image_path in image_paths:
        # Load the image
        image_source, image = load_image(image_path)

        # Run prediction using GroundingDINO
        boxes, logits, phrases = predict(
            model=model,
            image=image,
            caption=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=device,
        )

        # Annotate the image
        annotated_frame = annotate(image_source=image_source, boxes=boxes, logits=logits, phrases=phrases)

        # Save the annotated image
        output_image_path = f"{output_dir}/{image_path.split('/')[-1]}"  # Save with the same filename
        cv2.imwrite(output_image_path, annotated_frame)
        print(f"Annotated image saved at {output_image_path}")

        # save boxes for further processing in files
        boxes = boxes.tolist()  # Convert to list for easier handling
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        boxes_file_path = os.path.join(output_dir, f"{os.path.basename(image_path)}_boxes.txt")
        with open(boxes_file_path, 'w') as f:
            f.write(str(boxes))
        print(f"Boxes saved at {boxes_file_path}")


# Apply SAM to the image
def apply_sam(image, input_points=None, input_boxes=None, input_labels=None, sam_processor=None, sam_model=None, device=None):
    inputs = sam_processor(image, input_points=input_points, input_boxes=input_boxes,
                           input_labels=input_labels, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = sam_model(**inputs)

    masks = sam_processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu()
    )[0][0]
    scores = outputs.iou_scores[0, 0]

    mask_selection_index = scores.argmax()

    mask_np = masks[mask_selection_index].numpy()

    return mask_np


def add_contour(img, mask, input_points=None, input_boxes=None):
    img = img.copy()

    # Draw contour
    mask = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (1.0, 1.0, 1.0), thickness=6)

    # Draw points if provided
    if input_points is not None:
        for points in input_points:
            for x, y in points:
                cv2.circle(img, (int(x), int(y)), radius=10, color=(1.0, 0.0, 0.0), thickness=-1)
                cv2.circle(img, (int(x), int(y)), radius=10, color=(1.0, 1.0, 1.0), thickness=2)

    # Draw boxes if provided
    if input_boxes is not None:
        for box_batch in input_boxes:
            for box in box_batch:
                # Flatten the box if it has extra nesting
                if isinstance(box[0], list):  # Check if box is a nested list
                    for sub_box in box:  # Unpack nested list
                        x1, y1, x2, y2 = map(int, sub_box)  # Flatten and cast to integers
                        cv2.rectangle(img, (x1, y1), (x2, y2), color=(1.0, 1.0, 1.0), thickness=4)
                        cv2.rectangle(img, (x1, y1), (x2, y2), color=(1.0, 0.0, 0.0), thickness=2)
                else:
                    x1, y1, x2, y2 = map(int, box)  # If not nested, just process as usual
                    cv2.rectangle(img, (x1, y1), (x2, y2), color=(1.0, 1.0, 1.0), thickness=4)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color=(1.0, 0.0, 0.0), thickness=2)

    return img



# Denormalize coordinates from 0-1 range to image pixel values
def denormalize_coordinates(coords, image_size, is_box=False):
    width, height = image_size
    if is_box:
        x1, y1, x2, y2 = coords
        return [int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height)]
    else:
        x, y = coords
        return [int(x * width), int(y * height)]


# Print streaming text (for live output)
def print_streaming(text):
    print(text, end="", flush=True)

def dam_general_description(
        image_path,
        box=None,
        use_box=True,
        label=None,
        model_path=DAM_MODEL,
        prompt_mode='focal_prompt',
        conv_mode='v1',
        temperature=0.2,
        top_p=0.5,
        output_image_path=None,
        normalized_coords=False,
        no_stream=False):
    """
    Generate a general description of the main object using DAM-3B.
    This focuses on the primary labeled object's appearance and immediate context.
    """
    query = (
        f"<image>\nDescribe the main object '{label}' in this region. "
        "Focus on its overall appearance, color, material, size, and general positioning. "
        "Provide a concise but comprehensive description of the primary object."
    )
    
    return _dam_core_processing(
        image_path=image_path,
        box=box,
        use_box=use_box,
        label=label,
        query=query,
        model_path=model_path,
        prompt_mode=prompt_mode,
        conv_mode=conv_mode,
        temperature=temperature,
        top_p=top_p,
        output_image_path=output_image_path,
        normalized_coords=normalized_coords,
        no_stream=no_stream,
        description_type='general'
    )

def dam_detailed_description(
        image_path,
        box=None,
        use_box=True,
        label=None,
        model_path=DAM_MODEL,
        prompt_mode='focal_prompt',
        conv_mode='v1',
        temperature=0.2,
        top_p=0.5,
        output_image_path=None,
        normalized_coords=False,
        no_stream=False):
    """
    Generate detailed object-level descriptions of all objects in the region.
    This includes the main object plus all surrounding objects and their relationships.
    """
    query = (
        f"<image>\nLook at this region containing '{label}' and describe ALL objects you can see in detail. "
        f"Start with the main {label}, then describe every other object in the area: "
        "cushions, pillows, tables, decorations, electronics, books, plants, etc. "
        "For each object, describe its color, material, size, position relative to other objects. "
        "If there are multiple similar objects (like two tables), distinguish them by their position "
        "relative to other objects (e.g., 'the table next to the white sofa' vs 'the table further from the bed'). "
        "Be very thorough and describe the spatial relationships between objects."
    )
    
    return _dam_core_processing(
        image_path=image_path,
        box=box,
        use_box=use_box,
        label=label,
        query=query,
        model_path=model_path,
        prompt_mode=prompt_mode,
        conv_mode=conv_mode,
        temperature=temperature,
        top_p=top_p,
        output_image_path=output_image_path,
        normalized_coords=normalized_coords,
        no_stream=no_stream,
        description_type='detailed'
    )

def detect_multiple_objects_in_region(
        image_path,
        box=None,
        use_box=True,
        label=None,
        model_path=DAM_MODEL,
        prompt_mode='focal_prompt',
        conv_mode='v1',
        temperature=0.1,
        top_p=0.3,
        normalized_coords=False):
    """
    Detect if there are multiple instances of the target object in the region
    and provide relative positioning descriptions.
    """
    query = (
        f"<image>\nCarefully examine this region for multiple instances of '{label}'. "
        f"If you see more than one {label}, describe each one using relative positioning "
        "to distinguish them (e.g., 'the left table', 'the table closer to the window', "
        "'the larger table', 'the table next to the sofa'). "
        f"If you only see one {label}, simply state 'single {label} detected'. "
        "Focus on spatial relationships and distinctive characteristics to differentiate them."
    )
    
    return _dam_core_processing(
        image_path=image_path,
        box=box,
        use_box=use_box,
        label=label,
        query=query,
        model_path=model_path,
        prompt_mode=prompt_mode,
        conv_mode=conv_mode,
        temperature=temperature,
        top_p=top_p,
        output_image_path=None,
        normalized_coords=normalized_coords,
        no_stream=True,
        description_type='multiplicity'
    )

def dam_main(
        image_path,
        box=None,
        use_box=True,
        label=None,
        query="<image>\nDescribe the region inside the box in detail. Describe the object's color and distinctive features.",
        model_path=DAM_MODEL,
        prompt_mode='focal_prompt',
        conv_mode='v1',
        temperature=0.2,
        top_p=0.5,
        output_image_path=None,
        normalized_coords=False,
        no_stream=False):
    """
    Legacy compatibility function - maintains original dam_main interface.
    For enhanced two-layer descriptions, use process_image_with_two_layer_descriptions instead.
    """
    return _dam_core_processing(
        image_path=image_path,
        box=box,
        use_box=use_box,
        label=label,
        query=query,
        model_path=model_path,
        prompt_mode=prompt_mode,
        conv_mode=conv_mode,
        temperature=temperature,
        top_p=top_p,
        output_image_path=output_image_path,
        normalized_coords=normalized_coords,
        no_stream=no_stream,
        description_type='original'
    )

def _dam_core_processing(
        image_path,
        box=None,
        use_box=True,
        label=None,
        query="<image>\nDescribe the masked region in detail.",
        model_path=DAM_MODEL,
        prompt_mode='focal_prompt',
        conv_mode='v1',
        temperature=0.2,
        top_p=0.5,
        output_image_path=None,
        normalized_coords=False,
        no_stream=False,
        description_type='original'):
    """
    Core processing function for DAM model - handles SAM masking and DAM description generation.
    This is used by all the different description functions.
    """
    # Build the DAM query if a label is provided
    if label:
        base_query = (
            f"Describe the object '{label}' and its immediate context. "
            "Include necessary details on color, shape, surroundings, distinctive features, and object-level information."
        )
        query = f"{base_query}\n{query}"

    # Load the image
    img = Image.open(image_path).convert('RGB')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize SAM
    sam_model, sam_processor = _cached_sam(device)
    image_size = img.size  # (width, height)

    # Obtain mask via SAM
    if use_box:
        input_boxes = ast.literal_eval(box)
        if normalized_coords:
            input_boxes = denormalize_coordinates(input_boxes, image_size, is_box=True)
        input_boxes = [[input_boxes]]  # Add an extra level of nesting

        # If no box is provided, skip
        if not input_boxes or not input_boxes[0]:
            with open(os.path.join(OUTPUT_DIR_DESCRIBE, f"{label or 'no_label'}_skipped_images.txt"), "a") as f:
                f.write(f"{os.path.basename(image_path)}\n")
            print(f"No box provided, skipping image: {image_path}")
            return

        mask_np = apply_sam(
            img,
            input_boxes=input_boxes,
            sam_processor=sam_processor,
            sam_model=sam_model,
            device=device
        )
    else:
        input_points = ast.literal_eval(points)
        if normalized_coords:
            input_points = [denormalize_coordinates(pt, image_size) for pt in input_points]
        input_labels = [1] * len(input_points)
        input_points = [input_points]
        input_labels = [input_labels]
        mask_np = apply_sam(
            img,
            input_points=input_points,
            input_labels=input_labels,
            sam_processor=sam_processor,
            sam_model=sam_model,
            device=device
        )

    if mask_np is None or not np.any(mask_np):
        print(f"Empty SAM mask; skipping crop for {label} in {image_path}")
        return ""

    mask = Image.fromarray((mask_np * 255).astype(np.uint8))

    # Initialize DAM
    prompt_modes = {"focal_prompt": "full+focal_crop"}
    dam = _cached_dam(model_path, conv_mode, prompt_modes.get(prompt_mode, prompt_mode), device)

    # Generate description
    description = ""
    if not no_stream:
        # Streaming mode: accumulate tokens
        for token in dam.get_description(
                img,
                mask,
                query=query,
                streaming=True,
                temperature=temperature,
                top_p=top_p,
                num_beams=1,
                max_new_tokens=512
        ):
            print_streaming(token)
            description += token
        print()  # newline
    else:
        # Non-streaming mode: get full string
        description = dam.get_description(
            img,
            mask,
            query=query,
            temperature=temperature,
            top_p=top_p,
            num_beams=1,
            max_new_tokens=512,
        ).strip()
        print(f"Description:\n{description}")

    # Prepare file names
    image_base = os.path.splitext(os.path.basename(image_path))[0]
    safe_label = label.replace(" ", "_") if label else "no_label"

    # Save descriptions based on type
    if description_type == 'general':
        # General description file
        general_fname = os.path.join(
            OUTPUT_DIR_DESCRIBE,
            f"{safe_label}_general_descriptions.txt"
        )
        with open(general_fname, "a", encoding="utf-8") as f:
            f.write(f"{image_base}: {description}\n\n")
    elif description_type == 'detailed':
        # Detailed description file
        detailed_fname = os.path.join(
            OUTPUT_DIR_DESCRIBE,
            f"{safe_label}_detailed_descriptions.txt"
        )
        with open(detailed_fname, "a", encoding="utf-8") as f:
            f.write(f"{image_base}: {description}\n\n")
    elif description_type == 'multiplicity':
        # Multiplicity detection file
        multi_fname = os.path.join(
            OUTPUT_DIR_DESCRIBE,
            f"{safe_label}_multiplicity.txt"
        )
        with open(multi_fname, "a", encoding="utf-8") as f:
            f.write(f"{image_base}: {description}\n\n")
    else:
        # Original behavior - per-image and aggregated files
        per_image_fname = os.path.join(
            OUTPUT_DIR_DESCRIBE,
            f"{safe_label}_{image_base}.txt"
        )
        with open(per_image_fname, "a", encoding="utf-8") as f_img:
            f_img.write(description + "\n")

        if label:
            agg_fname = os.path.join(
                OUTPUT_DIR_DESCRIBE,
                f"{safe_label}_descriptions.txt"
            )
            with open(agg_fname, "a") as f_agg:
                f_agg.write(f"{image_base}: {description}\n\n")

    # Optionally save visualization
    if output_image_path:
        img_np = np.asarray(img).astype(float) / 255.0
        vis_points = None if use_box else input_points
        vis_boxes = input_boxes if use_box else None

        img_with_contour_np = add_contour(
            img_np,
            mask_np,
            input_points=vis_points,
            input_boxes=vis_boxes
        )
        img_with_contour_pil = Image.fromarray((img_with_contour_np * 255.0).astype(np.uint8))
        img_with_contour_pil.save(output_image_path)
        print(f"Output image with contour saved as {output_image_path}")

    # Return the description and boxes/points
    return {
        'description': description,
        'boxes': input_boxes if use_box else input_points,
        'image_path': image_path,
        'label': label
    }


# --- Data Classes and Entity Definitions -----------------------------------

Point3D = namedtuple(
    "Point3D", ["id", "xyz", "rgb", "error", "image_ids", "point2D_idxs"]
)

class Wall:
    def __init__(self, ax, ay, az, bx, by, bz, height, thickness):
        self.entity_label = "wall"
        self.ax = ax; self.ay = ay; self.az = az
        self.bx = bx; self.by = by; self.bz = bz
        self.height = height; self.thickness = thickness

    def is_point_on_wall(self, point):
        px, py, _ = point
        return self.ax <= px <= self.bx and self.ay <= py <= self.by

class Door:
    def __init__(self, wall, px, py, pz, width, height):
        self.entity_label = "door"
        self.wall = wall
        self.px = px; self.py = py; self.pz = pz
        self.width = width; self.height = height

    def is_point_in_door(self, point):
        px, py, _ = point
        return (self.px - self.width/2 <= px <= self.px + self.width/2 and
                self.py - self.height/2 <= py <= self.py + self.height/2)

class Window:
    def __init__(self, wall, px, py, pz, width, height):
        self.entity_label = "window"
        self.wall = wall
        self.px = px; self.py = py; self.pz = pz
        self.width = width; self.height = height

    def is_point_in_window(self, point):
        px, py, _ = point
        return (self.px - self.width/2 <= px <= self.px + self.width/2 and
                self.py - self.height/2 <= py <= self.py + self.height/2)

class Bbox:
    def __init__(self, class_name, px, py, pz, angle_z, sx, sy, sz):
        self.entity_label = "bbox"
        self.class_name = class_name
        self.px = px; self.py = py; self.pz = pz
        self.angle_z = angle_z
        self.sx = sx; self.sy = sy; self.sz = sz

    def is_point_in_bbox(self, point):
        px, py, pz = point
        return (
            self.px - self.sx/2 <= px <= self.px + self.sx/2 and
            self.py - self.sy/2 <= py <= self.py + self.sy/2 and
            self.pz - self.sz/2 <= pz <= self.pz + self.sz/2
        )

# --- I/O and Parsing -------------------------------------------------------

def read_entities_from_txt(file_path):
    entities = []
    with open(file_path, "r") as f:
        for line in f:
            if line.startswith("wall_"):
                m = re.match(r"wall_\d+=Wall\(([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+)\)", line)
                if m:
                    args = list(map(float, m.groups()))
                    entities.append(Wall(*args))
            elif line.startswith("door_"):
                m = re.match(r"door_\d+=Door\((wall_\d+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+)\)", line)
                if m:
                    wall, *nums = m.groups()
                    args = list(map(float, nums))
                    entities.append(Door(wall, *args))
            elif line.startswith("window_"):
                m = re.match(r"window_\d+=Window\((wall_\d+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+)\)", line)
                if m:
                    wall, *nums = m.groups()
                    args = list(map(float, nums))
                    entities.append(Window(wall, *args))
            elif line.startswith("bbox_"):
                m = re.match(r"bbox_\d+=Bbox\((\w+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+)\)", line)
                if m:
                    cls, *nums = m.groups()
                    args = list(map(float, nums))
                    entities.append(Bbox(cls, *args))
    return entities

def read_point_cloud(file_path):
    points = {}
    with open(file_path, "r") as f:
        for line in f:
            if line.startswith("#"): continue
            data = line.split()
            pid = int(data[0])
            xyz = np.array(list(map(float, data[1:4])))
            rgb = np.array(list(map(int, data[4:7])))
            err = float(data[7])
            image_ids = []
            p2d = []
            track = data[8:]
            for i in range(0, len(track), 2):
                image_ids.append(int(track[i]))
                p2d.append(int(track[i+1]))
            points[pid] = Point3D(pid, xyz, rgb, err, image_ids, p2d)
    return points

def get_image_paths_from_images_txt(images_txt_path):
    image_paths = {}
    with open(images_txt_path, 'r') as f:
        for line in f:
            if line.startswith("#"): continue
            parts = line.split()
            if parts[-1].lower().endswith(".jpg"):
                try:
                    img_id = int(float(parts[0]))
                    image_paths[img_id] = parts[-1]
                except ValueError:
                    continue
    return image_paths

# --- Labeling and Range Computation ----------------------------------------

def label_points_with_entities(points, entities):
    labeled = {}
    for ent in entities:
        key = ent.class_name if isinstance(ent, Bbox) else ent.entity_label
        if key not in labeled:
            labeled[key] = []
        for pt in points.values():
            if isinstance(ent, Bbox) and ent.is_point_in_bbox(pt.xyz):
                labeled[ent.class_name].append(pt)
            elif isinstance(ent, Wall) and ent.is_point_on_wall(pt.xyz):
                labeled['wall'].append(pt)
            elif isinstance(ent, Door) and ent.is_point_in_door(pt.xyz):
                labeled['door'].append(pt)
            elif isinstance(ent, Window) and ent.is_point_in_window(pt.xyz):
                labeled['window'].append(pt)
    return labeled

def get_image_ranges(image_ids, image_paths):
    if not image_ids:
        return [], []
    unique = sorted(set(image_ids))
    ranges = []
    s = e = unique[0]
    for x in unique[1:]:
        if x == e + 1:
            e = x
        else:
            ranges.append(f"{s}-{e}" if s != e else f"{s}")
            s = e = x
    ranges.append(f"{s}-{e}" if s != e else f"{s}")
    paths = [image_paths[i] for i in unique if i in image_paths]
    return ranges, paths

# --- Display ---------------------------------------------------------------

def display_labeled_points(labeled, image_paths):
    label_links = {}
    for label, pts in labeled.items():
        print(f"{label}: {len(pts)} points inside the entity")
        ids = []
        for pt in pts:
            ids.extend(pt.image_ids)

        if ids:
            rngs, paths = get_image_ranges(ids, image_paths)
            print(f"Images containing {label}: {', '.join(rngs)}")
            print(f"Image paths for {label}: {', '.join(paths)}")
        else:
            print(f"Images containing {label}: None")
            rngs, paths = [], []

        label_links[label] = paths             # now safe in both branches

    return label_links


def process_image_with_two_layer_descriptions(
        image_path,
        box_file_path,
        label,
        output_dir_describe):
    """
    Process a single image with both general and detailed descriptions.
    This is the enhanced version that replaces the original dam_main call.
    """
    # Read the box file content
    if not os.path.exists(box_file_path):
        print(f"Box file does not exist for image {image_path}, skipping.")
        return None

    # Read the content of the box file
    box = open(box_file_path, 'r').read()

    # If box is empty, skip this round of processing
    if box.strip() == '[]' or box.strip() == '' or box.strip() == 'None' or box.strip() == '[]\n':
        print(f"No bounding box found for image {image_path}, skipping.")
        return None

    print(f"Processing image with two-layer descriptions: {image_path}")
    
    # Step 1: Check for multiple objects
    print("  → Detecting multiple objects...")
    multiplicity_result = detect_multiple_objects_in_region(
        image_path=image_path,
        box=box,
        use_box=True,
        label=label,
        normalized_coords=False
    )
    
    # Step 2: Generate general description
    print("  → Generating general description...")
    general_result = dam_general_description(
        image_path=image_path,
        box=box,
        use_box=True,
        label=label,
        temperature=0.2,
        top_p=0.5,
        normalized_coords=False,
        no_stream=False
    )
    
    # Step 3: Generate detailed description  
    print("  → Generating detailed object-level description...")
    detailed_result = dam_detailed_description(
        image_path=image_path,
        box=box,
        use_box=True,
        label=label,
        temperature=0.2,
        top_p=0.5,
        normalized_coords=False,
        no_stream=False
    )
    
    # Step 4: Save visualization (optional)
    output_image_path = os.path.join(output_dir_describe, os.path.basename(image_path))
    _dam_core_processing(
        image_path=image_path,
        box=box,
        use_box=True,
        label=label,
        query="<image>\nVisualization for debugging purposes.",
        temperature=0.2,
        top_p=0.5,
        output_image_path=output_image_path,
        normalized_coords=False,
        no_stream=True,
        description_type='visualization'
    )
    
    print(f"  ✓ Completed two-layer processing for {os.path.basename(image_path)}")
    
    return {
        'multiplicity': multiplicity_result,
        'general': general_result,
        'detailed': detailed_result,
        'image_path': image_path,
        'label': label
    }

def create_enhanced_summary(label, output_dir_describe):
    """
    Create enhanced summaries from both general and detailed descriptions.
    """
    safe_label = label.replace(" ", "_")
    
    # File paths
    general_file = os.path.join(output_dir_describe, f"{safe_label}_general_descriptions.txt")
    detailed_file = os.path.join(output_dir_describe, f"{safe_label}_detailed_descriptions.txt")
    multiplicity_file = os.path.join(output_dir_describe, f"{safe_label}_multiplicity.txt")
    
    summaries = {}
    
    # Create general summary
    if os.path.exists(general_file):
        print(f"Creating general summary for {label}...")
        general_summary = summarize_images_from_file(
            file_path=general_file,
            label=label,
            model="gpt-4o-mini"
        )
        summaries['general'] = general_summary
        
        # Save general summary
        general_summary_file = os.path.join(output_dir_describe, f"{safe_label}_general_summary.txt")
        with open(general_summary_file, "w", encoding="utf-8") as f:
            f.write(general_summary)
        print(f"General summary saved to {general_summary_file}")
    
    # Create detailed summary
    if os.path.exists(detailed_file):
        print(f"Creating detailed summary for {label}...")
        detailed_summary = summarize_images_from_file(
            file_path=detailed_file,
            label=f"{label} and surrounding objects",
            model="gpt-4o-mini"
        )
        summaries['detailed'] = detailed_summary
        
        # Save detailed summary
        detailed_summary_file = os.path.join(output_dir_describe, f"{safe_label}_detailed_summary.txt")
        with open(detailed_summary_file, "w", encoding="utf-8") as f:
            f.write(detailed_summary)
        print(f"Detailed summary saved to {detailed_summary_file}")
    
    # Create combined summary
    if 'general' in summaries and 'detailed' in summaries:
        combined_summary = (
            f"=== GENERAL DESCRIPTION OF {label.upper()} ===\n"
            f"{summaries['general']}\n\n"
            f"=== DETAILED OBJECT-LEVEL DESCRIPTION ===\n"
            f"{summaries['detailed']}"
        )
        
        combined_summary_file = os.path.join(output_dir_describe, f"{safe_label}_combined_summary.txt")
        with open(combined_summary_file, "w", encoding="utf-8") as f:
            f.write(combined_summary)
        print(f"Combined summary saved to {combined_summary_file}")
        summaries['combined'] = combined_summary
    
    return summaries

def summarize_images_from_file(file_path: str,
                               label: str,
                               model: str = "gpt-4o-mini") -> str:
    """
    1) Reads `file_path`, which contains lines like:
         Image1: a chair and a table...
         Image2: a lamp on the desk...
       (possibly repeated many times)

    2) Keeps only the *last* description for each image ID.

    3) Returns a placeholder summary that records how many views were
       pooled (see the note at the end of this function).
    """
    print(f"🔍 Reading descriptions from: {file_path}")
    print(f"🎯 Target label: {label}")
    
    # Check if file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Description file not found: {file_path}")
    
    # --- 1) Load and keep only latest per image ID ---
    latest = {}
    # Updated pattern to handle different formats: "filename: description" or "123: description"
    patterns = [
        re.compile(r'^([^:]+):\s*(.*)$'),  # General pattern: anything before colon
        re.compile(r'^(\d+):\s*(.*)$'),    # Numeric pattern: numbers before colon
    ]
    
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        print(f"📄 File contains {len(lines)} lines")
        
        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
                
            matched = False
            for pattern in patterns:
                m = pattern.match(line)
                if m:
                    img_id, desc = m.groups()
                    # Clean up the image ID (remove file extensions, keep just the identifier)
                    img_id = img_id.split('.')[0]  # Remove file extension
                    latest[img_id] = desc.strip()
                    matched = True
                    break
            
            if not matched and line:
                print(f"⚠️  Line {line_num} didn't match pattern: {line[:100]}...")

    if not latest:
        # If no structured format found, try to read the whole file as one description
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            if content:
                latest['all_images'] = content
                print("📝 No structured format found, using entire file content")
            else:
                raise ValueError(f"No descriptions found in file: {file_path}")

    print(f"✅ Found descriptions for {len(latest)} image(s)")

    # --- 3) Placeholder summary ---------------------------------------------
    # The construction stage is API-free by design.  The scene-level (Layer-2)
    # description is consolidated afterwards from the per-view captions written
    # above; this file only records how many views were pooled, so the on-disk
    # layout of a scene stays the same whether or not that step has run.
    return (
        f"Multiple descriptions of {label} were found across different viewpoints. "
        f"This {label} appears in various contexts within the scene. "
        f"Based on {len(latest)} different observations, it shows consistent "
        f"characteristics and positioning within the environment."
    )


# --- Main ------------------------------------------------------------------

if __name__ == "__main__":
    # derive test name from the folder, e.g. "ht"
    test_name = os.path.basename(os.path.normpath(IMAGE_ROOT_FOLDER))

    # build paths relative to IMAGE_ROOT_FOLDER
    layout_file      = os.path.join(IMAGE_ROOT_FOLDER, f"{test_name}_images_layout_inverse.txt")
    points3d_file    = os.path.join(IMAGE_ROOT_FOLDER, "sparse", "points3D.txt")
    images_txt_file  = os.path.join(IMAGE_ROOT_FOLDER, "sparse", "images.txt")

    entities    = read_entities_from_txt(layout_file)
    points      = read_point_cloud(points3d_file)
    image_paths = get_image_paths_from_images_txt(images_txt_file)

    # associate layout boxes with frames through the per-frame sparse points

    labeled = label_points_with_entities(points, entities)

    label_links = display_labeled_points(labeled, image_paths)

    print("Label links:", label_links)

    for label, frame_names in label_links.items():
        if label == 'wall':
            continue
        elif label == 'door':
            continue
        elif label == 'window':
            continue
        else:
            print(f"Label: {label}, Image Paths: {frame_names}")
            output_annotationed_image_dir = OUTPUT_ANNOTATED_IMAGE_DIR + label + "/"
            # make sure the output directory exists
            if not os.path.exists(output_annotationed_image_dir):
                os.makedirs(output_annotationed_image_dir)
            image_paths_label = []
            for path in frame_names:
                image_paths_label.append(os.path.join(IMAGE_PATH_FOLDER, path))
            process_images_with_groundingdino(image_paths_label, label, output_annotationed_image_dir, CONFIG_PATH, CHECKPOINT_PATH, DEVICE)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            sam_model, sam_processor = _cached_sam(device)

            # Define the other required parameters
            TEXT_PROMPT = label
            image_folder = output_annotationed_image_dir
            image_paths = [os.path.join(image_folder, img) for img in os.listdir(image_folder) if img.endswith(('.jpg', '.png'))]
            OUTPUT_DIR = IMAGE_ROOT_FOLDER + label + "_boxes/"
            OUTPUT_DIR_DESCRIBE = IMAGE_ROOT_FOLDER + label + "_describe/"
            # make sure it exist
            if not os.path.exists(OUTPUT_DIR):
                os.makedirs(OUTPUT_DIR)
            if not os.path.exists(OUTPUT_DIR_DESCRIBE):
                os.makedirs(OUTPUT_DIR_DESCRIBE)
            DESCRIPTION_FILE = IMAGE_ROOT_FOLDER + label + "_descriptions.txt"
            DEVICE = "cuda"  # Set to "cpu" if using CPU

            boxes = process_images_with_groundingdino(image_paths, TEXT_PROMPT, OUTPUT_DIR, CONFIG_PATH, CHECKPOINT_PATH, DEVICE)
            print("Boxes detected:", boxes)
            # Enhanced processing with two-layer descriptions
            print(f"\n🔍 Starting enhanced two-layer description processing for {label}")
            for image in image_paths:
                print(f"\nProcessing image: {image}")
                
                # Define paths
                box_file_path = os.path.join(OUTPUT_DIR, f"{os.path.basename(image)}_boxes.txt")
                image_name = os.path.basename(image)
                full_image_path = IMAGE_PATH_FOLDER + '/' + image_name
                
                # Process with enhanced two-layer descriptions
                result = process_image_with_two_layer_descriptions(
                    image_path=full_image_path,
                    box_file_path=box_file_path,
                    label=TEXT_PROMPT,
                    output_dir_describe=OUTPUT_DIR_DESCRIBE
                )
                
                if result:
                    print(f"  ✓ Successfully processed {image_name}")
                else:
                    print(f"  ✗ Skipped {image_name} (no valid bounding box)")
            
            print(f"\n📋 Completed processing all images for {label}")
            
            # Create enhanced summaries
            print(f"\n📝 Creating enhanced summaries for {label}...")
            summaries = create_enhanced_summary(label, OUTPUT_DIR_DESCRIBE)
            print(f"✅ Generated {len(summaries)} summary types for {label}")
            
        print(f"\n🎯 Two-layer description processing completed for '{label}'!")
        print(f"📁 Results saved in: {OUTPUT_DIR_DESCRIBE}")
        print(f"📄 Files generated:")
        print(f"  • {label}_general_descriptions.txt - General descriptions")
        print(f"  • {label}_detailed_descriptions.txt - Detailed object-level descriptions") 
        print(f"  • {label}_multiplicity.txt - Multiple object detection results")
        print(f"  • {label}_general_summary.txt - General summary")
        print(f"  • {label}_detailed_summary.txt - Detailed summary")
        print(f"  • {label}_combined_summary.txt - Combined summary")
        print("─" * 60)
