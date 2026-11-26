#!/usr/bin/env python3
"""Convert a COLMAP sparse model from .bin to the .txt files the memory reads.

The object stage and the memory loader read ``sparse/images.txt`` and
``sparse/points3D.txt`` (one line per 3D point, with the track as trailing
``IMAGE_ID POINT2D_IDX`` pairs), so every build runs this once after geometry.

Usage: convert_txt.py --sparse_folder <scene>/sparse
"""
import argparse
import os

from colmap_io import read_cameras_binary, read_images_binary, read_points3D_binary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert COLMAP sparse .bin files into .txt")
    parser.add_argument(
        "--sparse_folder", required=True,
        help="COLMAP 'sparse' folder (contains images.bin, cameras.bin, points3D.bin)")
    return parser.parse_args()


def mean_observations(images):
    return sum(len(img.point3D_ids) for _, img in images.items()) / len(images)


def convert_images_to_txt(images, output_file):
    header = (
        "# Image list with two lines of data per image:\n"
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
        "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
        "# Number of images: {}, mean observations per image: {}\n".format(
            len(images), mean_observations(images)))
    with open(output_file, "w") as fid:
        fid.write(header)
        for _, img in images.items():
            image_header = [img.id, *img.qvec, *img.tvec, img.camera_id, img.name]
            fid.write(" ".join(map(str, image_header)) + "\n")
            for idx, point3D_id in enumerate(img.point3D_ids):
                fid.write(f"{img.xys[idx][0]} {img.xys[idx][1]} {point3D_id}\n")


def convert_cameras_to_txt(cameras, output_file):
    header = (
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        "# Number of cameras: {}\n".format(len(cameras)))
    with open(output_file, "w") as fid:
        fid.write(header)
        for camera_id, camera in cameras.items():
            camera_params = " ".join(map(str, camera.params))
            fid.write("{} {} {} {} {}\n".format(
                camera_id, camera.model, camera.width, camera.height, camera_params))


def calculate_mean_track_length(points3D):
    if len(points3D) == 0:
        return 0.0
    return sum(len(point.image_ids) for point in points3D.values()) / len(points3D)


def convert_points_to_txt(points3D, output_file):
    header = (
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        "# Number of points: {}, mean track length: {}\n".format(
            len(points3D), calculate_mean_track_length(points3D)))
    with open(output_file, "w") as fid:
        fid.write(header)
        for _, pt in points3D.items():
            point_header = [pt.id, *pt.xyz, *pt.rgb, pt.error]
            fid.write(" ".join(map(str, point_header)) + " ")
            track_strings = []
            for image_id, point2D in zip(pt.image_ids, pt.point2D_idxs):
                track_strings.append(" ".join(map(str, [image_id, point2D])))
            fid.write(" ".join(track_strings) + "\n")


def main():
    sparse_folder = parse_args().sparse_folder
    images = read_images_binary(os.path.join(sparse_folder, "images.bin"))
    cameras = read_cameras_binary(os.path.join(sparse_folder, "cameras.bin"))
    points3D = read_points3D_binary(os.path.join(sparse_folder, "points3D.bin"))

    convert_images_to_txt(images, os.path.join(sparse_folder, "images.txt"))
    convert_cameras_to_txt(cameras, os.path.join(sparse_folder, "cameras.txt"))
    convert_points_to_txt(points3D, os.path.join(sparse_folder, "points3D.txt"))


if __name__ == "__main__":
    main()
