"""Map the SpatialLM layout boxes from the aligned frame back to the VGGT frame.

The object stage associates layout boxes with the sparse per-frame points,
which live in the pre-alignment reconstruction frame, so the boxes are
rotated back with the floor-plane model recorded by point_cloud_align.py.
Only Bbox entities are written; the metric `<scene>_images_layout.txt` stays
the file every downstream consumer reads.
"""
import argparse
import numpy as np
import re
from scipy.spatial.transform import Rotation as R


def load_transformation_parameters(params_file):
    """
    Load the floor-plane model from the params file as [a,b,c,d]
    """
    params = {}
    with open(params_file, 'r') as f:
        for line in f:
            if line.startswith("floor_plane_model:"):
                # format: floor_plane_model: a b c d
                vals = [float(v) for v in line.split(':',1)[1].split()]
                params['plane_model'] = vals
    return params


def compute_plane_inverse_transform(plane_model):
    """
    Given plane coefficients [a,b,c,d] for ax+by+cz+d=0,
    compute rotation matrix and translation to map points
    from aligned (z-up) back to original.
    Returns R_inv (3x3), dist (float), n_hat (3,).
    """
    a, b, c, d = plane_model
    n = np.array([a, b, c])
    norm_n = np.linalg.norm(n)
    n_hat = n / norm_n
    # signed distance from origin to plane
    dist = -d / norm_n
    # rotation: map z-axis to n_hat
    z_axis = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z_axis, n_hat)
    if np.linalg.norm(axis) < 1e-6:
        R_inv = np.eye(3)
    else:
        axis /= np.linalg.norm(axis)
        angle = np.arccos(np.dot(z_axis, n_hat))
        R_inv = R.from_rotvec(axis * angle).as_matrix()
    return R_inv, dist, n_hat


def apply_inverse_transformations_to_txt(input_txt, output_txt, R_inv, dist, n_hat):
    """
    Read each entity line, recover only Bbox positions (class_name, x,y,z,angle_z,scales),
    apply inverse transform: p' = R_inv @ p + n_hat * dist.
    Other entities are ignored.
    """
    transformed_lines = []
    with open(input_txt, 'r') as fin:
        for line in fin:
            parts = line.split('=')
            if len(parts) != 2:
                continue
            object_name, coords = parts[0], parts[1].strip()
            if 'Bbox' not in coords:
                continue
            # extract values inside parentheses
            args = re.findall(r"\((.*?)\)", coords)[0].split(',')
            class_name = args[0]
            vals = [float(v) for v in args[1:]]
            # unpack
            px, py, pz, angle_z, sx, sy, sz = vals
            # inverse transform
            p = np.array([px, py, pz])
            p_rec = R_inv.dot(p) + n_hat * dist
            # format back
            line_out = (f"{object_name}=Bbox({class_name},"
                        f"{p_rec[0]:.6f},{p_rec[1]:.6f},{p_rec[2]:.6f},"
                        f"{angle_z:.6f},{sx:.6f},{sy:.6f},{sz:.6f})\n")
            transformed_lines.append(line_out)
    with open(output_txt, 'w') as fout:
        fout.writelines(transformed_lines)
    print(f"Recovered Bbox positions written to: {output_txt}")


def inverse_align_point_cloud(input_txt, output_txt, params_file):
    # load new plane-based params
    params = load_transformation_parameters(params_file)
    plane_model = params['plane_model']
    R_inv, dist, n_hat = compute_plane_inverse_transform(plane_model)
    apply_inverse_transformations_to_txt(input_txt, output_txt, R_inv, dist, n_hat)


def main():
    parser = argparse.ArgumentParser(description="Recover original Bbox positions using floor_plane_model")
    parser.add_argument("--input_txt", required=True)
    parser.add_argument("--output_txt", required=True)
    parser.add_argument("--params_file", required=True)
    args = parser.parse_args()
    inverse_align_point_cloud(args.input_txt, args.output_txt, args.params_file)

if __name__ == "__main__":
    main()
