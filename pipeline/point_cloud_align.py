import open3d as o3d
import numpy as np
import argparse
from sklearn.decomposition import PCA
from scipy.spatial import ConvexHull

def save_transformation_parameters(output_file, floor_z, best_angle, R_floor):
    """
    Save the transformation parameters to a .txt file for future reference.
    """
    with open(output_file, 'w') as file:
        file.write(f"floor_z: {floor_z}\n")
        file.write(f"best_angle: {best_angle}\n")
        file.write(f"R_floor: {R_floor.tolist()}\n")
    print(f"Transformation parameters saved to: {output_file}")

def load_point_cloud_basic(pcd_path):
    # Read the point cloud.
    pcd = o3d.io.read_point_cloud(pcd_path)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) * 255.0  # if colors are in [0,1], convert to [0,255]
    return pcd, points, colors

def segment_floor_plane(pcd, distance_threshold=0.01, ransac_n=3, num_iterations=1000):
    """
    Segment the dominant plane (assumed to be the floor) from the point cloud using RANSAC.
    Returns the plane model (a, b, c, d) and the inlier indices.
    """
    plane_model, inliers = pcd.segment_plane(distance_threshold=distance_threshold,
                                               ransac_n=ransac_n,
                                               num_iterations=num_iterations)
    return plane_model, inliers

def compute_rotation_matrix_from_normals(detected_normal, target_normal=np.array([0, 0, 1])):
    """
    Compute a rotation matrix to align the detected normal with the target normal.
    For indoor scenes, target_normal should be [0, 0, 1] (pointing upward).
    """
    detected_normal = detected_normal / np.linalg.norm(detected_normal)
    target_normal = target_normal / np.linalg.norm(target_normal)
    
    rotation_axis = np.cross(detected_normal, target_normal)
    axis_norm = np.linalg.norm(rotation_axis)
    
    # If the normals are nearly aligned, return identity (no rotation needed)
    if axis_norm < 1e-6:
        return np.eye(3)
    
    rotation_axis = rotation_axis / axis_norm
    angle = np.arccos(np.clip(np.dot(detected_normal, target_normal), -1.0, 1.0))
    
    # Rodrigues' rotation formula
    K = np.array([[0, -rotation_axis[2], rotation_axis[1]],
                  [rotation_axis[2], 0, -rotation_axis[0]],
                  [-rotation_axis[1], rotation_axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    return R

def align_horizontal_axis(pcd, floor_inliers):
    """
    Rotate the point cloud around the z-axis so that the longest edge
    of the detected floor (computed from its 2D convex hull) aligns with the x-axis.
    This approach is useful when the floor is a large square and you want its largest side as the x-axis.
    """
    points = np.asarray(pcd.points)
    floor_points = points[floor_inliers]
    
    # Project the floor points to the x-y plane.
    floor_xy = floor_points[:, :2]
    
    # Compute the convex hull of the floor points.
    hull = ConvexHull(floor_xy)
    hull_points = floor_xy[hull.vertices]
    
    # Identify the longest edge of the convex hull.
    max_length = 0
    best_angle = 0
    num_points = len(hull_points)
    for i in range(num_points):
        p1 = hull_points[i]
        p2 = hull_points[(i + 1) % num_points]  # Wrap-around to the first point.
        edge = p2 - p1
        length = np.linalg.norm(edge)
        if length > max_length:
            max_length = length
            best_angle = np.arctan2(edge[1], edge[0])
    
    print(f"Longest edge angle (radians): {best_angle:.4f}")
    
    # Compute the rotation matrix to align this edge with the x-axis.
    # Rotate by the negative of the computed angle.
    cos_angle = np.cos(-best_angle)
    sin_angle = np.sin(-best_angle)
    R_z = np.array([[cos_angle, -sin_angle, 0],
                    [sin_angle,  cos_angle, 0],
                    [0,          0,         1]])
    
    pcd.rotate(R_z, center=(0, 0, 0))
    print("Rotated point cloud around z-axis to align the longest floor edge with the x-axis.")
    
    return pcd, best_angle

def align_point_cloud(input_file, output_file, output_dir, align_horizontal=True):
    # Load the point cloud.
    pcd = o3d.io.read_point_cloud(input_file)
    print(f"Loaded point cloud with {len(pcd.points)} points.")
    
    # Check if point cloud has enough points for processing
    if len(pcd.points) < 10:
        print(f"Warning: Point cloud has too few points ({len(pcd.points)}). Creating identity transformation.")
        # Create identity transformation for camera-only mode
        file = f"{output_dir}/floor_plane_model.txt"
        with open(file, 'w') as f:
            f.write(f"floor_plane_model: 0.0 0.0 1.0 0.0\n")
        print(f"Identity floor plane model saved to: {file}")
        
        # Create a minimal aligned PLY (just copy the input or create empty)
        if len(pcd.points) > 0:
            o3d.io.write_point_cloud(output_file, pcd)
        else:
            # Create minimal point cloud for compatibility
            minimal_pcd = o3d.geometry.PointCloud()
            minimal_pcd.points = o3d.utility.Vector3dVector([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
            minimal_pcd.colors = o3d.utility.Vector3dVector([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
            o3d.io.write_point_cloud(output_file, minimal_pcd)
        print(f"Minimal aligned point cloud saved to: {output_file}")
        return

    # Segment the floor plane.
    try:
        plane_model, inliers = segment_floor_plane(pcd)
    except Exception as e:
        print(f"Warning: Floor plane segmentation failed: {e}. Using identity transformation.")
        # Use identity transformation
        file = f"{output_dir}/floor_plane_model.txt"
        with open(file, 'w') as f:
            f.write(f"floor_plane_model: 0.0 0.0 1.0 0.0\n")
        print(f"Identity floor plane model saved to: {file}")
        o3d.io.write_point_cloud(output_file, pcd)
        return
    a, b, c, d = plane_model
    print(f"Detected floor plane: {a:.4f}x + {b:.4f}y + {c:.4f}z + {d:.4f} = 0")

    # save this function to anpother file
    file = f"{output_dir}/floor_plane_model.txt"
    with open(file, 'w') as f:
        f.write(f"floor_plane_model: {a:.4f} {b:.4f} {c:.4f} {d:.4f}\n")
    print(f"Floor plane model saved to: {file}")

    # Compute the rotation to align the floor normal with the upward direction [0, 0, 1].
    detected_normal = np.array([a, b, c])
    R_floor = compute_rotation_matrix_from_normals(detected_normal)
    pcd.rotate(R_floor, center=(0, 0, 0))
    print("Applied rotation to align the floor normal with [0, 0, 1].")

    # Optionally, align the horizontal (x-y) axes using the largest edge of the floor.
    if align_horizontal:
        pcd, best_angle = align_horizontal_axis(pcd, inliers)

    # After rotation, update the points and compute the vertical offset.
    points = np.asarray(pcd.points)
    floor_points = points[inliers]
    # Use the median of floor inlier z-values as a robust estimate.
    floor_z = np.median(floor_points[:, 2])
    print(f"Median floor z value after rotation: {floor_z:.4f}")

    # Check overall z distribution.
    overall_points = np.asarray(pcd.points)
    overall_median_z = np.median(overall_points[:, 2])
    print(f"Overall median z value: {overall_median_z:.4f}")

    # If the detected plane is in the upper half (likely the ceiling), flip the room upside down.
    if floor_z > overall_median_z:
        angle = np.radians(180)
        R_x = np.array([[1, 0, 0],
                        [0, np.cos(angle), -np.sin(angle)],
                        [0, np.sin(angle),  np.cos(angle)]])
        pcd.rotate(R_x, center=(0, 0, 0))
        print("Rotated point cloud 180 degrees around x-axis to flip the room upside down.")
        # After flipping, re-compute the floor z-value from the same inliers.
        points = np.asarray(pcd.points)
        floor_points = points[inliers]
        floor_z = np.median(floor_points[:, 2])
        print(f"New median floor z value after flipping: {floor_z:.4f}")


    # Translate so that the floor is at z = 0.
    translation = np.array([0, 0, -floor_z])
    pcd.translate(translation)
    print("Translated point cloud so that the floor is at z = 0.")

    # Save the aligned point cloud to the temporary file.
    o3d.io.write_point_cloud(output_file, pcd)
    print(f"Aligned point cloud saved to: {output_file}")

    params_file = f"{output_dir}/transformation_parameters.txt"
    save_transformation_parameters(params_file, floor_z, best_angle, R_floor)
    
    return output_file

def scale_point_cloud(input_file, output_file, output_dir, estimated_height=2.5):
    # Load the point cloud.
    point_cloud, points, colors = load_point_cloud_basic(input_file)

    # Compute current height from the z-axis.
    min_z = np.min(points[:, 2])
    max_z = np.max(points[:, 2])
    height = max_z - min_z
    print(f"Current scene height: {height:.4f} units.")
    
    # Compute the scaling factor so that the height becomes the estimated height (in meters).
    scale = estimated_height / height
    print(f"Scaling factor: {scale:.4f}")
    import os as _os2
    with open(_os2.path.join(output_dir, "transformation_parameters.txt"), "a") as _f:
        _f.write(f"scale: {scale}\n")
    
    # Apply the scale to the point coordinates.
    points = points * scale
    
    # Reconstruct the point cloud with scaled points and normalized colors (assuming colors are in [0,255]).
    scaled_pc = o3d.geometry.PointCloud()
    scaled_pc.points = o3d.utility.Vector3dVector(points)
    scaled_pc.colors = o3d.utility.Vector3dVector(colors.astype(np.float32) / 255.0)
    
    # Save the scaled point cloud.
    o3d.io.write_point_cloud(output_file, scaled_pc)
    print(f"Scaled point cloud saved to: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Align an indoor room point cloud so that: " +
                    "\n- The floor is horizontal (z axis up), " +
                    "\n- The floor is at z = 0, and " +
                    "\n- (Optionally) the room's largest floor side aligns with the x-axis, " +
                    "\nthen scale the point cloud to a metric height."
    )
    parser.add_argument("input_file", type=str, help="Path to the input point cloud file (e.g., .ply)")
    parser.add_argument("output_file", type=str, help="Path to save the final (aligned and scaled) point cloud (e.g., .ply)")
    parser.add_argument("output_dir", type=str, help="Path to save the transformation parameters (e.g., .txt)")
    parser.add_argument("--no_horizontal", action="store_true",
                        help="Disable horizontal alignment (alignment of the floor's largest side with the x-axis).")
    parser.add_argument("--estimated_height", type=float, default=2.5,
                        help="Estimated real-world height of the scene (default: 2.5 meters)")
    args = parser.parse_args()

    # First, align the point cloud.
    import os as _os
    temp_aligned_file = _os.path.join(args.output_dir, "temp_aligned.ply")
    align_point_cloud(args.input_file, temp_aligned_file, args.output_dir, align_horizontal=not args.no_horizontal)
    
    # Then, scale the already aligned point cloud.
    scale_point_cloud(temp_aligned_file, args.output_file, args.output_dir, args.estimated_height)
