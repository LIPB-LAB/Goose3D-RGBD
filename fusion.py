"""RGB-D backprojection and cloud filtering."""
import cv2
from PIL import Image
import open3d as o3d
import numpy as np
def scaled_rgb_intrinsics(intr, depth_size):
    depth_w, depth_h = depth_size
    rgb_w = float(intr["width"])
    rgb_h = float(intr["height"])
    sx = depth_w / rgb_w
    sy = depth_h / rgb_h
    return np.array(
        [
            [intr["fx"] * sx, 0.0, intr["cx"] * sx],
            [0.0, intr["fy"] * sy, intr["cy"] * sy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def make_point_cloud(rgb, depth, K, depth_scale, depth_trunc, stride):
    h, w = depth.shape
    rgb_h, rgb_w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[0:h:stride, 0:w:stride].astype(np.float64) * depth_scale
    valid = (z > 0) & (z < depth_trunc)
    if not np.any(valid):
        return o3d.geometry.PointCloud()

    u = xx[valid].astype(np.float64)
    v = yy[valid].astype(np.float64)
    z = z[valid]
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    points = np.column_stack([x, y, z])

    rgb_x = np.clip(np.round(u * rgb_w / w).astype(np.int32), 0, rgb_w - 1)
    rgb_y = np.clip(np.round(v * rgb_h / h).astype(np.int32), 0, rgb_h - 1)
    colors = rgb[rgb_y, rgb_x].astype(np.float64) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def clean_cloud(pcd, voxel_size, nb_neighbors, std_ratio):
    if len(pcd.points) == 0:
        return pcd
    if voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size)
    if len(pcd.points) >= nb_neighbors:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    return pcd


def estimate_normals(pcd, voxel_size):
    if len(pcd.points) == 0:
        return pcd
    radius = max(voxel_size * 3.0, 0.01)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    return pcd


def invert_transform(T):
    return np.linalg.inv(np.asarray(T, dtype=np.float64))


def merge_clouds(clouds):
    merged = o3d.geometry.PointCloud()
    for pcd in clouds:
        merged += pcd
    return merged


def resize_rgb_to_depth(rgb, depth_shape):
    depth_h, depth_w = depth_shape
    return np.asarray(Image.fromarray(rgb).resize((depth_w, depth_h), Image.Resampling.BILINEAR))


