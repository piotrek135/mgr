"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations



import numpy as np

from scipy.optimize import linear_sum_assignment

def wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi

def axis_error(angle):
    """Signed difference of unoriented box axes, in [-pi/2, pi/2)."""
    return (np.asarray(angle) + np.pi / 2) % np.pi - np.pi / 2

def transform_points(points, matrix):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return points @ np.asarray(matrix)[:3, :3].T + np.asarray(matrix)[:3, 3]

def native_to_common(boxes, kind, lidar2cam, common_from_lidar):
    """Convert native boxes without treating a camera yaw as a LiDAR yaw."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    result = boxes.copy()
    if kind == "CameraInstance3DBoxes":
        lidar_from_camera = np.linalg.inv(lidar2cam)
        result[:, :3] = transform_points(boxes[:, :3], lidar_from_camera)
        result[:, 3:6] = boxes[:, [3, 5, 4]]
        heading = np.column_stack((np.cos(boxes[:, 6]), np.zeros(len(boxes)),
                                   -np.sin(boxes[:, 6]))) @ lidar_from_camera[:3, :3].T
        result[:, 6] = np.arctan2(heading[:, 1], heading[:, 0])
    elif kind != "LiDARInstance3DBoxes":
        raise TypeError(f"Unsupported box convention: {kind}")
    result[:, :3] = transform_points(result[:, :3], common_from_lidar)
    heading = np.column_stack((np.cos(result[:, 6]), np.sin(result[:, 6]),
                               np.zeros(len(boxes)))) @ common_from_lidar[:3, :3].T
    result[:, 6] = np.arctan2(heading[:, 1], heading[:, 0])
    return result

def common_to_native(boxes, kind, lidar2cam, common_from_lidar):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    result = boxes.copy()
    result[:, :3] = transform_points(boxes[:, :3], np.linalg.inv(common_from_lidar))
    # Solve the projected XY rotation: a full 3-D inverse applied to a heading
    # forced to z=0 would introduce a yaw bias when the frames have slight tilt.
    heading_xy = np.column_stack((np.cos(boxes[:, 6]), np.sin(boxes[:, 6])))
    lidar_heading = np.linalg.solve(common_from_lidar[:2, :2], heading_xy.T).T
    result[:, 6] = np.arctan2(lidar_heading[:, 1], lidar_heading[:, 0])
    if kind == "CameraInstance3DBoxes":
        result[:, :3] = transform_points(result[:, :3], lidar2cam)
        result[:, 3:6] = boxes[:, [3, 5, 4]]
        heading = np.column_stack((np.cos(result[:, 6]), np.sin(result[:, 6]),
                                   np.zeros(len(boxes)))) @ lidar2cam[:3, :3].T
        result[:, 6] = np.arctan2(-heading[:, 2], heading[:, 0])
    elif kind != "LiDARInstance3DBoxes":
        raise TypeError(kind)
    return result

def gated_assignment(cost, allowed):
    """Maximise number of admissible pairs, then minimise their total cost."""
    cost = np.asarray(cost, dtype=np.float64)
    allowed = np.asarray(allowed, dtype=bool)
    if cost.size == 0:
        return []
    if not np.isfinite(cost).all() or cost.shape != allowed.shape:
        raise ValueError("Invalid assignment matrix")
    # Larger than any possible sum of normalised valid costs.
    forbidden = (min(cost.shape) + 1) * (float(cost.max()) + 1)
    rows, cols = linear_sum_assignment(np.where(allowed, cost, forbidden))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if allowed[i, j]]
