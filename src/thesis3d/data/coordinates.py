"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations





import math


from pathlib import Path

import numpy as np

LEVEL_ROTATION = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])

def source_path(root, relative):
    """Resolve metadata paths without allowing them to escape the dataset."""
    root = Path(root).resolve()
    candidate = (root / relative).resolve()
    if root not in candidate.parents:
        raise ValueError(f"Dataset path escapes its root: {relative}")
    return candidate

def camera_key(record):
    return "|".join(str(record.get(k, "")) for k in
                    ("intersection_loc", "camera_ip", "camera_id", "lidar_id"))

def level_calibration(intrinsic, extrinsic):
    """Preserve the exact source projection, including non-orthogonal source R.

    This is the same level-frame convention as the DAIR-I epoch_8 training data:
    tmp_verify_manual_conversion/16_make_level_camera_kitti.py::frame_transform.
    Do not replace the source R by a projected/orthogonalised matrix.
    """
    K = np.asarray(intrinsic["cam_K"], dtype=np.float64).reshape(3, 3)
    R = np.asarray(extrinsic["rotation"], dtype=np.float64).reshape(3, 3)
    t = np.asarray(extrinsic["translation"], dtype=np.float64).reshape(3)
    if not all(np.isfinite(a).all() for a in (K, R, t)):
        raise ValueError("Non-finite calibration")
    camera_from_level = R @ LEVEL_ROTATION.T
    lidar_to_level = np.eye(4)
    lidar_to_level[:3, :3] = LEVEL_ROTATION
    lidar_to_level[:3, 3] = np.linalg.solve(camera_from_level, t)
    level_to_image = np.eye(4)
    level_to_image[:3, :3] = K @ camera_from_level
    original = K @ np.column_stack((R, t))
    chain_error = float(np.max(np.abs(original - (level_to_image @ lidar_to_level)[:3])))
    return original, level_to_image, lidar_to_level, {
        "source_rotation_determinant": float(np.linalg.det(R)),
        "source_rotation_orthogonality_error": float(np.linalg.norm(R.T @ R - np.eye(3))),
        "projection_chain_error": chain_error,
    }

def world_transform(extrinsic):
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(extrinsic["rotation"], dtype=np.float64).reshape(3, 3)
    matrix[:3, 3] = np.asarray(extrinsic["translation"], dtype=np.float64).reshape(3)
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:3, :3])) < 1e-10:
        raise ValueError("Invalid virtual-LiDAR to world transform")
    return matrix

def local_world_alignment(reference_world_from_lidar, current_world_from_lidar):
    """Map this frame's virtual LiDAR to a fixed local frame of its sequence."""
    return np.linalg.solve(reference_world_from_lidar, current_world_from_lidar)

def source_corners(annotation):
    """Raw SPD locations are box centres in virtual-LiDAR coordinates."""
    dimensions = annotation["3d_dimensions"]
    length, width, height = (float(dimensions[k]) for k in ("l", "w", "h"))
    values = np.array([length, width, height])
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Invalid dimensions")
    signs = np.array([[1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1],
                      [1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1]])
    yaw = float(annotation["rotation"])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    centre = np.array([float(annotation["3d_location"][k]) for k in "xyz"])
    if not np.isfinite(centre).all() or not math.isfinite(yaw):
        raise ValueError("Invalid box location or rotation")
    return (signs * values / 2) @ R.T + centre

def annotation_to_level_box(annotation, lidar_to_level):
    """Return bottom-centred [x,y,z,l,h,w,yaw] in the level camera frame."""
    dims = annotation["3d_dimensions"]
    length, width, height = (float(dims[k]) for k in ("l", "w", "h"))
    centre = np.array([float(annotation["3d_location"][k]) for k in "xyz"])
    bottom = centre - [0., 0., height / 2]
    bottom = lidar_to_level[:3, :3] @ bottom + lidar_to_level[:3, 3]
    yaw = float(annotation["rotation"])
    direction = lidar_to_level[:3, :3] @ np.array([math.cos(yaw), math.sin(yaw), 0.])
    yaw_level = math.atan2(-direction[2], direction[0])
    return np.r_[bottom, length, height, width, yaw_level]

def level_box_corners(box):
    centre, length, height, width, yaw = box[:3], *box[3:]
    local = np.array([[length/2, 0., width/2], [length/2, 0., -width/2],
                      [-length/2, 0., -width/2], [-length/2, 0., width/2],
                      [length/2, -height, width/2], [length/2, -height, -width/2],
                      [-length/2, -height, -width/2], [-length/2, -height, width/2]])
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    return local @ rotation.T + centre

def project(projection, points):
    homogeneous = np.column_stack((points, np.ones(len(points))))
    values = homogeneous @ projection[:3, :4].T
    if np.any(np.abs(values[:, 2]) < 1e-10):
        raise ValueError("Point on the projection horizon")
    return values[:, :2] / values[:, 2, None], values[:, 2]

def assign_segments(rows, maximum_gap):
    """Do not turn gaps, camera changes or valid-range changes into observations."""
    rows = sorted(rows, key=lambda r: (r["timestamp_us"], r["frame_id"]))
    previous = None
    segment = 0
    for row in rows:
        reason = "start"
        dt = None
        if previous is not None:
            dt = (row["timestamp_us"] - previous["timestamp_us"]) / 1e6
            reason = ""
            if dt <= 0:
                reason = "nonpositive_dt"
            elif dt > maximum_gap:
                reason = "time_gap"
            elif row["camera_key"] != previous["camera_key"]:
                reason = "camera_change"
            elif (row.get("tracking_frame") != "sequence_world" and
                  row["calibration_signature"] != previous["calibration_signature"]):
                reason = "calibration_change"
            elif row["valid_range"] != previous["valid_range"]:
                reason = "valid_range_change"
            if reason:
                segment += 1
        row["segment_id"] = f"{row['sequence_id']}_{segment:03d}"
        row["segment_start_reason"] = reason
        row["delta_t_seconds"] = dt
        previous = row
    return rows

def valid_range_id(record):
    frame = int(record["frame_id"])
    ranges = record.get("valid_frames_splits", [])
    for index, interval in enumerate(ranges):
        if int(interval["start_frame_id"]) <= frame <= int(interval["end_frame_id"]):
            return str(index)
    return "unspecified" if not ranges else "outside_declared_ranges"

CLASS_MAP = {"Truck": "Car", "Van": "Car", "Bus": "Car"}
