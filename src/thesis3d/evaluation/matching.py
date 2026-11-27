"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations

import numpy as np
from thesis3d.tracking.coordinates import native_to_common

def box_iou(first, second):
    first, second = np.asarray(first).reshape(-1, 4), np.asarray(second).reshape(-1, 4)
    intersection = np.maximum(0., np.minimum(first[:, None, 2:], second[None, :, 2:]) -
                              np.maximum(first[:, None, :2], second[None, :, :2])).prod(axis=2)
    areas_a = np.maximum(0., first[:, 2:] - first[:, :2]).prod(axis=1)
    areas_b = np.maximum(0., second[:, 2:] - second[:, :2]).prod(axis=1)
    union = areas_a[:, None] + areas_b[None] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)

def project_predictions(item, sample):
    """Original image coordinates, clipping to image; reject horizon-crossing boxes."""
    boxes = item["pred_instances_3d"]["bboxes_3d"]
    corners = boxes.corners.detach().cpu().numpy().astype(float)
    camera = sample["images"]["CAM2"]
    P = np.asarray(camera["cam2img"], dtype=float)
    if type(boxes).__name__ == "LiDARInstance3DBoxes":
        P = P @ np.asarray(camera["lidar2cam"], dtype=float)
    elif type(boxes).__name__ != "CameraInstance3DBoxes":
        raise TypeError(type(boxes))
    values = corners @ P[:3, :3].T + P[:3, 3]
    valid = (np.isfinite(values).all(axis=(1, 2)) & (values[:, :, 2] > 1e-5).all(axis=1))
    xy = values[:, :, :2] / np.where(np.abs(values[:, :, 2:]) > 1e-5, values[:, :, 2:], np.nan)
    rectangles = np.concatenate((xy.min(axis=1), xy.max(axis=1)), axis=1)
    rectangles[:, [0, 2]] = np.clip(rectangles[:, [0, 2]], 0, camera["width"])
    rectangles[:, [1, 3]] = np.clip(rectangles[:, [1, 3]], 0, camera["height"])
    valid &= ((rectangles[:, 2:] - rectangles[:, :2]) > 0).all(axis=1)
    return rectangles, valid

def canonical(item, sample):
    boxes = item["pred_instances_3d"]["bboxes_3d"]
    return native_to_common(boxes.tensor.detach().cpu().numpy(), type(boxes).__name__,
                            np.asarray(sample["images"]["CAM2"]["lidar2cam"], dtype=float),
                            np.asarray(sample["local_world_from_lidar"], dtype=float))

