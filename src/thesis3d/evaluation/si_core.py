"""SPD adapter for the published Stability Index (Wang et al., ECCV 2024).

Five numerical functions are compiled unchanged from a hash-verified upstream
file. Only the OpenPCDet CUDA IoU backend is replaced by the installed MMCV op.
Only the selected numerical functions are loaded; no upstream training framework is imported.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

COMMIT = "be6460dc212c8c7a87e4f7869f51bbf780f3f015"
SOURCE_SHA256 = "17620515ed699cc18df7b8fddd5e17d4248579fae19574d56ce7015c9d94f75d"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
UPSTREAM = Path(__file__).with_name("_upstream")
FUNCTIONS = (
    "align_det_and_gt_by_hungarian", "align_bias_into_horizon",
    "get_localization_variations", "get_extent_variations", "get_heading_variations",
)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def iou3d(first, second, aligned=False):
    """OpenPCDet-format geometric centres, XYZ sizes, counterclockwise yaw.

    OpenPCDet yaw uses the Cartesian XY rotation matrix [[cos,-sin],[sin,cos]].
    MMCV describes directions in an image-coordinate plane: with its explicit
    clockwise=False mode, negate Cartesian yaw to preserve actual corners.
    Aligned evaluation is O(N), not O(N squared).
    """
    import torch
    from mmcv.ops import box_iou_rotated

    if aligned and len(first) != len(second):
        raise ValueError("Aligned IoU requires equal lengths")
    shape = (len(first), 1) if aligned else (len(first), len(second))
    if not len(first) or not len(second):
        return first.new_zeros(shape)
    first_bev = first[:, [0, 1, 3, 4, 6]].clone()
    second_bev = second[:, [0, 1, 3, 4, 6]].clone()
    first_bev[:, 4] *= -1
    second_bev[:, 4] *= -1
    bev = box_iou_rotated(first_bev.contiguous(), second_bev.contiguous(),
                          aligned=aligned, clockwise=False)
    area_a = first[:, 3] * first[:, 4]
    area_b = second[:, 3] * second[:, 4]
    volume_a = area_a * first[:, 5]
    volume_b = area_b * second[:, 5]
    bottom_a, top_a = first[:, 2] - first[:, 5] / 2, first[:, 2] + first[:, 5] / 2
    bottom_b, top_b = second[:, 2] - second[:, 5] / 2, second[:, 2] + second[:, 5] / 2
    if not aligned:
        area_a, volume_a = area_a[:, None], volume_a[:, None]
        bottom_a, top_a = bottom_a[:, None], top_a[:, None]
    area = bev * (area_a + area_b) / (1 + bev)
    height = (torch.minimum(top_a, top_b) - torch.maximum(bottom_a, bottom_b)).clamp(min=0)
    intersection = area * height
    result = intersection / (volume_a + volume_b - intersection).clamp(min=1e-6)
    return result.reshape(-1, 1) if aligned else result


def load_official():
    import torch
    from scipy.optimize import linear_sum_assignment

    if not torch.cuda.is_available():
        raise RuntimeError("SI requires the existing CUDA environment; no evaluation started")
    source = UPSTREAM / "waymo_stability_index.py"
    for path, expected in ((source, SOURCE_SHA256), (Path(__file__).resolve().parents[3] / "LICENSES/StabilityIndex-LICENSE", LICENSE_SHA256)):
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing/modified pinned upstream file: {path}")
    parsed = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    nodes = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS]
    if {n.name for n in nodes} != set(FUNCTIONS):
        raise ValueError("Unexpected upstream function definitions")
    namespace = {"torch": torch, "np": np, "MAX_IOU_BATCH": 100000,
                 "linear_sum_assignment": linear_sum_assignment,
                 "boxes_iou3d_gpu": iou3d,
                 "boxes_aligned_iou3d_gpu": lambda a, b: iou3d(a, b, aligned=True)}
    # Unchanged upstream AST nodes; no imports of its training framework.
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in FUNCTIONS})


def centre_boxes(native, kind, lidar2cam, common_from_lidar):
    """Transform GEOMETRIC centres, not bottom centres, to the shared frame."""
    from thesis3d.tracking.coordinates import native_to_common

    boxes = np.asarray(native, dtype=np.float64).reshape(-1, 7).copy()
    if kind == "CameraInstance3DBoxes":
        boxes[:, 1] -= boxes[:, 4] / 2  # camera Y down, height at index 4
    elif kind == "LiDARInstance3DBoxes":
        boxes[:, 2] += boxes[:, 5] / 2  # LiDAR Z up
    else:
        raise TypeError(kind)
    result = native_to_common(boxes, kind, lidar2cam, common_from_lidar)
    if not np.isfinite(result).all() or np.any(result[:, 3:6] <= 0):
        raise ValueError("Non-finite boxes or non-positive dimensions")
    return result


def segment_key(sample):
    return tuple(str(sample[k]) for k in ("sequence_id", "camera_key", "segment_id"))


def adjacent_pairs(infos):
    """Every consecutive processed frame in the same segment, never across gaps."""
    pairs, seen, last_key, last_stamp = [], set(), None, None
    for index, sample in enumerate(infos):
        if int(sample["sample_idx"]) != index:
            raise ValueError("Non-contiguous sample_idx")
        key, stamp = segment_key(sample), int(sample["timestamp_us"])
        if key != last_key:
            if key in seen:
                raise ValueError("Previously closed segment reappeared")
            seen.add(key)
            last_stamp = None
        if last_stamp is not None:
            dt = (stamp - last_stamp) / 1e6
            if not 0 < dt <= .500001:
                raise ValueError("Timestamp discontinuity inside a declared segment")
            pairs.append((index - 1, index))
        last_key, last_stamp = key, stamp
    return pairs


def gt_frame(sample, class_names):
    """All source GT of supported classes with unambiguous temporal identities.

    SPD has no Waymo LiDAR point-count eligibility information here. We do not
    invent it or apply Waymo difficulty levels. No AP-moderate/image-size filter.
    """
    supported = {"Pedestrian": 0, "Cyclist": 1, "Car": 2}
    reverse = {supported[name]: name for name in class_names}
    objects = [o for o in sample["instances"] if o["bbox_label"] in reverse and
               bool(o.get("valid_for_temporal_gt_analysis", False)) and str(o.get("track_id", ""))]
    identities = [(reverse[o["bbox_label"]], str(o["track_id"])) for o in objects]
    if len(set(identities)) != len(identities):
        raise ValueError("Ambiguous class/GT identity remained in SI population")
    boxes = centre_boxes([o["bbox_3d"] for o in objects], "CameraInstance3DBoxes",
                         np.asarray(sample["images"]["CAM2"]["lidar2cam"]),
                         np.asarray(sample["local_world_from_lidar"]))
    return {"identities": identities, "boxes": boxes,
            "names": np.array([key[0] for key in identities], dtype=str)}


def prediction_frame(item, sample, model):
    for key in ("sample_idx", "frame_id", "sequence_id", "camera_key", "segment_id", "timestamp_us"):
        if str(item[key]) != str(sample[key]):
            raise ValueError(f"Prediction/GT metadata mismatch: {model}/{key}")
    pred = item["pred_instances_3d"]
    native = pred["bboxes_3d"]
    boxes = centre_boxes(native.tensor.detach().cpu().numpy(), type(native).__name__,
                         np.asarray(sample["images"]["CAM2"]["lidar2cam"]),
                         np.asarray(sample["local_world_from_lidar"]))
    scores = pred["scores_3d"].detach().cpu().numpy().astype(float)
    labels = pred["labels_3d"].detach().cpu().numpy()
    names = np.array(["Pedestrian", "Cyclist", "Car"] if model == "smoke" else ["Car"])
    if len(scores) != len(boxes) or len(labels) != len(boxes):
        raise ValueError("Prediction array lengths differ")
    if np.any(labels < 0) or np.any(labels >= len(names)):
        raise ValueError("Unknown class label")
    if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1 + 1e-6):
        raise ValueError("Scores outside [0,1]")
    # Keep the saved outputs, without a new threshold, range gate or 2D matching.
    return {"boxes": boxes, "scores": scores, "names": names[labels]}


def evaluate_pair(upstream, previous_gt, current_gt, previous_pred, current_pred, class_names):
    current_map = {key: i for i, key in enumerate(current_gt["identities"])}
    keys = [key for key in previous_gt["identities"] if key in current_map]
    previous_map = {key: i for i, key in enumerate(previous_gt["identities"])}
    if not keys:
        return None
    pg = previous_gt["boxes"][[previous_map[key] for key in keys]]
    cg = current_gt["boxes"][[current_map[key] for key in keys]]
    names = np.array([key[0] for key in keys])
    pd, ps = upstream.align_det_and_gt_by_hungarian(
        previous_pred["boxes"], previous_pred["scores"], previous_pred["names"], pg, names, class_names)
    cd, cs = upstream.align_det_and_gt_by_hungarian(
        current_pred["boxes"], current_pred["scores"], current_pred["names"], cg, names, class_names)
    return {"keys": keys, "previous_gt": pg, "current_gt": cg,
            "previous_det": pd, "current_det": cd,
            "previous_score": ps, "current_score": cs, "names": names}


def confidence_component(current_scores, previous_scores):
    """Paper Eq.(3) clipping + pinned Waymo code's 1e-5 numerical guard.

    Quantiles are pooled over eligible CURRENT scores within one model/variant,
    including zero-score placeholders; same population as the upstream evaluator.
    """
    span = float(np.quantile(current_scores, .99) - np.quantile(current_scores, .01))
    raw = 1 - np.abs(current_scores - previous_scores) / (span + 1e-5)
    return np.maximum(0., raw), raw, span


def components(upstream, paired):
    current, previous = paired["current_gt"], paired["previous_gt"]
    pivot = np.zeros_like(current)
    pivot[:, 3:6] = np.sqrt(current[:, 3:6] * previous[:, 3:6])
    cb = upstream.align_bias_into_horizon(paired["current_det"], current)
    pb = upstream.align_bias_into_horizon(paired["previous_det"], previous)
    confidence, raw, span = confidence_component(paired["current_score"], paired["previous_score"])
    location = upstream.get_localization_variations(cb, pb, pivot)
    extent = upstream.get_extent_variations(cb, pb, pivot)
    heading = upstream.get_heading_variations(cb, pb, pivot)
    geometry = (location + extent + heading) / 3
    return {"SI": confidence * geometry, "confidence": confidence,
            "localization": location, "extent": extent, "heading": heading,
            "SI_upstream_unclipped": raw * geometry,
            "confidence_upstream_unclipped": raw}, span
