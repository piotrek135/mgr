"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations


import json

import math

from pathlib import Path

from typing import Any, Iterable

import mmengine

import numpy as np

import pandas as pd

import torch

CLASS_NAMES = ("Pedestrian", "Cyclist", "Car")

TARGET_CLASS_IDS = (0, 1)

def _as_tensor(value: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Return a detached CPU tensor without modifying the source object."""
    if isinstance(value, torch.Tensor):
        result = value.detach().cpu()
    elif hasattr(value, "tensor"):
        result = value.tensor.detach().cpu()
    else:
        result = torch.as_tensor(value)
    return result.to(dtype=dtype) if dtype is not None else result

def _value(container: Any, name: str) -> Any:
    if isinstance(container, dict):
        return container[name]
    return getattr(container, name)

def _projection_matrix(matrix: Any) -> torch.Tensor:
    """Normalise a camera matrix to a 3x4 projection matrix."""
    matrix = _as_tensor(matrix, torch.float64)
    if matrix.shape == (3, 3):
        return torch.cat((matrix, torch.zeros((3, 1), dtype=matrix.dtype)), dim=1)
    if matrix.shape == (3, 4):
        return matrix
    if matrix.shape == (4, 4):
        return matrix[:3, :]
    raise ValueError(f"Unsupported projection matrix shape: {tuple(matrix.shape)}")

def _project_points(points: torch.Tensor, matrix: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Project Nx3 points and return image coordinates and signed depth."""
    points = _as_tensor(points, torch.float64).reshape(-1, 3)
    homogeneous = torch.cat(
        (points, torch.ones((len(points), 1), dtype=points.dtype)), dim=1
    )
    projected = homogeneous @ _projection_matrix(matrix).T
    depth = projected[:, 2]
    safe_depth = torch.where(depth.abs() > 1e-9, depth, torch.full_like(depth, math.nan))
    pixels = projected[:, :2] / safe_depth[:, None]
    return pixels, depth

def _project_boxes(boxes: Any, matrix: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Project 3D box corners and return their 2D envelopes and validity mask."""
    if len(boxes) == 0:
        return torch.empty((0, 4), dtype=torch.float64), torch.empty((0,), dtype=torch.bool)
    corners = _as_tensor(boxes.corners, torch.float64)
    pixels, depth = _project_points(corners.reshape(-1, 3), matrix)
    pixels = pixels.reshape(len(boxes), 8, 2)
    depth = depth.reshape(len(boxes), 8)
    valid = (
        torch.isfinite(pixels).all(dim=(1, 2))
        & torch.isfinite(depth).all(dim=1)
        & (depth > 1e-3).all(dim=1)
    )
    boxes_2d = torch.cat((pixels.amin(dim=1), pixels.amax(dim=1)), dim=1)
    return boxes_2d, valid

def _pairwise_iou_2d(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU for boxes represented as [x1, y1, x2, y2]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return torch.zeros((len(boxes_a), len(boxes_b)), dtype=torch.float64)
    top_left = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=2)
    area_a = (boxes_a[:, 2:] - boxes_a[:, :2]).clamp(min=0).prod(dim=1)
    area_b = (boxes_b[:, 2:] - boxes_b[:, :2]).clamp(min=0).prod(dim=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return torch.where(union > 0, intersection / union, torch.zeros_like(union))

def _greedy_matches(
    ious: torch.Tensor,
    scores: torch.Tensor,
    minimum_iou: float,
) -> list[tuple[int, int, float]]:
    """Score-ordered, one-to-one association analogous to detection matching."""
    if ious.numel() == 0:
        return []
    used_gt: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for pred_index in torch.argsort(scores, descending=True).tolist():
        row = ious[pred_index].clone()
        if used_gt:
            row[list(used_gt)] = -1
        best_iou, gt_index = torch.max(row, dim=0)
        if float(best_iou) >= minimum_iou:
            gt_value = int(gt_index)
            used_gt.add(gt_value)
            matches.append((int(pred_index), gt_value, float(best_iou)))
    return matches

def _moderate_mask(
    annotation: dict[str, Any],
    source_info: dict[str, Any] | None = None,
    category_name_by_id: dict[int, str] | None = None,
) -> torch.Tensor:
    """Select objects accepted at KITTI moderate difficulty.

    MMDetection3D normally stores a precomputed ``difficulty`` field where 0,
    1 and 2 denote easy, moderate and hard.  Moderate evaluation includes easy
    and moderate objects.  A standards-based fallback is provided for older
    info files.
    """
    labels = _as_tensor(annotation["gt_labels_3d"], torch.long)
    count = len(labels)
    if "difficulty" in annotation:
        difficulty = _as_tensor(annotation["difficulty"], torch.long)
        if len(difficulty) != count:
            raise ValueError("The difficulty array is not aligned with GT labels")
        return (difficulty >= 0) & (difficulty <= 1)

    boxes_2d = _as_tensor(annotation["gt_bboxes"], torch.float64)
    heights = boxes_2d[:, 3] - boxes_2d[:, 1]

    if {"occluded", "truncated"}.issubset(annotation):
        occluded = _as_tensor(annotation["occluded"], torch.long)
        truncated = _as_tensor(annotation["truncated"], torch.float64)
    elif source_info is not None and category_name_by_id is not None:
        # ``eval_ann_info`` saved with predictions does not necessarily retain
        # these two KITTI fields.  Recover them from the exact validation-info
        # record.  KittiDataset preserves the order of annotations but removes
        # classes outside its metainfo.  Reproduce that filtering by class
        # name; do not compare bbox coordinates because the pipeline may clip
        # or otherwise transform the copy stored in eval_ann_info.
        candidate_instances: list[dict[str, Any]] = []
        candidate_labels: list[int] = []
        for instance in source_info.get("instances", []):
            label = instance.get("bbox_label_3d", instance.get("bbox_label"))
            if label is None:
                continue
            category_name = category_name_by_id.get(int(label))
            if category_name not in CLASS_NAMES:
                continue
            if not {"occluded", "truncated"}.issubset(instance):
                raise KeyError(
                    "A validation instance lacks occluded or truncated fields"
                )
            candidate_instances.append(instance)
            candidate_labels.append(CLASS_NAMES.index(category_name))

        if len(candidate_instances) < count:
            raise ValueError(
                "Validation info contains fewer target-class annotations than "
                f"eval_ann_info: {len(candidate_instances)} < {count}"
            )

        # Usually both lists have identical length and order.  A transform in
        # the evaluation pipeline can, however, remove an object whose centre
        # falls outside the image.  Align eval annotations with an order-
        # preserving subsequence of source annotations.  Dynamic programming
        # minimises bbox-coordinate disagreement among class-compatible
        # alignments; no arbitrary acceptance threshold is introduced.
        source_labels = torch.tensor(candidate_labels, dtype=torch.long)
        source_count = len(candidate_instances)
        if source_count == count and torch.equal(source_labels, labels):
            aligned_instances = candidate_instances
        else:
            source_boxes = _as_tensor(
                [instance["bbox"] for instance in candidate_instances],
                torch.float64,
            )
            infinity = float("inf")
            costs = np.full(
                (count + 1, source_count + 1), infinity, dtype=np.float64
            )
            actions = np.zeros((count + 1, source_count + 1), dtype=np.int8)
            costs[0, :] = 0.0
            actions[0, 1:] = 1  # skip a source annotation
            for eval_index in range(1, count + 1):
                for source_index in range(1, source_count + 1):
                    skip_cost = costs[eval_index, source_index - 1]
                    match_cost = infinity
                    if labels[eval_index - 1] == source_labels[source_index - 1]:
                        bbox_cost = float(
                            torch.mean(
                                torch.abs(
                                    boxes_2d[eval_index - 1]
                                    - source_boxes[source_index - 1]
                                )
                            )
                        )
                        match_cost = (
                            costs[eval_index - 1, source_index - 1] + bbox_cost
                        )
                    if match_cost <= skip_cost:
                        costs[eval_index, source_index] = match_cost
                        actions[eval_index, source_index] = 2  # match
                    else:
                        costs[eval_index, source_index] = skip_cost
                        actions[eval_index, source_index] = 1  # skip

            if not np.isfinite(costs[count, source_count]):
                raise ValueError(
                    "Could not align validation annotations with eval_ann_info "
                    "while preserving class order"
                )
            selected_source_indices: list[int] = []
            eval_index, source_index = count, source_count
            while eval_index > 0:
                if source_index <= 0:
                    raise ValueError("Annotation alignment backtracking failed")
                if actions[eval_index, source_index] == 2:
                    selected_source_indices.append(source_index - 1)
                    eval_index -= 1
                    source_index -= 1
                else:
                    source_index -= 1
            selected_source_indices.reverse()
            aligned_instances = [
                candidate_instances[index] for index in selected_source_indices
            ]

        occluded = torch.tensor(
            [int(instance["occluded"]) for instance in aligned_instances],
            dtype=torch.long,
        )
        truncated = torch.tensor(
            [float(instance["truncated"]) for instance in aligned_instances],
            dtype=torch.float64,
        )
    else:
        raise KeyError(
            "Cannot select KITTI moderate objects: eval_ann_info lacks "
            "occluded/truncated and no validation info file was supplied"
        )

    # Exact condition used by MMDetection3D's KITTI evaluator for difficulty 1
    # (moderate): height > 25 px, occlusion <= 1, truncation <= 0.30.
    return (heights > 25) & (occluded <= 1) & (truncated <= 0.30)

def _valid_gt_mask(annotation: dict[str, Any]) -> torch.Tensor:
    labels = _as_tensor(annotation["gt_labels_3d"], torch.long)
    valid = torch.ones(len(labels), dtype=torch.bool)
    if "bbox_3d_isvalid" in annotation:
        valid &= _as_tensor(annotation["bbox_3d_isvalid"], torch.bool)
    return valid

def _circular_error_degrees(first: float, second: float) -> float:
    delta = first - second
    return math.degrees(abs(math.atan2(math.sin(delta), math.cos(delta))))

def _dimension_error_percent(predicted: torch.Tensor, reference: torch.Tensor) -> float:
    relative = torch.abs(predicted - reference) / reference.clamp(min=1e-6)
    return float(relative.mean() * 100.0)

def _summarise_errors(
    errors: pd.DataFrame,
    sensitivity: pd.DataFrame,
    main_score_threshold: float,
    main_match_iou_threshold: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for class_name in ("Pedestrian", "Cyclist"):
        class_errors = errors[errors["class"] == class_name]
        protocol_row = sensitivity[
            (sensitivity["class"] == class_name)
            & np.isclose(sensitivity["score_threshold"], main_score_threshold)
            & np.isclose(
                sensitivity["match_iou_threshold"], main_match_iou_threshold
            )
        ].iloc[0]
        row: dict[str, Any] = {
            "class": class_name,
            "gt_objects": int(protocol_row["gt_objects"]),
            "predictions": int(protocol_row["predictions"]),
            "matched_objects": int(protocol_row["matched_objects"]),
            "gt_coverage_percent": float(protocol_row["gt_coverage_percent"]),
            "prediction_match_percent": float(protocol_row["prediction_match_percent"]),
        }
        metrics = {
            "projected_center_error_px": "center_px",
            "projected_center_error_relative": "center_relative",
            "absolute_depth_error_m": "depth_m",
            "relative_depth_error_percent": "depth_percent",
            "center_3d_error_m": "center_3d_m",
            "dimension_error_percent": "dimensions_percent",
            "yaw_error_degrees": "yaw_degrees",
            "matched_2d_iou": "matched_2d_iou",
        }
        for source, target in metrics.items():
            values = class_errors[source].dropna().to_numpy(dtype=float)
            row[f"median_{target}"] = float(np.median(values)) if len(values) else math.nan
            row[f"p90_{target}"] = float(np.quantile(values, 0.90)) if len(values) else math.nan
        rows.append(row)
    return pd.DataFrame(rows)

def _coverage_by_bins(gt_status: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    height_order = ["25-39 px", "40-79 px", ">=80 px"]
    depth_order = ["<30 m", "30-59 m", ">=60 m"]
    data = gt_status.copy()
    data["image_height_bin"] = pd.cut(
        data["gt_height_px"],
        bins=[25, 40, 80, np.inf],
        right=False,
        labels=height_order,
    )
    data["depth_bin"] = pd.cut(
        data["gt_depth_m"],
        bins=[-np.inf, 30, 60, np.inf],
        right=False,
        labels=depth_order,
    )

    def aggregate(column: str, order: Iterable[str]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for class_name in ("Pedestrian", "Cyclist"):
            for label in order:
                subset = data[(data["class"] == class_name) & (data[column] == label)]
                count = len(subset)
                rows.append(
                    {
                        "class": class_name,
                        "bin": label,
                        "gt_objects": count,
                        "matched_objects": int(subset["matched"].sum()),
                        "gt_coverage_percent": (
                            100.0 * float(subset["matched"].mean()) if count else math.nan
                        ),
                    }
                )
        return pd.DataFrame(rows)

    return aggregate("image_height_bin", height_order), aggregate("depth_bin", depth_order)

def _extract_ap_table(final_results_path: Path) -> pd.DataFrame:
    data = pd.read_csv(final_results_path, dtype={"fraction": str})
    required = {"model", "experiment", "class"}
    if not required.issubset(data.columns):
        raise ValueError(f"Unexpected final-results columns: {list(data.columns)}")
    fraction = data["fraction"].astype(str).str.replace(".0", "", regex=False).str.zfill(3)
    selected = data[
        (data["model"] == "smoke")
        & (data["experiment"] == "finetune_full")
        & (fraction == "100")
        & data["class"].isin(["Pedestrian", "Cyclist"])
    ].copy()
    source_columns = {
        "2D_AP40_moderate_strict": "2d_strict",
        "BEV_AP40_moderate_strict": "bev_strict",
        "3D_AP40_moderate_strict": "3d_strict",
        "BEV_AP40_moderate_loose": "bev_loose",
        "3D_AP40_moderate_loose": "3d_loose",
    }
    missing = sorted(set(source_columns).difference(selected.columns))
    if missing:
        raise ValueError("Missing AP columns: " + ", ".join(missing))
    if selected.empty:
        raise ValueError("No final SMOKE 100% rows found in the results CSV")
    columns = ["class", *source_columns]
    return (
        selected[columns]
        .rename(columns=source_columns)
        .sort_values("class")
        .reset_index(drop=True)
    )

def _normalise_sample_id(value: Any) -> str:
    """Normalise numeric and zero-padded KITTI identifiers for comparison."""
    text = Path(str(value)).stem
    try:
        return str(int(text))
    except ValueError:
        return text

def _prediction_image_id(item: dict[str, Any]) -> str | None:
    """Return the source image identifier stored with a dumped prediction."""
    path = item.get("img_path")
    if path is None:
        return None
    return _normalise_sample_id(path)

def _source_image_id(info: dict[str, Any]) -> str | None:
    """Return the CAM2 image identifier from an MMDetection3D info record."""
    images = info.get("images", {})
    camera = images.get("CAM2", {})
    path = camera.get("img_path", info.get("img_path"))
    if path is None:
        return None
    return _normalise_sample_id(path)

def run_analysis(
    predictions_path: str | Path,
    annotations_path: str | Path,
    final_results_path: str | Path,
    output_dir: str | Path,
    score_thresholds: tuple[float, ...] = (0.10, 0.25),
    match_iou_thresholds: tuple[float, ...] = (0.10, 0.25, 0.50),
    main_score_threshold: float = 0.10,
    main_match_iou_threshold: float = 0.25,
) -> dict[str, pd.DataFrame]:
    """Run the diagnostic and save all machine-readable results."""
    predictions_path = Path(predictions_path).resolve()
    annotations_path = Path(annotations_path).resolve()
    final_results_path = Path(final_results_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if main_score_threshold not in score_thresholds:
        raise ValueError("main_score_threshold must be present in score_thresholds")
    if main_match_iou_threshold not in match_iou_thresholds:
        raise ValueError("main_match_iou_threshold must be present in match_iou_thresholds")

    predictions = mmengine.load(predictions_path)
    annotation_file = mmengine.load(annotations_path)
    source_data_list = annotation_file.get("data_list", annotation_file)
    category_mapping = annotation_file.get("metainfo", {}).get("categories", {})
    category_name_by_id = {
        int(category_id): str(category_name)
        for category_name, category_id in category_mapping.items()
    }
    if not category_name_by_id:
        raise KeyError("Validation info does not contain metainfo.categories")
    if len(source_data_list) != len(predictions):
        raise ValueError(
            "Predictions and validation annotations have different lengths: "
            f"{len(predictions)} != {len(source_data_list)}"
        )
    source_by_image_id: dict[str, dict[str, Any]] = {}
    for source_info in source_data_list:
        image_id = _source_image_id(source_info)
        if image_id is not None:
            if image_id in source_by_image_id:
                raise ValueError(f"Duplicate validation image identifier: {image_id}")
            source_by_image_id[image_id] = source_info
    counters: dict[tuple[str, float, float], dict[str, Any]] = {}
    for class_id in TARGET_CLASS_IDS:
        class_name = CLASS_NAMES[class_id]
        for score_threshold in score_thresholds:
            for match_threshold in match_iou_thresholds:
                counters[(class_name, score_threshold, match_threshold)] = {
                    "gt": 0,
                    "predictions": 0,
                    "matches": 0,
                    "ious": [],
                }

    errors: list[dict[str, Any]] = []
    gt_status: list[dict[str, Any]] = []

    progress = mmengine.ProgressBar(len(predictions))
    for frame_index, item in enumerate(predictions):
        prediction_image_id = _prediction_image_id(item)
        if prediction_image_id is not None and source_by_image_id:
            if prediction_image_id not in source_by_image_id:
                raise ValueError(
                    "No validation annotation found for prediction image "
                    f"{prediction_image_id} at frame {frame_index}"
                )
            source_info = source_by_image_id[prediction_image_id]
        else:
            # The dataloader is deterministic and unshuffled, so positional
            # alignment is a safe fallback only when paths are unavailable.
            source_info = source_data_list[frame_index]
        prediction = item["pred_instances_3d"]
        annotation = item["eval_ann_info"]
        pred_boxes_all = _value(prediction, "bboxes_3d")
        pred_scores_all = _as_tensor(_value(prediction, "scores_3d"), torch.float64)
        pred_labels_all = _as_tensor(_value(prediction, "labels_3d"), torch.long)
        gt_boxes_all = annotation["gt_bboxes_3d"]
        gt_boxes_2d_all = _as_tensor(annotation["gt_bboxes"], torch.float64)
        gt_labels_all = _as_tensor(annotation["gt_labels_3d"], torch.long)
        moderate = _moderate_mask(
            annotation, source_info, category_name_by_id
        ) & _valid_gt_mask(annotation)
        camera_matrix = item["cam2img"]
        sample_idx = prediction_image_id or item.get("sample_idx", frame_index)

        for class_id in TARGET_CLASS_IDS:
            class_name = CLASS_NAMES[class_id]
            gt_indices = torch.where(moderate & (gt_labels_all == class_id))[0]
            pred_indices = torch.where(pred_labels_all == class_id)[0]
            gt_boxes = gt_boxes_all[gt_indices]
            gt_boxes_2d = gt_boxes_2d_all[gt_indices]
            pred_boxes = pred_boxes_all[pred_indices]
            pred_scores = pred_scores_all[pred_indices]

            pred_boxes_2d, projectable = _project_boxes(pred_boxes, camera_matrix)
            projectable_indices = torch.where(projectable)[0]
            pred_boxes = pred_boxes[projectable_indices]
            pred_boxes_2d = pred_boxes_2d[projectable_indices]
            pred_scores = pred_scores[projectable_indices]
            all_ious = _pairwise_iou_2d(pred_boxes_2d, gt_boxes_2d)

            for score_threshold in score_thresholds:
                score_indices = torch.where(pred_scores >= score_threshold)[0]
                threshold_scores = pred_scores[score_indices]
                threshold_ious = all_ious[score_indices]
                threshold_boxes = pred_boxes[score_indices]
                threshold_boxes_2d = pred_boxes_2d[score_indices]

                for match_threshold in match_iou_thresholds:
                    matches = _greedy_matches(
                        threshold_ious, threshold_scores, match_threshold
                    )
                    counter = counters[(class_name, score_threshold, match_threshold)]
                    counter["gt"] += len(gt_indices)
                    counter["predictions"] += len(score_indices)
                    counter["matches"] += len(matches)
                    counter["ious"].extend(match[2] for match in matches)

                    if not (
                        math.isclose(score_threshold, main_score_threshold)
                        and math.isclose(match_threshold, main_match_iou_threshold)
                    ):
                        continue

                    match_by_gt = {gt_index: (pred_index, iou) for pred_index, gt_index, iou in matches}
                    gt_centres = _as_tensor(gt_boxes.gravity_center, torch.float64)
                    for gt_index in range(len(gt_boxes)):
                        gt_bbox = gt_boxes_2d[gt_index]
                        gt_status.append(
                            {
                                "frame_index": frame_index,
                                "sample_idx": sample_idx,
                                "class": class_name,
                                "gt_index": gt_index,
                                "gt_height_px": float(gt_bbox[3] - gt_bbox[1]),
                                "gt_depth_m": float(gt_centres[gt_index, 2]),
                                "matched": gt_index in match_by_gt,
                                "matched_2d_iou": (
                                    match_by_gt[gt_index][1]
                                    if gt_index in match_by_gt
                                    else math.nan
                                ),
                            }
                        )

                    if not matches:
                        continue
                    pred_centres = _as_tensor(threshold_boxes.gravity_center, torch.float64)
                    pred_dimensions = _as_tensor(threshold_boxes.dims, torch.float64)
                    pred_yaw = _as_tensor(threshold_boxes.yaw, torch.float64)
                    gt_dimensions = _as_tensor(gt_boxes.dims, torch.float64)
                    gt_yaw = _as_tensor(gt_boxes.yaw, torch.float64)
                    pred_centres_2d, _ = _project_points(pred_centres, camera_matrix)
                    gt_centres_2d, _ = _project_points(gt_centres, camera_matrix)

                    for pred_index, gt_index, matched_iou in matches:
                        gt_bbox = gt_boxes_2d[gt_index]
                        diagonal = torch.linalg.vector_norm(gt_bbox[2:] - gt_bbox[:2]).clamp(min=1e-6)
                        centre_px = torch.linalg.vector_norm(
                            pred_centres_2d[pred_index] - gt_centres_2d[gt_index]
                        )
                        absolute_depth = abs(
                            float(pred_centres[pred_index, 2] - gt_centres[gt_index, 2])
                        )
                        reference_depth = max(abs(float(gt_centres[gt_index, 2])), 1e-6)
                        errors.append(
                            {
                                "frame_index": frame_index,
                                "sample_idx": sample_idx,
                                "class": class_name,
                                "prediction_index": pred_index,
                                "gt_index": gt_index,
                                "score": float(threshold_scores[pred_index]),
                                "matched_2d_iou": matched_iou,
                                "projected_center_error_px": float(centre_px),
                                "projected_center_error_relative": float(centre_px / diagonal),
                                "absolute_depth_error_m": absolute_depth,
                                "relative_depth_error_percent": 100.0 * absolute_depth / reference_depth,
                                "center_3d_error_m": float(
                                    torch.linalg.vector_norm(
                                        pred_centres[pred_index] - gt_centres[gt_index]
                                    )
                                ),
                                "dimension_error_percent": _dimension_error_percent(
                                    pred_dimensions[pred_index], gt_dimensions[gt_index]
                                ),
                                "yaw_error_degrees": _circular_error_degrees(
                                    float(pred_yaw[pred_index]), float(gt_yaw[gt_index])
                                ),
                                "gt_height_px": float(gt_bbox[3] - gt_bbox[1]),
                                "gt_depth_m": float(gt_centres[gt_index, 2]),
                            }
                        )
        progress.update()

    sensitivity_rows: list[dict[str, Any]] = []
    for (class_name, score_threshold, match_threshold), counter in counters.items():
        gt_count = int(counter["gt"])
        pred_count = int(counter["predictions"])
        match_count = int(counter["matches"])
        sensitivity_rows.append(
            {
                "class": class_name,
                "score_threshold": score_threshold,
                "match_iou_threshold": match_threshold,
                "gt_objects": gt_count,
                "predictions": pred_count,
                "matched_objects": match_count,
                "gt_coverage_percent": 100.0 * match_count / gt_count if gt_count else math.nan,
                "prediction_match_percent": (
                    100.0 * match_count / pred_count if pred_count else math.nan
                ),
                "median_matched_2d_iou": (
                    float(np.median(counter["ious"])) if counter["ious"] else math.nan
                ),
            }
        )

    sensitivity = pd.DataFrame(sensitivity_rows).sort_values(
        ["class", "score_threshold", "match_iou_threshold"]
    )
    matched_errors = pd.DataFrame(errors)
    gt_status_frame = pd.DataFrame(gt_status)
    error_summary = _summarise_errors(
        matched_errors,
        sensitivity,
        main_score_threshold,
        main_match_iou_threshold,
    )
    coverage_height, coverage_depth = _coverage_by_bins(gt_status_frame)
    ap_table = _extract_ap_table(final_results_path)

    outputs = {
        "ap40_pedestrian_cyclist": ap_table,
        "matching_sensitivity": sensitivity,
        "matched_error_summary": error_summary,
        "matched_errors": matched_errors,
        "gt_match_status": gt_status_frame,
        "coverage_by_image_height": coverage_height,
        "coverage_by_depth": coverage_depth,
    }
    # Presentation of the same statistics used in the chapter-5 table.
    table_columns = {
        'class': 'Klasa', 'gt_coverage_percent': 'Pokrycie GT [%]',
        'prediction_match_percent': 'Dopasowane predykcje [%]',
        'median_center_px': 'Środek [px], med.',
        'median_center_relative': 'Środek wzgl. [%], med.',
        'median_depth_m': 'Głębokość [m], med.',
        'median_center_3d_m': 'Środek 3D [m], med.',
        'median_dimensions_percent': 'Wymiary [%], med.',
        'median_yaw_degrees': 'Orientacja [deg], med.',
    }
    thesis_table = error_summary[list(table_columns)].copy()
    thesis_table['median_center_relative'] *= 100
    outputs['table_for_thesis'] = thesis_table.rename(columns=table_columns)
    for name, frame in outputs.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)

    protocol = {
        "predictions_path": str(predictions_path),
        "annotations_path": str(annotations_path),
        "final_results_path": str(final_results_path),
        "evaluated_classes": ["Pedestrian", "Cyclist"],
        "difficulty": "KITTI moderate (easy and moderate GT objects)",
        "score_thresholds": list(score_thresholds),
        "match_iou_thresholds": list(match_iou_thresholds),
        "main_diagnostic_protocol": {
            "score_threshold": main_score_threshold,
            "minimum_projected_2d_iou": main_match_iou_threshold,
            "association": "score-ordered one-to-one greedy matching within frame and class",
        },
        "important_note": (
            "Diagnostic matching statistics complement but do not replace KITTI AP40."
        ),
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return outputs

def _parse_float_list(value: str) -> tuple[float, ...]:
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())
