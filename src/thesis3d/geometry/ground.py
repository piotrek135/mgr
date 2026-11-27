"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations

import copy


from dataclasses import asdict, dataclass

from pathlib import Path

from typing import Any, Mapping, Sequence

import mmengine

import numpy as np

import pandas as pd

import torch

from thesis3d.geometry import scene as geo

@dataclass(frozen=True)
class CorrectionSpec:
    """One deterministic post-processing variant."""

    variant_id: str
    plane_kind: str
    direction: str
    alpha: float
    description: str

    def __post_init__(self) -> None:
        if self.plane_kind not in {"horizontal", "free"}:
            raise ValueError(f"Unsupported plane kind: {self.plane_kind}")
        if self.direction not in {"ray", "vertical"}:
            raise ValueError(f"Unsupported correction direction: {self.direction}")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")

def default_specs() -> tuple[CorrectionSpec, ...]:
    """Return the correction variants evaluated in chapter 6.

    Variants use the free plane fitted with RANSAC and separate correction
    direction from correction strength. Historical hard horizontal correction
    is not part of the published comparison.
    """

    specs = []
    for direction, prefix in (("ray", "g3b"), ("vertical", "g3c")):
        for alpha in (0.25, 0.50, 0.75, 1.00):
            code = f"a{int(round(alpha * 100)):03d}"
            specs.append(
                CorrectionSpec(
                    f"{prefix}_free_{direction}_{code}",
                    "free",
                    direction,
                    alpha,
                    (
                        f"Free RANSAC plane; {direction} correction; "
                        f"alpha={alpha:.2f}"
                    ),
                )
            )
    return tuple(specs)

def _normalised_plane(equation: Sequence[float]) -> np.ndarray:
    plane = np.asarray(equation, dtype=np.float64)
    if plane.shape != (4,) or not np.isfinite(plane).all():
        raise ValueError(f"Invalid plane equation: {equation}")
    norm = float(np.linalg.norm(plane[:3]))
    if norm < 1e-10:
        raise ValueError("Plane normal is degenerate")
    plane = plane / norm
    if plane[2] < 0:
        plane = -plane
    return plane

def plane_equation(
    planes: Mapping[str, Mapping[str, Any]],
    camera_id: str,
    plane_kind: str,
) -> np.ndarray:
    value = planes[camera_id]
    if plane_kind == "horizontal":
        equation = value["horizontal"]["equation"]
    elif plane_kind == "free":
        equation = value["free_plane_diagnostic"]["equation"]
    else:
        raise ValueError(plane_kind)
    return _normalised_plane(equation)

def plane_basis(equation: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return an orthonormal basis ``(origin, u, v)`` of a 3D plane."""

    plane = _normalised_plane(equation)
    normal, offset = plane[:3], float(plane[3])
    origin = -offset * normal
    reference = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(normal[2]) < 0.90
        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    u = np.cross(reference, normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)
    return origin, u, v

def intersect_pixels_with_plane(
    pixels: np.ndarray,
    lidar2img: np.ndarray,
    equation: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project image pixels onto an arbitrary plane.

    The implementation builds a plane-induced homography using an orthonormal
    basis of the plane.  It therefore handles a sloped plane without assuming
    that it can be written as ``z=z0``.
    """

    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError(f"Expected Nx2 pixels, got {pixels.shape}")
    projection = np.asarray(lidar2img, dtype=np.float64)[:3, :4]
    origin, u, v = plane_basis(equation)
    basis = np.zeros((4, 3), dtype=np.float64)
    basis[:3, 0] = u
    basis[:3, 1] = v
    basis[:3, 2] = origin
    basis[3, 2] = 1.0
    homography = projection @ basis
    determinant = float(np.linalg.det(homography))
    if abs(determinant) < 1e-12:
        raise ValueError("Plane-induced homography is singular")

    homogeneous_pixels = np.column_stack((pixels, np.ones(len(pixels))))
    coordinates = homogeneous_pixels @ np.linalg.inv(homography).T
    denominator = coordinates[:, 2]
    valid = (
        np.isfinite(homogeneous_pixels).all(axis=1)
        & np.isfinite(coordinates).all(axis=1)
        & (np.abs(denominator) > 1e-10)
    )
    st = np.zeros((len(pixels), 2), dtype=np.float64)
    st[valid] = coordinates[valid, :2] / denominator[valid, None]
    points = np.full((len(pixels), 3), np.nan, dtype=np.float64)
    points[valid] = (
        origin[None, :]
        + st[valid, 0, None] * u[None, :]
        + st[valid, 1, None] * v[None, :]
    )
    _, depth = geo.project_points(lidar2img, points)
    valid &= np.isfinite(depth) & (depth > 1e-7)
    points[~valid] = np.nan
    return points, valid

def vertical_projection_to_plane(
    points: np.ndarray, equation: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Put points on a plane while preserving their x-y coordinates."""

    points = np.asarray(points, dtype=np.float64)
    plane = _normalised_plane(equation)
    if abs(float(plane[2])) < 1e-8:
        raise ValueError("Plane is too close to vertical for z-only correction")
    result = points.copy()
    result[:, 2] = -(
        plane[0] * result[:, 0] + plane[1] * result[:, 1] + plane[3]
    ) / plane[2]
    valid = np.isfinite(result).all(axis=1)
    result[~valid] = np.nan
    return result, valid

def correction_target(
    points: np.ndarray,
    lidar2img: np.ndarray,
    equation: Sequence[float],
    direction: str,
) -> tuple[np.ndarray, np.ndarray]:
    if direction == "vertical":
        return vertical_projection_to_plane(points, equation)
    if direction == "ray":
        pixels, depth = geo.project_points(lidar2img, points)
        target, valid = intersect_pixels_with_plane(pixels, lidar2img, equation)
        valid &= np.isfinite(depth) & (depth > 1e-7)
        target[~valid] = np.nan
        return target, valid
    raise ValueError(direction)

def _quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {"median": 0.0, "p90": 0.0, "maximum": 0.0}
    return {
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.90)),
        "maximum": float(np.max(array)),
    }

def correct_predictions(
    predictions_path: Path,
    val_info_path: Path,
    planes: Mapping[str, Mapping[str, Any]],
    signature_to_camera: Mapping[str, str],
    spec: CorrectionSpec,
    output_path: Path,
) -> dict[str, Any]:
    """Apply one correction variant and save MMDetection3D predictions."""

    predictions = mmengine.load(predictions_path)
    info = geo.load_info(val_info_path)
    if len(predictions) != len(info["data_list"]):
        raise ValueError("Prediction and validation lengths differ")

    corrected_items: list[dict[str, Any]] = []
    shifts: list[float] = []
    plane_before: list[float] = []
    plane_after: list[float] = []
    reprojection: list[float] = []
    xy_changes: list[float] = []
    corrected_count = 0
    invalid_count = 0

    for dataset_index, item in enumerate(predictions):
        sample = info["data_list"][dataset_index]
        predicted_image = Path(str(item.get("img_path", ""))).stem
        expected_image = Path(
            str(geo.image_record(sample)["img_path"])
        ).stem
        if predicted_image and predicted_image != expected_image:
            raise ValueError(
                f"Prediction/info image mismatch: {predicted_image} != {expected_image}"
            )
        camera_id = signature_to_camera[
            geo.calibration_signature(sample)
        ]
        equation = plane_equation(planes, camera_id, spec.plane_kind)
        cam2img, lidar2cam = geo.camera_matrices(sample)
        lidar2img = cam2img @ lidar2cam

        output_item = copy.deepcopy(item)
        prediction = output_item["pred_instances_3d"]
        boxes = prediction["bboxes_3d"]
        tensor_before = boxes.tensor.detach().cpu().numpy().copy()
        scores_before = torch.as_tensor(prediction["scores_3d"]).detach().cpu().clone()
        labels_before = torch.as_tensor(prediction["labels_3d"]).detach().cpu().clone()
        if len(boxes) == 0:
            corrected_items.append(output_item)
            continue

        class_name = boxes.__class__.__name__
        box_bottoms = tensor_before[:, :3]
        if class_name == "CameraInstance3DBoxes":
            lidar_bottoms = geo.transform_points(box_bottoms, np.linalg.inv(lidar2cam))
        elif class_name == "LiDARInstance3DBoxes":
            lidar_bottoms = box_bottoms.copy()
        else:
            raise TypeError(f"Unsupported 3D box type: {class_name}")

        target, valid = correction_target(
            lidar_bottoms, lidar2img, equation, spec.direction
        )
        corrected_lidar = lidar_bottoms.copy()
        corrected_lidar[valid] = (
            lidar_bottoms[valid]
            + spec.alpha * (target[valid] - lidar_bottoms[valid])
        )
        invalid_count += int((~valid).sum())
        corrected_count += int(valid.sum())

        before_pixels, _ = geo.project_points(lidar2img, lidar_bottoms[valid])
        after_pixels, after_depth = geo.project_points(
            lidar2img, corrected_lidar[valid]
        )
        valid_depth = np.isfinite(after_depth) & (after_depth > 1e-7)
        if not bool(np.all(valid_depth)):
            raise AssertionError("Correction moved a valid point behind the camera")
        delta = corrected_lidar[valid] - lidar_bottoms[valid]
        shifts.extend(np.linalg.norm(delta, axis=1).tolist())
        xy_changes.extend(np.linalg.norm(delta[:, :2], axis=1).tolist())
        reprojection.extend(np.linalg.norm(after_pixels - before_pixels, axis=1).tolist())
        plane_before.extend(
            np.abs(lidar_bottoms[valid] @ equation[:3] + equation[3]).tolist()
        )
        plane_after.extend(
            np.abs(corrected_lidar[valid] @ equation[:3] + equation[3]).tolist()
        )

        if class_name == "CameraInstance3DBoxes":
            corrected_centres = geo.transform_points(corrected_lidar, lidar2cam)
        else:
            corrected_centres = corrected_lidar
        new_boxes = boxes.clone()
        new_boxes.tensor[:, :3] = torch.as_tensor(
            corrected_centres,
            dtype=new_boxes.tensor.dtype,
            device=new_boxes.tensor.device,
        )
        prediction["bboxes_3d"] = new_boxes

        tensor_after = new_boxes.tensor.detach().cpu().numpy()
        if not np.array_equal(tensor_before[:, 3:], tensor_after[:, 3:]):
            raise AssertionError("Correction changed dimensions or yaw")
        if not torch.equal(
            scores_before,
            torch.as_tensor(prediction["scores_3d"]).detach().cpu(),
        ):
            raise AssertionError("Correction changed confidence scores")
        if not torch.equal(
            labels_before,
            torch.as_tensor(prediction["labels_3d"]).detach().cpu(),
        ):
            raise AssertionError("Correction changed class labels")
        corrected_items.append(output_item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mmengine.dump(corrected_items, output_path)
    audit = {
        "spec": asdict(spec),
        "source_predictions": geo.file_record(predictions_path),
        "output_predictions": geo.file_record(output_path),
        "validation_info": geo.file_record(val_info_path),
        "frames": len(predictions),
        "predictions_corrected": corrected_count,
        "predictions_unchanged_invalid": invalid_count,
        "translation_m": _quantiles(shifts),
        "xy_translation_m": _quantiles(xy_changes),
        "reprojection_error_px": _quantiles(reprojection),
        "plane_residual_before_m": _quantiles(plane_before),
        "plane_residual_after_m": _quantiles(plane_after),
    }
    if spec.direction == "ray" and audit["reprojection_error_px"]["maximum"] > 2e-3:
        raise AssertionError(f"Ray correction changed the image point: {audit}")
    if spec.direction == "vertical" and audit["xy_translation_m"]["maximum"] > 1e-8:
        raise AssertionError(f"Vertical correction changed x-y: {audit}")
    if spec.alpha == 1.0 and audit["plane_residual_after_m"]["maximum"] > 1e-6:
        raise AssertionError(f"Hard correction did not reach the plane: {audit}")
    return audit

def _is_moderate(instance: Mapping[str, Any]) -> bool:
    bbox = np.asarray(instance["bbox"], dtype=np.float64)
    return bool(
        float(bbox[3] - bbox[1]) > 25.0
        and int(instance.get("occluded", 0)) <= 1
        and float(instance.get("truncated", 0.0)) <= 0.30
    )

def oracle_anchor_diagnostics(
    val_info: Mapping[str, Any],
    planes: Mapping[str, Mapping[str, Any]],
    signature_to_camera: Mapping[str, str],
    *,
    classes: Sequence[str] = ("Pedestrian", "Cyclist", "Car"),
) -> pd.DataFrame:
    """Measure the upper bound of plane mapping for two image anchors.

    ``projected_base`` uses the projection of the true 3D bottom centre and
    therefore isolates plane-model error. ``bbox_bottom`` uses the bottom
    centre of the true 2D bounding box and additionally exposes anchor bias.
    This function uses validation GT and must never be presented as detector
    performance.
    """

    requested = set(classes)
    label_to_name = geo.category_name_by_label(val_info)
    rows: list[dict[str, Any]] = []
    for sample in val_info["data_list"]:
        image_id = Path(str(geo.image_record(sample)["img_path"])).stem
        camera_id = signature_to_camera[geo.calibration_signature(sample)]
        cam2img, lidar2cam = geo.camera_matrices(sample)
        lidar2img = cam2img @ lidar2cam
        for instance in sample.get("instances", []):
            class_name = geo.instance_class_name(instance, label_to_name)
            if class_name not in requested:
                continue
            dimensions = np.asarray(instance["bbox_3d"][3:6], dtype=np.float64)
            if not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
                continue
            actual = geo.instance_bottom_in_lidar(instance, sample)
            projected, depth = geo.project_points(lidar2img, actual[None, :])
            if not np.isfinite(projected).all() or float(depth[0]) <= 1e-7:
                continue
            bbox = np.asarray(instance["bbox"], dtype=np.float64)
            bbox_anchor = np.array(
                [[0.5 * (bbox[0] + bbox[2]), bbox[3]]], dtype=np.float64
            )
            anchors = {
                "projected_base": projected,
                "bbox_bottom": bbox_anchor,
            }
            row: dict[str, Any] = {
                "image_id": image_id,
                "camera_id": camera_id,
                "class": class_name,
                "moderate": _is_moderate(instance),
                "distance_xy_m": float(np.linalg.norm(actual[:2])),
                "bbox_anchor_pixel_error_px": float(
                    np.linalg.norm(bbox_anchor[0] - projected[0])
                ),
            }
            valid_row = True
            for plane_kind in ("horizontal", "free"):
                equation = plane_equation(planes, camera_id, plane_kind)
                for anchor_name, pixels in anchors.items():
                    estimate, valid = intersect_pixels_with_plane(
                        pixels, lidar2img, equation
                    )
                    if not bool(valid[0]):
                        valid_row = False
                        break
                    error = estimate[0] - actual
                    key = f"{anchor_name}_{plane_kind}"
                    row[f"{key}_bev_error_m"] = float(np.linalg.norm(error[:2]))
                    row[f"{key}_3d_error_m"] = float(np.linalg.norm(error))
                if not valid_row:
                    break
            if valid_row:
                rows.append(row)
    return pd.DataFrame(rows)

def summarise_oracle(diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Summarise oracle errors for all and KITTI-moderate objects."""

    metric_columns = [
        column
        for column in diagnostics.columns
        if column.endswith("_bev_error_m")
    ]
    rows: list[dict[str, Any]] = []
    scopes = {
        "all": diagnostics,
        "moderate": diagnostics[diagnostics["moderate"]],
    }
    for scope_name, scope in scopes.items():
        for class_name, group in scope.groupby("class", sort=False):
            for metric in metric_columns:
                prefix = metric.removesuffix("_bev_error_m")
                anchor, plane_kind = prefix.rsplit("_", 1)
                values = group[metric].dropna().to_numpy(dtype=np.float64)
                rows.append(
                    {
                        "scope": scope_name,
                        "class": class_name,
                        "objects": int(len(values)),
                        "anchor": anchor,
                        "plane_kind": plane_kind,
                        "median_bev_error_m": float(np.median(values)),
                        "p90_bev_error_m": float(np.quantile(values, 0.90)),
                        "mean_bev_error_m": float(np.mean(values)),
                    }
                )
    return pd.DataFrame(rows)
