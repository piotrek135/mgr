"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations

import copy


import hashlib

import json

import math







from pathlib import Path

from typing import Any, Iterable, Mapping, Sequence

import mmengine

import numpy as np

import pandas as pd



from scipy.linalg import rq as scipy_rq

CAMERA_KEY = "CAM2"

IMVOXELNET_RANGE = np.array(
    [0.0, -39.68, -3.0, 69.12, 39.68, 1.0], dtype=np.float64
)

from thesis3d.io import sha256, write_json


def load_info(path):
    data = mmengine.load(path)
    if not isinstance(data, dict) or 'data_list' not in data:
        raise ValueError(f'Unexpected annotation index: {path}')
    return data


def file_record(path):
    path = Path(path)
    return {'path':path.as_posix(),'bytes':path.stat().st_size,'sha256':sha256(path)}


def project_points(projection, points):
    homogeneous = np.column_stack((np.asarray(points,dtype=float), np.ones(len(points))))
    projected = homogeneous @ projection[:3,:4].T
    return projected[:,:2] / projected[:,2,None], projected[:,2]

def image_record(sample: Mapping[str, Any]) -> Mapping[str, Any]:
    return sample["images"][CAMERA_KEY]

def _matrix(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array

def camera_matrices(sample: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    image = image_record(sample)
    return (
        _matrix(image["cam2img"], (4, 4), "cam2img"),
        _matrix(image["lidar2cam"], (4, 4), "lidar2cam"),
    )

def calibration_signature(sample: Mapping[str, Any], decimals: int = 7) -> str:
    cam2img, lidar2cam = camera_matrices(sample)
    payload = np.concatenate(
        (np.round(cam2img, decimals).ravel(), np.round(lidar2cam, decimals).ravel())
    )
    return hashlib.sha1(payload.tobytes()).hexdigest()[:12]

def _image_id(sample: Mapping[str, Any]) -> str:
    return Path(str(image_record(sample)["img_path"])).stem

def raw_location_map(raw_data_info: Path | None) -> dict[str, str]:
    if raw_data_info is None or not raw_data_info.is_file():
        return {}
    records = json.loads(raw_data_info.read_text(encoding="utf-8"))
    return {
        Path(str(record["image_path"])).stem: str(record.get("intersection_loc", ""))
        for record in records
    }

def build_camera_catalog(
    train_info: Mapping[str, Any],
    val_info: Mapping[str, Any],
    *,
    raw_data_info: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Assign stable camera ids to unique calibration pairs.

    The catalog is defined from training data only.  Validation is then checked
    for unseen calibrations to avoid silently fitting geometry on validation.
    """

    locations = raw_location_map(raw_data_info)
    ordered_signatures: list[str] = []
    representatives: dict[str, Mapping[str, Any]] = {}
    for sample in train_info["data_list"]:
        signature = calibration_signature(sample)
        if signature not in representatives:
            ordered_signatures.append(signature)
            representatives[signature] = sample

    signature_to_camera = {
        signature: f"camera_{index:02d}"
        for index, signature in enumerate(ordered_signatures, start=1)
    }
    unseen = {
        calibration_signature(sample)
        for sample in val_info["data_list"]
        if calibration_signature(sample) not in signature_to_camera
    }
    if unseen:
        raise ValueError(f"Validation contains unseen calibrations: {sorted(unseen)}")

    catalog: dict[str, dict[str, Any]] = {}
    for signature in ordered_signatures:
        camera_id = signature_to_camera[signature]
        cam2img, lidar2cam = camera_matrices(representatives[signature])
        catalog[camera_id] = {
            "camera_id": camera_id,
            "signature": signature,
            "cam2img": cam2img.tolist(),
            "lidar2cam": lidar2cam.tolist(),
            "train_frames": 0,
            "val_frames": 0,
            "intersection_locations": [],
        }

    for split_name, info in (("train", train_info), ("val", val_info)):
        for sample in info["data_list"]:
            camera_id = signature_to_camera[calibration_signature(sample)]
            catalog[camera_id][f"{split_name}_frames"] += 1
            location = locations.get(_image_id(sample), "")
            if location and location not in catalog[camera_id]["intersection_locations"]:
                catalog[camera_id]["intersection_locations"].append(location)

    return catalog, signature_to_camera

def _rq(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the camera-calibration RQ decomposition of a 3x3 matrix."""

    return scipy_rq(np.asarray(matrix, dtype=np.float64))

def _decompose_level_projection_raw(
    cam2img: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return an exact (up to floating point) ``M = K R`` decomposition."""

    P = _matrix(cam2img, (4, 4), "cam2img")
    if not np.allclose(P[:3, 3], 0.0, atol=1e-7):
        raise ValueError("Expected zero translation in level cam2img matrix")
    K, R = _rq(P[:3, :3])
    signs = np.sign(np.diag(K))
    signs[signs == 0] = 1.0
    D = np.diag(signs)
    K = K @ D
    R = D @ R
    if np.linalg.det(R) < 0:
        K[:, 0] *= -1
        R[0, :] *= -1
    if not np.allclose(K @ R, P[:3, :3], atol=1e-7):
        raise ValueError("Projection decomposition does not reconstruct the matrix")
    return K, R

def decompose_level_projection(cam2img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose ``P[:3,:3] ~ K R`` for the levelled camera-origin frame.

    A projection matrix is defined only up to a non-zero global scale.  The
    returned intrinsic matrix is normalised to ``K[2,2] = 1``.
    """

    K, R = _decompose_level_projection_raw(cam2img)
    K /= K[2, 2]
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
        raise ValueError("Projection decomposition did not yield a rotation")
    return K, R

def project_to_rotation(matrix: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(matrix)
    rotation = U @ Vt
    if np.linalg.det(rotation) < 0:
        U[:, -1] *= -1
        rotation = U @ Vt
    return rotation

def mean_rotation(rotations: Sequence[np.ndarray]) -> np.ndarray:
    if not rotations:
        raise ValueError("Cannot average an empty rotation list")
    return project_to_rotation(np.mean(np.stack(rotations), axis=0))

def compose_level_projection(K: np.ndarray, R: np.ndarray) -> np.ndarray:
    projection = np.eye(4, dtype=np.float64)
    projection[:3, :3] = K @ R
    projection[:3, 3] = 0.0
    return projection

def build_nominal_calibration(
    catalog: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Average unique physical cameras without weighting by frame count."""

    intrinsics: list[np.ndarray] = []
    camera_rotations: list[np.ndarray] = []
    lidar_rotations: list[np.ndarray] = []
    lidar_translations: list[np.ndarray] = []
    for entry in catalog.values():
        cam2img = np.asarray(entry["cam2img"], dtype=np.float64)
        lidar2cam = np.asarray(entry["lidar2cam"], dtype=np.float64)
        K, R = decompose_level_projection(cam2img)
        intrinsics.append(K)
        camera_rotations.append(R)
        lidar_rotations.append(lidar2cam[:3, :3])
        lidar_translations.append(lidar2cam[:3, 3])

    K_mean = np.mean(np.stack(intrinsics), axis=0)
    K_mean[2, :] = [0.0, 0.0, 1.0]
    R_mean = mean_rotation(camera_rotations)
    lidar_R_mean = mean_rotation(lidar_rotations)
    lidar_t_mean = np.mean(np.stack(lidar_translations), axis=0)
    lidar2cam = np.eye(4, dtype=np.float64)
    lidar2cam[:3, :3] = lidar_R_mean
    lidar2cam[:3, 3] = lidar_t_mean
    cam2img = compose_level_projection(K_mean, R_mean)
    return {
        "cam2img": cam2img.tolist(),
        "lidar2cam": lidar2cam.tolist(),
        "K": K_mean.tolist(),
        "level_to_optical_rotation": R_mean.tolist(),
        "method": "unweighted mean over unique training cameras; rotations projected to SO(3)",
    }

def rotation_x(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

def perturb_focal(cam2img: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 0:
        raise ValueError(scale)
    projection = _matrix(cam2img, (4, 4), "cam2img")
    K, _ = decompose_level_projection(projection)
    # Applying this image-plane homography gives
    # u' = cx + scale*(u-cx), v' = cy + scale*(v-cy).  It therefore changes
    # focal scale while retaining the exact source matrix for scale=1.
    image_transform = np.eye(3, dtype=np.float64)
    image_transform[0, 0] = scale
    image_transform[1, 1] = scale
    image_transform[0, 2] = (1.0 - scale) * K[0, 2]
    image_transform[1, 2] = (1.0 - scale) * K[1, 2]
    changed = projection.copy()
    changed[:3, :4] = image_transform @ projection[:3, :4]
    return changed

def perturb_pitch(cam2img: np.ndarray, degrees: float) -> np.ndarray:
    """Apply a right-handed rotation around the optical-camera x axis."""

    projection = _matrix(cam2img, (4, 4), "cam2img")
    K, R = _decompose_level_projection_raw(projection)
    changed_rotation = rotation_x(degrees) @ R
    changed = projection.copy()
    changed[:3, :3] = K @ changed_rotation
    return changed

def calibration_variants() -> list[dict[str, Any]]:
    """Return G1 and symmetric G2 perturbations, including near-zero errors.

    Keep the original variant ids so completed runs remain reusable. Fractional
    pitch angles must retain their decimal part to avoid cache collisions.
    """
    variants: list[dict[str, Any]] = [
        {"id": "g1_nominal", "experiment": "G1", "kind": "nominal"}
    ]
    for scale in (0.95, 0.98, 0.99, 1.01, 1.02, 1.05):
        variants.append(
            {
                "id": f"g2_focal_{scale:.2f}".replace(".", "p"),
                "experiment": "G2",
                "kind": "focal",
                "value": scale,
                "unit": "scale",
            }
        )
    for degrees in (-2.0, -0.5, -0.25, 0.25, 0.5, 2.0):
        sign = "m" if degrees < 0 else "p"
        magnitude = abs(degrees)
        angle_code = (
            f"{int(magnitude):02d}"
            if magnitude.is_integer()
            else f"{magnitude:.2f}".rstrip("0").replace(".", "p")
        )
        variants.append(
            {
                "id": f"g2_pitch_{sign}{angle_code}",
                "experiment": "G2",
                "kind": "pitch",
                "value": degrees,
                "unit": "degree",
            }
        )
    return variants

def _updated_sample_calibration(
    sample: Mapping[str, Any],
    variant: Mapping[str, Any],
    nominal: Mapping[str, Any],
) -> dict[str, Any]:
    result = copy.deepcopy(sample)
    original_cam2img, original_lidar2cam = camera_matrices(sample)
    kind = variant["kind"]
    if kind == "nominal":
        cam2img = np.asarray(nominal["cam2img"], dtype=np.float64)
        lidar2cam = np.asarray(nominal["lidar2cam"], dtype=np.float64)
    elif kind == "focal":
        cam2img = perturb_focal(original_cam2img, float(variant["value"]))
        lidar2cam = original_lidar2cam
    elif kind == "pitch":
        cam2img = perturb_pitch(original_cam2img, float(variant["value"]))
        lidar2cam = original_lidar2cam
    elif kind == "identity":
        cam2img, lidar2cam = original_cam2img, original_lidar2cam
    else:
        raise ValueError(f"Unknown calibration variant: {kind}")

    lidar2img = cam2img @ lidar2cam
    image = result["images"][CAMERA_KEY]
    image["cam2img"] = cam2img.tolist()
    image["lidar2cam"] = lidar2cam.tolist()
    image["lidar2img"] = lidar2img.tolist()
    if "lidar_points" in result:
        result["lidar_points"]["Tr_velo_to_cam"] = lidar2cam.tolist()
    return result

def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    transform = _matrix(transform, (4, 4), "transform")
    homogeneous = np.concatenate((points, np.ones((len(points), 1))), axis=1)
    transformed = homogeneous @ transform.T
    return transformed[:, :3] / transformed[:, 3:4]

def category_name_by_label(info: Mapping[str, Any]) -> dict[int, str]:
    categories = info["metainfo"]["categories"]
    return {int(label): str(name) for name, label in categories.items()}

def instance_class_name(
    instance: Mapping[str, Any], label_to_name: Mapping[int, str]
) -> str | None:
    label = instance.get("bbox_label_3d", instance.get("bbox_label"))
    return None if label is None else label_to_name.get(int(label))

def instance_bottom_in_lidar(
    instance: Mapping[str, Any], sample: Mapping[str, Any]
) -> np.ndarray:
    """Return KITTI bottom-centre annotation coordinates in virtual LiDAR."""

    camera_bottom = np.asarray(instance["bbox_3d"][:3], dtype=np.float64)[None, :]
    _, lidar2cam = camera_matrices(sample)
    return transform_points(camera_bottom, np.linalg.inv(lidar2cam))[0]

def collect_gt_bottom_points(
    info: Mapping[str, Any],
    signature_to_camera: Mapping[str, str],
    *,
    classes: Sequence[str] = ("Car",),
) -> dict[str, dict[str, list[np.ndarray]]]:
    requested = set(classes)
    label_to_name = category_name_by_label(info)
    points: dict[str, dict[str, list[np.ndarray]]] = {}
    for sample in info["data_list"]:
        camera_id = signature_to_camera[calibration_signature(sample)]
        per_camera = points.setdefault(camera_id, {})
        for instance in sample.get("instances", []):
            class_name = instance_class_name(instance, label_to_name)
            if class_name not in requested:
                continue
            dimensions = np.asarray(instance["bbox_3d"][3:6], dtype=np.float64)
            if not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
                continue
            bottom = instance_bottom_in_lidar(instance, sample)
            if np.isfinite(bottom).all():
                per_camera.setdefault(class_name, []).append(bottom)
    return points

def fit_horizontal_level(values: np.ndarray, threshold: float) -> dict[str, Any]:
    """Robustly fit z=z0 using the median and a fixed inlier threshold."""

    values = np.asarray(values, dtype=np.float64)
    if len(values) < 3:
        raise ValueError("At least three road-contact points are required")
    initial = float(np.median(values))
    inliers = np.abs(values - initial) <= threshold
    if int(inliers.sum()) < 3:
        raise ValueError("Too few horizontal-plane inliers")
    z0 = float(np.median(values[inliers]))
    residuals = np.abs(values - z0)
    inliers = residuals <= threshold
    return {
        "z0": z0,
        "equation": [0.0, 0.0, 1.0, -z0],
        "points": int(len(values)),
        "inliers": int(inliers.sum()),
        "inlier_fraction": float(inliers.mean()),
        "threshold_m": float(threshold),
        "median_residual_m": float(np.median(residuals)),
        "p90_residual_m": float(np.quantile(residuals, 0.9)),
    }

def _plane_from_three(points: np.ndarray) -> np.ndarray | None:
    first, second, third = points
    normal = np.cross(second - first, third - first)
    norm = np.linalg.norm(normal)
    if norm < 1e-9:
        return None
    normal /= norm
    if normal[2] < 0:
        normal *= -1
    d = -float(normal @ first)
    return np.r_[normal, d]

def fit_unconstrained_plane_ransac(
    points: np.ndarray,
    *,
    threshold: float = 0.20,
    iterations: int = 1000,
    seed: int = 2026,
    maximum_points: int = 20000,
) -> dict[str, Any]:
    """Fit a free plane for diagnostics; correction still uses z=z0."""

    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        raise ValueError("At least three points are required")
    rng = np.random.default_rng(seed)
    work = points
    if len(work) > maximum_points:
        work = work[rng.choice(len(work), maximum_points, replace=False)]
    best_plane: np.ndarray | None = None
    best_inliers: np.ndarray | None = None
    for _ in range(iterations):
        candidate = _plane_from_three(work[rng.choice(len(work), 3, replace=False)])
        if candidate is None or candidate[2] < 0.75:
            continue
        residuals = np.abs(work @ candidate[:3] + candidate[3])
        inliers = residuals <= threshold
        if best_inliers is None or int(inliers.sum()) > int(best_inliers.sum()):
            best_plane, best_inliers = candidate, inliers
    if best_plane is None or best_inliers is None or int(best_inliers.sum()) < 3:
        raise RuntimeError("RANSAC failed to find a road-plane candidate")

    inlier_points = work[best_inliers]
    centroid = inlier_points.mean(axis=0)
    _, _, Vt = np.linalg.svd(inlier_points - centroid, full_matrices=False)
    normal = Vt[-1]
    if normal[2] < 0:
        normal *= -1
    normal /= np.linalg.norm(normal)
    plane = np.r_[normal, -normal @ centroid]
    residuals = np.abs(points @ normal + plane[3])
    tilt = math.degrees(math.acos(float(np.clip(normal[2], -1.0, 1.0))))
    return {
        "equation": plane.tolist(),
        "points": int(len(points)),
        "inliers": int(np.sum(residuals <= threshold)),
        "inlier_fraction": float(np.mean(residuals <= threshold)),
        "threshold_m": float(threshold),
        "median_residual_m": float(np.median(residuals)),
        "p90_residual_m": float(np.quantile(residuals, 0.9)),
        "tilt_from_virtual_lidar_xy_deg": tilt,
    }

def estimate_road_levels(
    train_info: Mapping[str, Any],
    signature_to_camera: Mapping[str, str],
    *,
    inlier_threshold_m: float = 0.20,
    seed: int = 2026,
) -> dict[str, dict[str, Any]]:
    car_points = collect_gt_bottom_points(
        train_info, signature_to_camera, classes=("Car",)
    )
    results: dict[str, dict[str, Any]] = {}
    for camera_id, class_points in car_points.items():
        points = np.asarray(class_points.get("Car", []), dtype=np.float64)
        horizontal = fit_horizontal_level(points[:, 2], inlier_threshold_m)
        free = fit_unconstrained_plane_ransac(
            points,
            threshold=inlier_threshold_m,
            seed=seed,
        )
        results[camera_id] = {
            "camera_id": camera_id,
            "fit_split": "train",
            "fit_class": "Car",
            "primary_model": "horizontal z=z0",
            "horizontal": horizontal,
            "free_plane_diagnostic": free,
        }
    if not results:
        raise RuntimeError("No Car bottom-centre points were found")
    return results

def road_level_fit_rows(planes: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for camera_id, value in planes.items():
        horizontal = value["horizontal"]
        free = value["free_plane_diagnostic"]
        rows.append(
            {
                "camera_id": camera_id,
                "z0_m": horizontal["z0"],
                "train_points": horizontal["points"],
                "horizontal_inlier_percent": 100 * horizontal["inlier_fraction"],
                "horizontal_median_residual_m": horizontal["median_residual_m"],
                "horizontal_p90_residual_m": horizontal["p90_residual_m"],
                "free_plane_tilt_deg": free["tilt_from_virtual_lidar_xy_deg"],
                "free_plane_median_residual_m": free["median_residual_m"],
                "free_plane_p90_residual_m": free["p90_residual_m"],
            }
        )
    return rows

def evaluate_road_levels(
    info: Mapping[str, Any],
    signature_to_camera: Mapping[str, str],
    planes: Mapping[str, Mapping[str, Any]],
    *,
    split: str,
    classes: Sequence[str] = ("Pedestrian", "Cyclist", "Car"),
) -> pd.DataFrame:
    points = collect_gt_bottom_points(info, signature_to_camera, classes=classes)
    rows: list[dict[str, Any]] = []
    for camera_id, per_class in points.items():
        z0 = float(planes[camera_id]["horizontal"]["z0"])
        for class_name, class_points in per_class.items():
            array = np.asarray(class_points, dtype=np.float64)
            residuals = np.abs(array[:, 2] - z0)
            rows.append(
                {
                    "split": split,
                    "camera_id": camera_id,
                    "class": class_name,
                    "objects": len(array),
                    "median_residual_m": float(np.median(residuals)),
                    "p90_residual_m": float(np.quantile(residuals, 0.9)),
                    "within_0p20m_percent": float(100 * np.mean(residuals <= 0.20)),
                }
            )
    return pd.DataFrame(rows)

def _is_kitti_moderate(instance: Mapping[str, Any]) -> bool:
    bbox = np.asarray(instance["bbox"], dtype=np.float64)
    height = float(bbox[3] - bbox[1])
    return (
        height > 25.0
        and int(instance.get("occluded", 0)) <= 1
        and float(instance.get("truncated", 0.0)) <= 0.30
    )

def analyze_imvoxelnet_range(
    val_info: Mapping[str, Any],
    signature_to_camera: Mapping[str, str],
    *,
    limit_range: np.ndarray = IMVOXELNET_RANGE,
) -> dict[str, pd.DataFrame]:
    """Count reference Cars whose bottom centre lies inside the model range."""

    low, high = limit_range[:3], limit_range[3:]
    label_to_name = category_name_by_label(val_info)
    object_rows: list[dict[str, Any]] = []
    boundary_names = ("x_min", "y_min", "z_min", "x_max", "y_max", "z_max")
    for sample in val_info["data_list"]:
        camera_id = signature_to_camera[calibration_signature(sample)]
        for instance in sample.get("instances", []):
            if instance_class_name(instance, label_to_name) != "Car":
                continue
            centre = instance_bottom_in_lidar(instance, sample)
            lower_ok = centre > low
            upper_ok = centre < high
            inside = bool(lower_ok.all() and upper_ok.all())
            violations = [
                boundary_names[index]
                for index, violated in enumerate(
                    np.r_[~lower_ok, ~upper_ok]
                )
                if violated
            ]
            object_rows.append(
                {
                    "camera_id": camera_id,
                    "sample_idx": sample["sample_idx"],
                    "x": centre[0],
                    "y": centre[1],
                    "z": centre[2],
                    "distance_xy_m": float(np.linalg.norm(centre[:2])),
                    "moderate": _is_kitti_moderate(instance),
                    "inside": inside,
                    "violations": ";".join(violations),
                }
            )
    objects = pd.DataFrame(object_rows)
    summary_rows = []
    for subset_name, subset in (
        ("all", objects),
        ("moderate", objects[objects["moderate"]]),
    ):
        summary_rows.append(
            {
                "subset": subset_name,
                "objects": len(subset),
                "inside": int(subset["inside"].sum()),
                "outside": int((~subset["inside"]).sum()),
                "inside_percent": float(100 * subset["inside"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)

    distance_bins = [0.0, 30.0, 50.0, 70.0, 100.0, np.inf]
    distance_labels = ["0-30", "30-50", "50-70", "70-100", ">=100"]
    objects["distance_bin"] = pd.cut(
        objects["distance_xy_m"],
        bins=distance_bins,
        labels=distance_labels,
        right=False,
    )

    # Keep the same two populations as in the summary.  The main KITTI
    # results use the moderate subset, whereas the full set is useful for
    # describing the geometry of the complete validation split.  Earlier
    # versions aggregated the detailed tables only over all objects, which
    # made the range audit harder to compare with AP40 moderate.
    boundary_rows: list[dict[str, Any]] = []
    distance_parts: list[pd.DataFrame] = []
    camera_parts: list[pd.DataFrame] = []
    for subset_name, subset in (
        ("all", objects),
        ("moderate", objects[objects["moderate"]]),
    ):
        outside = subset[~subset["inside"]]
        for boundary in boundary_names:
            boundary_rows.append(
                {
                    "subset": subset_name,
                    "boundary": boundary,
                    # One object may violate more than one boundary.  These
                    # counts are diagnostic and therefore need not add up to
                    # the number of objects outside the volume.
                    "objects": int(
                        outside["violations"]
                        .str.split(";")
                        .apply(lambda value: boundary in value)
                        .sum()
                    ),
                }
            )

        by_distance_part = (
            subset.groupby("distance_bin", observed=False)
            .agg(
                objects=("inside", "size"),
                inside=("inside", "sum"),
                inside_percent=("inside", lambda value: 100 * value.mean()),
            )
            .reset_index()
        )
        by_distance_part.insert(0, "subset", subset_name)
        distance_parts.append(by_distance_part)

        by_camera_part = (
            subset.groupby("camera_id")
            .agg(
                objects=("inside", "size"),
                inside=("inside", "sum"),
                inside_percent=("inside", lambda value: 100 * value.mean()),
            )
            .reset_index()
        )
        by_camera_part.insert(0, "subset", subset_name)
        camera_parts.append(by_camera_part)

    boundaries = pd.DataFrame(boundary_rows)
    by_distance = pd.concat(distance_parts, ignore_index=True)
    by_camera = pd.concat(camera_parts, ignore_index=True)
    return {
        "objects": objects,
        "summary": summary,
        "boundaries": boundaries,
        "by_distance": by_distance,
        "by_camera": by_camera,
    }

def save_range_tables(tables: Mapping[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"imvoxelnet_range_{name}.csv", index=False)

def audit_variant_info(
    original: Mapping[str, Any],
    changed: Mapping[str, Any],
    variant: Mapping[str, Any],
) -> dict[str, Any]:
    if len(original["data_list"]) != len(changed["data_list"]):
        raise AssertionError("Variant changed dataset length")
    max_consistency_error = 0.0
    projection_shifts: list[np.ndarray] = []
    test_points = np.array(
        [[20.0, 0.0, -1.5], [40.0, 5.0, -1.5], [60.0, -10.0, -1.5]]
    )
    for source, target in zip(original["data_list"], changed["data_list"]):
        if source["sample_idx"] != target["sample_idx"]:
            raise AssertionError("Variant changed sample order")
        if image_record(source)["img_path"] != image_record(target)["img_path"]:
            raise AssertionError("Variant changed image path")
        if source.get("instances") != target.get("instances"):
            raise AssertionError("Variant changed ground-truth annotations")
        cam2img, lidar2cam = camera_matrices(target)
        lidar2img = _matrix(
            image_record(target)["lidar2img"], (4, 4), "lidar2img"
        )
        error = float(np.max(np.abs(lidar2img - cam2img @ lidar2cam)))
        max_consistency_error = max(max_consistency_error, error)
        original_lidar2img = _matrix(
            image_record(source)["lidar2img"], (4, 4), "original lidar2img"
        )
        before, before_depth = project_points(original_lidar2img, test_points)
        after, after_depth = project_points(lidar2img, test_points)
        valid = (before_depth > 0) & (after_depth > 0)
        if valid.any():
            projection_shifts.extend(after[valid] - before[valid])
    if max_consistency_error > 1e-7:
        raise AssertionError(f"Inconsistent calibration matrices: {max_consistency_error}")
    shifts = np.asarray(projection_shifts, dtype=np.float64)
    return {
        "variant": dict(variant),
        "frames": len(changed["data_list"]),
        "max_lidar2img_composition_error": max_consistency_error,
        "median_pixel_shift_u": float(np.median(shifts[:, 0])) if len(shifts) else None,
        "median_pixel_shift_v": float(np.median(shifts[:, 1])) if len(shifts) else None,
        "median_pixel_shift_norm": float(np.median(np.linalg.norm(shifts, axis=1)))
        if len(shifts)
        else None,
    }
