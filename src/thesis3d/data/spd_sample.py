"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations


import copy




import math

import pickle


from collections import defaultdict, deque


import numpy as np

from thesis3d.data.coordinates import (
    CLASS_MAP, annotation_to_level_box, level_box_corners, level_calibration,
    local_world_alignment, project, source_corners, source_path,
    world_transform,
)
from thesis3d.io import read_json

CATEGORIES = {name: i for i, name in enumerate(
    ("Pedestrian", "Cyclist", "Car", "Van", "Truck", "Person_sitting", "Tram", "Misc"))}
CATEGORIES['Other'] = -1

EXTRA_META_KEYS = ("frame_id", "sequence_id", "timestamp_us", "segment_id", "tracking_frame",
                   "world_from_lidar", "local_world_from_lidar", "camera_key")

def geometry_key(label, box):
    return int(label), np.asarray(box, dtype=np.float32).tobytes()

def make_sample(record, manifest_row, root, excluded_gt, reference_world, fov_builder):
    intrinsic = read_json(source_path(root, record["calib_camera_intrinsic_path"]))
    extrinsic = read_json(source_path(root, record["calib_virtuallidar_to_camera_path"]))
    original, P, lidar2cam, stats = level_calibration(intrinsic, extrinsic)
    world = world_transform(read_json(source_path(root, record["calib_virtuallidar_to_world_path"])))
    local = local_world_alignment(reference_world, world)
    width, height = int(intrinsic["width"]), int(intrinsic["height"])
    labels = read_json(source_path(root, record["label_camera_std_path"]))
    instances, names = [], []
    lookup = defaultdict(deque)
    max_corner_error, max_reprojection_error = 0., 0.
    for source_index, annotation in enumerate(labels):
        try:
            corners = source_corners(annotation)
        except (ValueError, KeyError):
            continue
        name = CLASS_MAP.get(annotation["type"], annotation["type"])
        category = CATEGORIES.get(name, -1)
        box = annotation_to_level_box(annotation, lidar2cam)
        represented = level_box_corners(box)
        expected = (np.column_stack((corners, np.ones(8))) @ lidar2cam.T)[:, :3]
        distances = np.linalg.norm(expected[:, None] - represented[None], axis=2)
        max_corner_error = max(max_corner_error, float(distances.min(axis=1).max()))
        # Do not compare points exactly on the projection horizon.
        projected = np.column_stack((corners, np.ones(8))) @ original.T
        if np.all(np.abs(projected[:, 2]) > 1e-8):
            raw_pixels, _ = project(original, corners)
            converted_pixels, _ = project(P, represented[distances.argmin(axis=1)])
            max_reprojection_error = max(max_reprojection_error,
                                        float(np.linalg.norm(raw_pixels-converted_pixels, axis=1).max()))
        gravity = box[:3].copy()
        gravity[1] -= box[4] / 2
        projected_centre = P[:3, :3] @ gravity
        if abs(projected_centre[2]) < 1e-10:
            raise ValueError(f"Object centre on horizon: frame {record['frame_id']}")
        bbox = [float(annotation["2d_box"][k]) for k in ("xmin", "ymin", "xmax", "ymax")]
        alpha = (box[6] - math.atan2(box[0], box[2]) + math.pi) % (2*math.pi) - math.pi
        track = str(annotation.get("track_id", ""))
        identity_key = (record["sequence_id"], manifest_row["camera_key"], name, track)
        instance = {
            "bbox": bbox, "bbox_label": category, "bbox_label_3d": category,
            "bbox_3d": box.tolist(), "center_2d": (projected_centre[:2]/projected_centre[2]).tolist(),
            "depth": float(projected_centre[2]),
            # Preserve the same source-code convention as the prior DAIR-I conversion.
            "truncated": float(annotation["truncated_state"]),
            "occluded": int(annotation["occluded_state"]), "alpha": float(alpha),
            "score": 0., "difficulty": -1, "num_lidar_pts": -1,
            "index": len(instances), "group_id": len(instances),
            "source_annotation_index": source_index, "track_id": track,
            "valid_for_temporal_gt_analysis": identity_key not in excluded_gt,
        }
        lookup[geometry_key(category, box)].append(instance)
        instances.append(instance)
        names.append(name)
    annotations = {
        "name": np.array(names),
        "occluded": np.array([x["occluded"] for x in instances], dtype=np.int64),
        "location": np.array([x["bbox_3d"][:3] for x in instances], dtype=np.float64).reshape(-1, 3),
        "dimensions": np.array([x["bbox_3d"][3:6] for x in instances], dtype=np.float64).reshape(-1, 3),
        "rotation_y": np.array([x["bbox_3d"][6] for x in instances], dtype=np.float64),
    }
    legacy = {"image": {"image_idx": int(record["frame_id"]), "image_shape": [height, width]},
              "calib": {"P2": P}}
    # Reuse MMDetection3D 1.4.0's FOV annotation construction, as in DAIR-I.
    camera_instances = fov_builder(legacy, annos=copy.deepcopy(annotations)) if instances else []
    for item in camera_instances:
        key = geometry_key(item["bbox_label"], item["bbox_3d"])
        if not lookup[key]:
            raise AssertionError("Could not link native camera annotation back to its source GT")
        raw = lookup[key].popleft()
        for field in ("track_id", "source_annotation_index", "valid_for_temporal_gt_analysis"):
            item[field] = raw[field]
    image = {"img_path": source_path(root, record["image_path"]).as_posix(),
             "height": height, "width": width, "cam2img": P.tolist(),
             "lidar2cam": lidar2cam.tolist(), "lidar2img": (P @ lidar2cam).tolist()}
    sample = {"sample_idx": -1, "images": {"CAM2": image}, "instances": instances,
              "cam_instances": {"CAM2": camera_instances},
              "frame_id": record["frame_id"], "sequence_id": record["sequence_id"],
              "timestamp_us": int(record["image_timestamp"]), "segment_id": manifest_row["segment_id"],
              "tracking_frame": "sequence_world", "camera_key": manifest_row["camera_key"],
              "world_from_lidar": world.tolist(), "local_world_from_lidar": local.tolist()}
    return sample, {**stats, "max_corner_error_m": max_corner_error,
                    "max_reprojection_error_px": max_reprojection_error,
                    "instances": len(instances), "camera_instances": len(camera_instances)}

def write_indices(path, items):
    items = copy.deepcopy(items)
    # KittiMetric indexes its annotation list by sample_idx: use contiguous local
    # indices, retain original filenames separately as frame_id.
    for index, item in enumerate(items):
        item["sample_idx"] = index
    payload = {"metainfo": {"categories": CATEGORIES, "dataset": "kitti", "info_version": "1.1",
                            "source_dataset": "V2X-Seq-SPD", "tracking_frame": "sequence_world"},
               "data_list": items}
    with path.open("wb") as stream:
        pickle.dump(payload, stream, protocol=4)
    return items
