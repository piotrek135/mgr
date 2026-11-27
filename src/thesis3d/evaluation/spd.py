"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations

import copy

import json

from pathlib import Path

import numpy as np

import torch

import mmengine

from mmengine.logging import MMLogger

from mmdet3d.evaluation.metrics import KittiMetric

from mmdet3d.registry import METRICS

UNLIMITED_RANGE = [-1e9, -1e9, -1e9, 1e9, 1e9, 1e9]

def truncation_exclusion_marker(code):
    if float(code) not in (0., 1., 2.):
        raise ValueError(f"Unknown source truncation code: {code}")
    return 0. if int(code) == 0 else 1.

def annotate_protocol(sample):
    """Preserve raw codes; all boxes/IDs/order remain unchanged."""
    for obj in sample["instances"]:
        raw = int(obj.get("source_truncated_state", obj["truncated"]))
        obj["source_truncated_state"] = raw
        obj["source_occluded_state"] = int(obj.get("source_occluded_state", obj["occluded"]))
        obj["truncated"] = truncation_exclusion_marker(raw)
        obj["truncation_field_is_exclusion_marker"] = True
    return sample

def inside_distance(points, distance_max):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return (points[:, 0] >= 0) & (points[:, 0] < distance_max)

@METRICS.register_module()
class SPDNonTruncatedMetric(KittiMetric):
    def __init__(self, *args, distance_max=None, **kwargs):
        self.distance_max = distance_max
        kwargs["pcd_limit_range"] = UNLIMITED_RANGE
        super().__init__(*args, **kwargs)

    def convert_annos_to_kitti_annos(self, data_infos):
        data_infos = copy.deepcopy(data_infos)
        for sample in data_infos["data_list"]:
            inverse = np.linalg.inv(np.asarray(sample["images"]["CAM2"]["lidar2cam"], dtype=float))
            for obj in sample["instances"]:
                if "source_truncated_state" not in obj:
                    raise ValueError("V2 metric requires explicit source truncation codes")
                obj["truncated"] = truncation_exclusion_marker(obj["source_truncated_state"])
                obj["occluded"] = obj["source_occluded_state"]
                if self.distance_max is not None:
                    centre = inverse[:3, :3] @ np.asarray(obj["bbox_3d"][:3]) + inverse[:3, 3]
                    if not inside_distance([centre], self.distance_max)[0]:
                        # Preserve ignored GT, do not silently delete annotations.
                        obj["occluded"] = 99
        return super().convert_annos_to_kitti_annos(data_infos)

    def compute_metrics(self, results):
        if self.distance_max is not None:
            infos = mmengine.load(self.ann_file)["data_list"]
            results = copy.deepcopy(results)
            for result in results:
                sample = infos[result["sample_idx"]]
                pred = result["pred_instances_3d"]
                boxes = pred["bboxes_3d"]
                positions = boxes.tensor[:, :3].detach().cpu().numpy()
                if type(boxes).__name__ == "CameraInstance3DBoxes":
                    inverse = np.linalg.inv(np.asarray(sample["images"]["CAM2"]["lidar2cam"], dtype=float))
                    positions = positions @ inverse[:3, :3].T + inverse[:3, 3]
                elif type(boxes).__name__ != "LiDARInstance3DBoxes":
                    raise TypeError(type(boxes))
                keep = torch.as_tensor(inside_distance(positions, self.distance_max))
                for key, value in list(pred.items()):
                    pred[key] = value[keep]
        return super().compute_metrics(results)

def evaluate_saved(predictions_path, ann_file, classes, metrics_path, distance_max=None):
    predictions = mmengine.load(predictions_path)
    results = [{"sample_idx": int(item["sample_idx"]),
                "pred_instances_3d": {key: value.to("cpu") if hasattr(value, "to") else value
                                      for key, value in item["pred_instances_3d"].items()}}
               for item in predictions]
    MMLogger.get_instance("spd_v2_evaluation")
    metric = SPDNonTruncatedMetric(ann_file=str(ann_file), metric="bbox", distance_max=distance_max)
    metric.dataset_meta = {"classes": tuple(classes)}
    metrics = {f"Kitti metric/{k}": float(v) for k, v in metric.compute_metrics(results).items()}
    Path(metrics_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
