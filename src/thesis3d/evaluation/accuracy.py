"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations

from collections import Counter

import numpy as np

from thesis3d.evaluation.matching import box_iou, canonical, project_predictions

from thesis3d.tracking.coordinates import axis_error, gated_assignment, native_to_common

VARIANTS = ("T0", "ST")

def q(values, quantile=.5):
    return float(np.quantile(values, quantile)) if len(values) else None

def summarize(observations, classes, gt_counts):
    rows = []
    for class_id, name in classes.items():
        selected = [o for o in observations if o["class_id"] == class_id]
        for variant in VARIANTS:
            errors = np.asarray([o["boxes"][variant] - o["gt"] for o in selected]).reshape(-1, 7)
            rows.append({"class": name, "variant": variant, "gt_objects": gt_counts[class_id],
                "matched_observations": len(selected),
                "matched_gt_percent": 100 * len(selected) / gt_counts[class_id] if gt_counts[class_id] else None,
                "BEV_error_median_m": q(np.linalg.norm(errors[:, :2], axis=1)),
                "BEV_error_P90_m": q(np.linalg.norm(errors[:, :2], axis=1), .9),
                "3D_error_median_m": q(np.linalg.norm(errors[:, :3], axis=1)),
                "dimensions_MAE_median_m": q(np.abs(errors[:, 3:6]).mean(axis=1)),
                "axis_yaw_error_median_deg": q(np.abs(axis_error(errors[:, 6])) * 180 / np.pi)})
    return rows

def run_diagnostics(paths, annotation, model, rules, destination):
    import mmengine
    from thesis3d.io import write_csv as save_csv

    destination.mkdir(parents=True, exist_ok=True)
    predictions = {v: mmengine.load(path) for v, path in paths.items()}
    infos = mmengine.load(annotation)["data_list"]
    if any(len(items) != len(infos) for items in predictions.values()):
        raise ValueError("Diagnostic frame counts differ")
    classes = {0: "Pedestrian", 2: "Car"} if model == "smoke" else {2: "Car"}
    independent_counts, gt_counts, pred_counts = Counter(), Counter(), Counter()
    observations = []
    for index, sample in enumerate(infos):
        gt = sample["instances"]
        for obj in gt:
            if obj["bbox_label"] in classes:
                gt_counts[obj["bbox_label"]] += 1
        gt_boxes = native_to_common(np.asarray([obj["bbox_3d"] for obj in gt], dtype=float).reshape(-1, 7),
            "CameraInstance3DBoxes", np.asarray(sample["images"]["CAM2"]["lidar2cam"], dtype=float),
            np.asarray(sample["local_world_from_lidar"], dtype=float))
        matches, common_boxes = {}, {}
        for variant, items in predictions.items():
            item = items[index]
            if item["sample_idx"] != index or item["frame_id"] != sample["frame_id"]:
                raise ValueError("Diagnostic frame order mismatch")
            pred = item["pred_instances_3d"]
            scores = pred["scores_3d"].detach().cpu().numpy()
            native_labels = pred["labels_3d"].detach().cpu().numpy()
            labels = native_labels if model == "smoke" else np.full(len(native_labels), 2, dtype=int)
            rectangles, valid = project_predictions(item, sample)
            common_boxes[variant] = canonical(item, sample)
            frame_matches = {}
            for class_id in classes:
                p_indices = np.flatnonzero(valid & (labels == class_id) & (scores >= rules["matching_score"]))
                g_indices = [j for j, o in enumerate(gt) if o["bbox_label"] == class_id]
                pred_counts[variant, class_id] += len(p_indices)
                if not len(p_indices) or not g_indices:
                    continue
                iou = box_iou(rectangles[p_indices], [gt[j]["bbox"] for j in g_indices])
                for p, g in gated_assignment(1 - iou, iou >= rules["matching_2d_iou"]):
                    det_index, gt_index = int(p_indices[p]), g_indices[g]
                    frame_matches[gt_index] = det_index
                    independent_counts[variant, class_id] += 1
            matches[variant] = frame_matches
        common_gt = set.intersection(*(set(matches[v]) for v in VARIANTS))
        for g in sorted(common_gt):
            boxes = {v: common_boxes[v][matches[v][g]] for v in VARIANTS}
            observations.append({"class_id": gt[g]["bbox_label"], "gt": gt_boxes[g], "boxes": boxes})
        if (index + 1) % 250 == 0 or index + 1 == len(infos):
            print(f"Common-population diagnostics: {index+1}/{len(infos)}", flush=True)
    rows = summarize(observations, classes, gt_counts)
    coverage = [{"class": name, "variant": variant, "raw_gt_annotations": gt_counts[c],
                 "valid_projected_predictions_score_ge_01": pred_counts[variant, c],
                 "independently_matched_observations": independent_counts[variant, c],
                 "common_matched_observations": sum(o["class_id"] == c for o in observations),
                 "independent_matched_gt_percent": 100*independent_counts[variant, c]/gt_counts[c] if gt_counts[c] else None}
                for c, name in classes.items() for variant in VARIANTS]
    paths_out = []
    for filename, values in (("parameter_accuracy.csv", rows), ("coverage.csv", coverage)):
        path = destination / filename
        save_csv(path, values); paths_out.append(path)
    return paths_out
