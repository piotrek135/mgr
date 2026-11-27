"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations


from collections import Counter

import copy









import time

import numpy as np

def to_simpletrack(boxes, scores):
    """Common bottom [x,y,z,l,w,h,yaw] -> centre [x,y,z,yaw,l,w,h,s]."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 7)
    scores = np.asarray(scores, dtype=float)
    if len(boxes) != len(scores) or not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid detection arrays")
    if (boxes[:, 3:6] <= 0).any():
        raise ValueError("Non-positive detection dimensions")
    result = np.c_[boxes[:, :3], boxes[:, 6], boxes[:, 3:6], scores]
    result[:, 2] += boxes[:, 5] / 2
    return result

def from_simpletrack(values):
    values = np.asarray(values, dtype=float).reshape(-1, 8)
    boxes = np.c_[values[:, :3], values[:, 4:7], values[:, 3]]
    boxes[:, 2] -= boxes[:, 5] / 2
    if not np.isfinite(values).all() or (boxes[:, 3:6] <= 0).any():
        raise ValueError("SimpleTrack returned invalid geometry")
    return boxes, values[:, 7]

def frame_metadata(sample):
    """Explicit whitelist: no annotations, GT identities or future observations."""
    return {**{k: sample[k] for k in ("sample_idx", "frame_id", "sequence_id", "camera_key", "segment_id", "timestamp_us")},
            "lidar2cam": np.asarray(sample["images"]["CAM2"]["lidar2cam"], dtype=float),
            "common_from_lidar": np.asarray(sample["local_world_from_lidar"], dtype=float)}

def process_frames(predictions, metadata, classes, configs, max_gap=.5, progress=True):
    import torch
    from mot_3d.mot import MOTModel
    from mot_3d.frame_data import FrameData
    from mot_3d.data_protos import BBox, Validity
    from thesis3d.tracking.coordinates import native_to_common, common_to_native

    if len(predictions) != len(metadata):
        raise ValueError("Frame count mismatch")
    outputs, trace, frame_counts = [], [], []
    trackers, previous_key, previous_time, origin = {}, None, None, None
    seen_segments, identifiers = set(), {}
    next_id, start = 1, time.monotonic()
    for index, (item, meta) in enumerate(zip(predictions, metadata)):
        for field in ("sample_idx", "frame_id", "sequence_id", "camera_key", "segment_id", "timestamp_us"):
            if item[field] != meta[field]:
                raise ValueError(f"Prediction/metadata mismatch: {index}/{field}")
        if int(meta["sample_idx"]) != index:
            raise ValueError("Frames are not ordered by contiguous sample_idx")
        key = tuple(str(meta[k]) for k in ("sequence_id", "camera_key", "segment_id"))
        stamp = int(meta["timestamp_us"])
        if key != previous_key:
            if key in seen_segments:
                raise ValueError("A closed segment reappeared: wrong input order")
            seen_segments.add(key)
            trackers = {name: MOTModel(copy.deepcopy(configs[name])) for name in classes}
            previous_time, origin, previous_key = None, stamp, key
        if previous_time is not None and not 0 < (stamp - previous_time) / 1e6 <= max_gap + 1e-6:
            raise ValueError(f"Time discontinuity within segment: {index}")
        previous_time = stamp
        common = meta["common_from_lidar"]
        if common.shape != (4, 4) or not np.isfinite(common).all() or abs(np.linalg.det(common[:3, :3])) < .5:
            raise ValueError("Invalid common coordinate transform")
        pred = item["pred_instances_3d"]
        original = pred["bboxes_3d"].to("cpu")
        kind = type(original).__name__
        labels = pred["labels_3d"].detach().cpu().numpy()
        scores = pred["scores_3d"].detach().cpu().numpy()
        if np.any(labels < 0) or np.any(labels >= len(classes)):
            raise ValueError("Unexpected detector class index")
        boxes = native_to_common(original.tensor.numpy(), kind, meta["lidar2cam"], common)
        arrays = to_simpletrack(boxes, scores)
        out_boxes, out_scores, out_labels, out_ids = [], [], [], []
        returned, emitted = Counter(), Counter()
        for label, name in enumerate(classes):
            selected = np.flatnonzero(labels == label)
            data = FrameData(dets=[a.copy() for a in arrays[selected]], ego=np.eye(4), pc=None,
                             det_types=[name] * len(selected), time_stamp=(stamp - origin) / 1e6,
                             aux_info={"is_key_frame": True})
            for bbox, local_id, state, det_type in trackers[name].frame_mot(data):
                if det_type != name:
                    raise ValueError("Tracker class changed")
                returned[state] += 1
                values = BBox.bbox2array(bbox)
                bottom, confidence = from_simpletrack([values])
                identity_key = (key, name, int(local_id))
                if identity_key not in identifiers:
                    identifiers[identity_key], next_id = next_id, next_id + 1
                identity = identifiers[identity_key]
                valid = bool(Validity.valid(state))
                trace.append({"sample_idx": index, "frame_id": meta["frame_id"], "sequence_id": key[0],
                    "camera_key": key[1], "segment_id": key[2], "timestamp_us": stamp, "class": name,
                    "track_id": identity, "upstream_local_id": int(local_id), "state": state,
                    "emitted": valid, "score": float(confidence[0]),
                    **{k: float(v) for k, v in zip(("x", "y", "z", "l", "w", "h", "yaw"), bottom[0])}})
                if valid:
                    emitted[state] += 1
                    out_boxes.append(bottom[0]); out_scores.append(confidence[0])
                    out_labels.append(label); out_ids.append(identity)
        common_output = np.asarray(out_boxes, dtype=float).reshape(-1, 7)
        native = common_to_native(common_output, kind, meta["lidar2cam"], common)
        result = copy.copy(item)
        result["pred_instances_3d"] = {"bboxes_3d": original.new_box(native),
            "scores_3d": torch.tensor(out_scores, dtype=torch.float32),
            "labels_3d": torch.tensor(out_labels, dtype=torch.long), "track_ids": torch.tensor(out_ids, dtype=torch.long)}
        if len(set(out_ids)) != len(out_ids):
            raise AssertionError("Duplicate emitted track ID in a frame")
        outputs.append(result)
        frame_counts.append({"sample_idx": index, "input_detections": len(boxes),
            "input_score_ge_01": int((scores >= .1).sum()), "returned_track_states": sum(returned.values()),
            "emitted_tracks": len(out_boxes)})
        if progress and ((index + 1) % 100 == 0 or index + 1 == len(metadata)):
            elapsed = time.monotonic() - start
            print(f"SimpleTrack: {index+1}/{len(metadata)}, elapsed={elapsed:.1f}s, ETA={elapsed/(index+1)*(len(metadata)-index-1):.1f}s", flush=True)
    return outputs, trace, frame_counts
