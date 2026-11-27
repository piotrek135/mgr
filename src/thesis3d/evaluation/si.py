"""Stability Index on saved SPD predictions; no detector or tracker execution."""
import time
import numpy as np
from thesis3d.io import read_json, write_json, write_csv
from thesis3d.evaluation.si_core import (
    adjacent_pairs, components, evaluate_pair, gt_frame, load_official, prediction_frame,
)

CLASSES = {"smoke": ["Pedestrian", "Cyclist", "Car"], "imvoxelnet": ["Car"]}
COMPONENTS = ("SI", "confidence", "localization", "extent", "heading",
              "SI_upstream_unclipped", "confidence_upstream_unclipped")

def evaluate(model, variant, source, annotation, destination, upstream, expected_frames=3441):
    import mmengine

    start = time.perf_counter()
    infos = mmengine.load(annotation)["data_list"]
    predictions = mmengine.load(source)
    if len(infos) != expected_frames or len(predictions) != len(infos):
        raise ValueError(f"Expected exactly {expected_frames} evaluation frames")
    pairs = adjacent_pairs(infos)
    gt = [gt_frame(sample, CLASSES[model]) for sample in infos]
    # A frame's full prediction list is converted once, including empty lists.
    pred = [prediction_frame(item, sample, model) for item, sample in zip(predictions, infos)]
    del predictions
    collected, identifiers = [], []
    for number, (previous, current) in enumerate(pairs, 1):
        values = evaluate_pair(upstream, gt[previous], gt[current], pred[previous], pred[current], CLASSES[model])
        if values:
            collected.append(values)
            for name, identity in values["keys"]:
                identifiers.append({"previous_sample_idx": previous, "current_sample_idx": current,
                    "previous_frame_id": str(infos[previous]["frame_id"]),
                    "current_frame_id": str(infos[current]["frame_id"]),
                    "sequence_id": str(infos[current]["sequence_id"]),
                    "camera_key": str(infos[current]["camera_key"]),
                    "segment_id": str(infos[current]["segment_id"]),
                    "dt_s": (int(infos[current]["timestamp_us"]) - int(infos[previous]["timestamp_us"])) / 1e6,
                    "class": name, "gt_track_id": identity})
        if number % 250 == 0 or number == len(pairs):
            print(f"SI {model}/{variant}: frame pairs {number}/{len(pairs)}", flush=True)
    if not collected:
        raise ValueError("No eligible GT pairs. Review identity metadata; never report zero SI for an empty population.")
    names = ["previous_gt", "current_gt", "previous_det", "current_det",
             "previous_score", "current_score", "names"]
    paired = {name: np.concatenate([part[name] for part in collected]) for name in names}
    used = (paired["previous_score"] > 0) | (paired["current_score"] > 0)
    retained = {name: value[used] for name, value in paired.items()}
    if np.any(used):
        scores, span = components(upstream, retained)
        if not all(np.isfinite(value).all() for value in scores.values()):
            raise ValueError("Non-finite SI. No result committed.")
        for name in ("SI", "confidence", "localization", "extent", "heading"):
            if np.any(scores[name] < -1e-5) or np.any(scores[name] > 1 + 1e-5):
                raise ValueError(f"Unexpected paper SI component range: {name}")
    else:
        scores, span = {name: np.array([]) for name in COMPONENTS}, None
    all_scores = {name: np.full(len(used), np.nan) for name in COMPONENTS}
    for name, value in scores.items():
        all_scores[name][used] = value
    rows = []
    for name in CLASSES[model]:
        mask = paired["names"] == name
        selected = mask & used
        both = mask & (paired["previous_score"] > 0) & (paired["current_score"] > 0)
        row = {"model": model, "variant": variant, "class": name, "frames": len(infos),
               "eligible_GT_pairs": int(mask.sum()), "evaluated_pairs": int(selected.sum()),
               "both_detected_pairs": int(both.sum()), "one_missing_pairs": int(selected.sum()-both.sum()),
               "both_missing_excluded_pairs": int((mask & ~used).sum()),
               "evaluated_pair_percent": 100 * float(selected.sum()) / int(mask.sum()) if mask.any() else None,
               "confidence_quantile_span": span,
               "confidence_clipped_pairs": int((selected & (all_scores["confidence_upstream_unclipped"] < 0)).sum())}
        row.update({f"{component}_percent": float(100 * all_scores[component][selected].mean())
                    if selected.any() else None for component in COMPONENTS})
        rows.append(row)
    detailed = []
    for i, identity in enumerate(identifiers):
        detailed.append({**identity, "previous_score": float(paired["previous_score"][i]),
                         "current_score": float(paired["current_score"][i]),
                         "included_in_SI": bool(used[i]),
                         **{name: float(all_scores[name][i]) if used[i] else None for name in COMPONENTS}})
    write_csv(destination / "pairs.csv", detailed)
    write_csv(destination / "summary.csv", rows)
    write_json(destination / "summary.json", {"rows": rows, "seconds": time.perf_counter()-start,
               "eligible_frame_pairs": len(pairs), "protocol": "published SI functions adapted to SPD; see notebook 03 and THIRD_PARTY.md"})
    print(f"Complete {model}/{variant}: {time.perf_counter()-start:.1f}s", flush=True)
    return rows

