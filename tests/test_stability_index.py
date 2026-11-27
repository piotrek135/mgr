"""Synthetic checks only; no saved research predictions are read."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch



import importlib.util
if any(importlib.util.find_spec(name) is None for name in ('torch', 'mmcv', 'shapely')):
    raise unittest.SkipTest('SI numerical tests require the optional research environment')

import numpy as np
import torch
from shapely.geometry import Polygon

from thesis3d.evaluation.si_core import (adjacent_pairs, centre_boxes, components,
                                  confidence_component, evaluate_pair, gt_frame,
                                  iou3d, load_official)


def reference_iou(first, second):
    def polygon(box):
        points = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * box[3:5] / 2
        c, s = np.cos(box[6]), np.sin(box[6])
        return Polygon(points @ np.array([[c, s], [-s, c]]) + box[:2])
    pa, pb = polygon(first), polygon(second)
    height = max(0., min(first[2]+first[5]/2, second[2]+second[5]/2) -
                 max(first[2]-first[5]/2, second[2]-second[5]/2))
    inter = pa.intersection(pb).area * height
    return inter / (np.prod(first[3:6]) + np.prod(second[3:6]) - inter)


class StabilityIndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('The author SI functions require CUDA')
        cls.upstream = load_official()

    def test_rotated_iou_independent_geometry_and_aligned_backend(self):
        rng = np.random.default_rng(20261107)
        boxes = np.c_[rng.uniform(-2, 2, (18, 3)), rng.uniform(.5, 5, (18, 3)),
                      rng.uniform(-np.pi, np.pi, 18)].astype(np.float32)
        reference = np.array([[reference_iou(a, b) for b in boxes] for a in boxes])
        gpu = torch.tensor(boxes, device="cuda")
        matrix = iou3d(gpu, gpu).cpu().numpy()
        np.testing.assert_allclose(matrix, reference, atol=3e-5, rtol=3e-5)
        other = torch.roll(gpu, 1, dims=0)
        aligned = iou3d(gpu, other, aligned=True).cpu().numpy().ravel()
        np.testing.assert_allclose(aligned, np.diag(iou3d(gpu, other).cpu().numpy()), atol=2e-6)
        cpu = iou3d(gpu.cpu(), gpu.cpu()).numpy()
        np.testing.assert_allclose(matrix, cpu, atol=3e-5, rtol=3e-5)

    def test_z_is_geometric_centre_and_nonoverlap_is_zero(self):
        a = torch.tensor([[0., 0., 0., 4., 2., 2., .4]], device="cuda")
        b = a.clone(); b[:, 2] += 1
        self.assertAlmostEqual(float(iou3d(a, b)), 1/3, places=5)
        b[:, 2] = 3
        self.assertEqual(float(iou3d(a, b)), 0.)
        self.assertEqual(tuple(iou3d(a[:0], b).shape), (0, 1))

    def test_camera_lidar_centre_conversion_and_world_transform(self):
        # Camera axes: X right, Y down, Z forward. LiDAR: X forward, Y left, Z up.
        l2c = np.array([[0., -1., 0., 0.], [0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]])
        world = np.eye(4); world[:3, 3] = [5, 6, 7]
        lidar = centre_boxes([[10, 2, 0, 4, 2, 2, 0]], "LiDARInstance3DBoxes", l2c, world)
        camera = centre_boxes([[-2, 0, 10, 4, 2, 2, -np.pi/2]], "CameraInstance3DBoxes", l2c, world)
        np.testing.assert_allclose(lidar, [[15, 8, 8, 4, 2, 2, 0]], atol=1e-7)
        np.testing.assert_allclose(camera, lidar, atol=1e-7)

    def test_segments_and_irregular_time(self):
        def frame(i, stamp, camera="a", segment="s"):
            return dict(sample_idx=i, timestamp_us=stamp, sequence_id="q", camera_key=camera, segment_id=segment)
        infos = [frame(0, 0), frame(1, 100000), frame(2, 350000), frame(3, 400000, segment="b"),
                 frame(4, 450000, camera="b", segment="c")]
        self.assertEqual(adjacent_pairs(infos), [(0, 1), (1, 2)])
        with self.assertRaises(ValueError):
            adjacent_pairs([frame(0, 0), frame(1, 600000)])
        with self.assertRaises(ValueError):
            adjacent_pairs([frame(0, 0), frame(1, 0)])

    def test_original_matching_empty_predictions_and_dummy_threshold(self):
        gt = np.array([[0., 0., 0., 4., 2., 2., 0.]])
        match = self.upstream.align_det_and_gt_by_hungarian
        boxes, scores = match(np.empty((0, 7)), np.array([]), np.array([], dtype=str),
                              gt, np.array(["Car"]), ["Car"])
        np.testing.assert_array_equal(boxes, gt)
        np.testing.assert_array_equal(scores, [0.])
        remote = gt.copy(); remote[:, 0] = 100
        boxes, scores = match(remote, np.array([.9]), np.array(["Car"]), gt, np.array(["Car"]), ["Car"])
        np.testing.assert_array_equal(boxes, gt)
        self.assertEqual(scores[0], 0.)
        boxes, scores = match(gt, np.array([.9]), np.array(["Pedestrian"]), gt, np.array(["Car"]), ["Car"])
        self.assertEqual(scores[0], 0.)

    def test_perfect_moving_rotating_object_has_unit_stability(self):
        previous = np.array([[10., 1., 2., 4., 2., 1.5, -.3], [20., 2., 2., 4., 2., 1.5, .4]])
        current = previous.copy(); current[:, 0] += 3; current[:, 6] += .2
        values = dict(previous_gt=previous, current_gt=current, previous_det=previous.copy(),
                      current_det=current.copy(), previous_score=np.array([.4, .9]), current_score=np.array([.4, .9]))
        result, _ = components(self.upstream, values)
        for name in ("SI", "confidence", "localization", "extent", "heading"):
            np.testing.assert_allclose(result[name], 1., atol=2e-5)

    def test_directed_heading_pi_is_not_silently_treated_as_axis(self):
        gt = np.array([[0., 0., 0., 4., 2., 2., 0.], [10., 0., 0., 4., 2., 2., 0.]])
        det = gt.copy(); det[:, 6] = np.pi
        result, _ = components(self.upstream, dict(previous_gt=gt, current_gt=gt,
            previous_det=gt, current_det=det, previous_score=np.array([.4, .9]), current_score=np.array([.4, .9])))
        np.testing.assert_array_equal(result["heading"], 0.)

    def test_paper_confidence_clipping_and_constant_scores(self):
        clipped, raw, span = confidence_component(np.array([.5, .5]), np.array([.5, 1.]))
        self.assertEqual(span, 0.)
        np.testing.assert_array_equal(clipped, [1., 0.])
        self.assertLess(raw[1], 0.)

    def test_class_is_part_of_identity_and_missing_both_is_visible(self):
        boxes = np.array([[0., 0., 0., 4., 2., 2., 0.], [10., 0., 0., 1., 1., 2., 0.]])
        gt = dict(identities=[("Car", "1"), ("Pedestrian", "1")], boxes=boxes, names=np.array(["Car", "Pedestrian"]))
        pred = dict(boxes=np.empty((0, 7)), scores=np.array([]), names=np.array([], dtype=str))
        result = evaluate_pair(self.upstream, gt, gt, pred, pred, ["Car", "Pedestrian"])
        self.assertEqual(len(result["keys"]), 2)
        np.testing.assert_array_equal(result["current_score"], 0.)
        np.testing.assert_array_equal(result["previous_score"], 0.)

    def test_invalid_gt_identity_rejected(self):
        sample = dict(instances=[dict(bbox_label=2, track_id="a", valid_for_temporal_gt_analysis=True)] * 2)
        with self.assertRaises(ValueError):
            gt_frame(sample, ["Car"])

    def test_synthetic_end_to_end_export_resume_and_report(self):
        import mmengine
        from mmdet3d.structures import LiDARInstance3DBoxes
        from thesis3d.evaluation import si as runner
        from thesis3d.evaluation.cache import saved_evaluation
        l2c = np.array([[0., -1., 0., 0.], [0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]])
        infos, predictions = [], []
        for i in range(6):
            meta = dict(sample_idx=i, frame_id=str(i), sequence_id="synthetic", camera_key="a",
                        segment_id="one", timestamp_us=i*100000)
            sample = {**meta, "images": {"CAM2": {"lidar2cam": l2c}}, "local_world_from_lidar": np.eye(4),
                      "instances": [{"bbox_label": 2, "bbox_3d": [-2., 0., 10.+i, 4., 2., 2., -np.pi/2],
                                     "track_id": "1", "valid_for_temporal_gt_analysis": True}]}
            # Empty frame exercises zero-score fallback and both-missing exclusion.
            boxes = np.array([]).reshape(0, 7) if i in (2, 3) else np.array([[10.+i, 2., 0., 4., 2., 2., 0.]])
            prediction = {**meta, "pred_instances_3d": {
                "bboxes_3d": LiDARInstance3DBoxes(torch.tensor(boxes, dtype=torch.float32)),
                "scores_3d": torch.tensor([.4+i*.05] * len(boxes)),
                "labels_3d": torch.zeros(len(boxes), dtype=torch.int64)}}
            infos.append(sample); predictions.append(prediction)
        with tempfile.TemporaryDirectory(prefix="si_synthetic_") as temporary:
            root = Path(temporary)
            annotation, pred = root / "infos.pkl", root / "predictions.pkl"
            mmengine.dump({"data_list": infos}, annotation)
            mmengine.dump(predictions, pred)
            destination = root / 'result'
            def compute():
                rows = runner.evaluate('imvoxelnet', 'T0', pred, annotation, destination,
                                       self.upstream, expected_frames=6)
                self.assertEqual(rows[0]['eligible_GT_pairs'], 5)
                self.assertEqual(rows[0]['evaluated_pairs'], 4)
                self.assertEqual(rows[0]['both_missing_excluded_pairs'], 1)
                return [destination / name for name in ('summary.csv', 'summary.json', 'pairs.csv')]
            inputs = {'predictions': pred, 'annotations': annotation}
            outputs = saved_evaluation(destination, inputs, {'synthetic': True}, compute)
            with patch.object(mmengine, 'load', side_effect=AssertionError('unexpected reload')):
                self.assertEqual(outputs, saved_evaluation(destination, inputs, {'synthetic': True}, compute))
            with (destination / 'pairs.csv').open('a') as stream:
                stream.write('corrupt')
            with self.assertRaises(ValueError):
                saved_evaluation(destination, inputs, {'synthetic': True}, compute)


if __name__ == "__main__":
    unittest.main(verbosity=2)
