"""Synthetic horizontal-control checks; no detector, training, or full AP run."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from thesis3d.artifacts import Artifacts
from thesis3d.io import read_json, repository_root, sha256, write_json

ROOT = repository_root()


@unittest.skipUnless(importlib.util.find_spec('mmdet3d'), 'Detector structures are optional')
class HorizontalControlTests(unittest.TestCase):
    def prepare(self, directory):
        import mmengine
        import numpy as np
        import torch
        from mmdet3d.structures import CameraInstance3DBoxes, LiDARInstance3DBoxes
        from thesis3d.geometry import scene

        store = Artifacts(ROOT, directory, Path(directory) / 'outputs')
        k = np.eye(4)
        k[:3, :3] = [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]]
        l2c = np.array([[0, -1, 0, 0], [0, 0, -1, 2], [1, 0, 0, 0], [0, 0, 0, 1.]])
        sample = {'sample_idx': 0, 'images': {'CAM2': {
            'img_path': 'training/image_2/000000.jpg', 'cam2img': k, 'lidar2cam': l2c}}}
        info = {'metainfo': {}, 'data_list': [sample]}
        annotation = store.workspace / 'validation.pkl'
        mmengine.dump(info, annotation)
        train = store.workspace / 'data/processed/dair_i_kitti_level/dair_i_level_infos_train.pkl'
        train.parent.mkdir(parents=True)
        mmengine.dump(info, train)
        planes = {'camera_01': {'fit_split': 'train', 'fit_class': 'Car',
                  'horizontal': {'equation': [0., 0., 1., 0.], 'z0': 0., 'threshold_m': .2}}}
        write_json(store.outputs / 'geometry/road_planes.json', planes)
        write_json(store.outputs / 'geometry/camera_catalog.json', {
            'camera_01': {'signature': scene.calibration_signature(sample)}})

        for model, box in (
            ('imvoxelnet', LiDARInstance3DBoxes(torch.tensor([[10., 0., .5, 4., 2., 1.5, .1]]))),
            ('smoke', CameraInstance3DBoxes(torch.tensor([[0., 1.5, 10., 4., 1.5, 2., .1]]))),
        ):
            source = store.workspace / f'{model}_G0.pkl'
            mmengine.dump([{'sample_idx': 0, 'img_path': '000000.jpg', 'pred_instances_3d': {
                'bboxes_3d': box, 'scores_3d': torch.tensor([.8]), 'labels_3d': torch.tensor([0])}}], source)
            free_path = store.workspace / model / 'free/predictions.pkl'
            free_path.parent.mkdir(parents=True)
            mmengine.dump([], free_path)  # AP is stubbed; only the new correction is computed.
            write_json(free_path.parent / 'audit.json', {
                'spec': {'plane_kind': 'free', 'direction': 'ray', 'alpha': .25},
                'source_predictions': {'sha256': sha256(source)},
            })
            for variant, path, group in (
                ('finetune_full_100pct', source, 'adaptation'),
                ('g3b_free_ray_a025', free_path, 'ground_refined'),
            ):
                identifier = f'{group}/{model}/validation/{variant}'
                store.catalog['evaluation'][identifier] = {
                    'model': model, 'predictions': path.relative_to(store.workspace).as_posix(),
                    'annotations': 'validation.pkl',
                }
        return store

    @staticmethod
    def metrics(value):
        return {f'pred_instances_3d/KITTI/{name}_{dimension}_AP40_moderate_{mode}': value
                for name in ('Pedestrian', 'Cyclist', 'Car')
                for dimension in ('2D', 'BEV', '3D') for mode in ('strict', 'loose')}

    def test_quarter_ray_shift_in_both_frames_and_safe_reuse(self):
        import mmengine
        import numpy as np
        from thesis3d.geometry import horizontal_control as control

        with tempfile.TemporaryDirectory() as directory:
            store = self.prepare(directory)
            original_hashes = {model: sha256(Path(directory) / f'{model}_G0.pkl')
                               for model in ('smoke', 'imvoxelnet')}

            def score(predictions, annotation, classes, output):
                write_json(output, self.metrics(4.))

            def previous(store, identifier):
                return self.metrics(5. if identifier.startswith('adaptation/') else 3.)

            with patch('thesis3d.evaluation.dair.evaluate_saved', side_effect=score) as evaluator, \
                 patch('thesis3d.experiments.run.evaluate', side_effect=previous):
                table = control.run(store)
            self.assertEqual(evaluator.call_count, 2)
            self.assertEqual(len(table), 12)  # Three variants and 3+1 model classes.
            new = table[table.variant.eq(control.VARIANT)]
            self.assertTrue((new['delta_3D_AP40_moderate_strict_vs_G0_pp'] == -1.).all())
            for _, row in new.drop_duplicates('model').iterrows():
                box = mmengine.load(row.predictions_path)[0]['pred_instances_3d']['bboxes_3d']
                expected = [10. + 5./6., 0., .375] if row.model == 'imvoxelnet' else [0., 1.625, 10. + 5./6.]
                np.testing.assert_allclose(box.tensor[0, :3].numpy(), expected, atol=1e-6)
                self.assertEqual(sha256(Path(directory) / f'{row.model}_G0.pkl'), original_hashes[row.model])
                audit = read_json(Path(row.predictions_path).parent / 'audit.json')
                self.assertAlmostEqual(audit['plane_residual_after_m']['median'], .375, places=6)
                # Box positions are stored as float32, so a few millionths of a
                # pixel can appear when the two coordinate frames are converted.
                self.assertLess(audit['reprojection_error_px']['maximum'], 1e-4)
            protocol = read_json(store.outputs / 'geometry' / control.OUTPUT_NAME / 'protocol.json')
            self.assertFalse(protocol['validation_used_to_fit_planes'])
            self.assertFalse(protocol['training_or_inference'])
            with patch('thesis3d.geometry.ground.correct_predictions', side_effect=AssertionError('Should reuse')), \
                 patch('thesis3d.evaluation.dair.evaluate_saved', side_effect=AssertionError('Should reuse')), \
                 patch('thesis3d.experiments.run.evaluate', side_effect=previous):
                reused = control.run(store)
            self.assertEqual(table.to_dict('records'), reused.to_dict('records'))

    def test_validation_fitted_planes_are_rejected(self):
        from thesis3d.geometry.horizontal_control import run
        with tempfile.TemporaryDirectory() as directory:
            store = self.prepare(directory)
            path = store.outputs / 'geometry/road_planes.json'
            planes = read_json(path)
            planes['camera_01']['fit_split'] = 'val'
            write_json(path, planes)
            with self.assertRaisesRegex(ValueError, 'treningowych'):
                run(store)

    def test_ransac_from_other_source_predictions_is_rejected(self):
        from thesis3d.geometry.horizontal_control import run
        with tempfile.TemporaryDirectory() as directory:
            store = self.prepare(directory)
            path = store.workspace / 'smoke/free/audit.json'
            audit = read_json(path)
            audit['source_predictions']['sha256'] = 'different'
            write_json(path, audit)
            with self.assertRaisesRegex(ValueError, 'innych predykcji G0'):
                run(store)


if __name__ == '__main__':
    unittest.main()
