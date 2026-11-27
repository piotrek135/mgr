"""Notebook workflow checks without training a network or running inference."""
from collections import Counter
import contextlib
import io
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from thesis3d.artifacts import Artifacts
from thesis3d.evaluation.cache import saved_evaluation
from thesis3d.experiments.notebook import Study
from thesis3d.io import read_json, repository_root, write_csv, write_json
from thesis3d.reporting.collect import CLASSES, collect

ROOT = repository_root()


class NotebookPipelineTests(unittest.TestCase):
    def test_completed_training_is_loaded_without_a_process(self):
        with tempfile.TemporaryDirectory() as directory:
            study = Study(ROOT, directory, Path(directory)/'outputs')
            with patch.object(study.store, 'completed', return_value=True), \
                 patch.object(study.store, 'path', return_value=Path(directory)/'epoch_8.pth'), \
                 patch.object(study, '_execute', side_effect=AssertionError('Unexpected process')):
                result = study.stage('training', 'dair/smoke/finetune_full/100pct/seed2026')
            self.assertEqual(result.name, 'epoch_8.pth')

    def test_missing_training_runs_and_partial_training_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            study = Study(ROOT, directory, Path(directory)/'outputs')
            identifier = 'dair/smoke/finetune_full/100pct/seed2026'
            with patch.object(study, '_execute') as execute:
                study.stage('training', identifier)
                calls = [call.args[0] for call in execute.call_args_list]
                self.assertTrue(any('--stage' in c and c[c.index('--stage')+1] == 'training' for c in calls))
                self.assertFalse(any('--resume' in c for c in calls))
                folder = study.store.workspace/study.store.catalog['training'][identifier]['workspace_dir']
                folder.mkdir(parents=True)
                (folder/'epoch_2.pth').write_bytes(b'synthetic checkpoint')
                execute.reset_mock()
                study.stage('training', identifier)
                self.assertIn('--resume', execute.call_args.args[0])

    def test_missing_result_table_is_rebuilt_from_unchanged_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'predictions'
            source.write_text('fixed input')
            result = root/'result/summary.csv'
            calls = []
            def compute():
                calls.append(True)
                result.write_text('value\n42\n')
                return [result]
            saved_evaluation(result.parent, {'predictions': source}, {'method': 'test'}, compute)
            result.unlink()
            saved_evaluation(result.parent, {'predictions': source}, {'method': 'test'}, compute)
            self.assertEqual(len(calls), 2)
            self.assertIn('42', result.read_text())

    def test_chapter5_collection_does_not_need_reference_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = Artifacts(ROOT, root/'workspace', root/'outputs')
            for job, record in store.catalog['evaluation'].items():
                if record['group'] != 'adaptation':
                    continue
                metrics = {f'pred_instances_3d/KITTI/{name}_{dimension}_AP40_moderate_{mode}': 12.3456
                    for name in CLASSES[record['model']] for dimension in ('2D','BEV','3D') for mode in ('strict','loose')}
                write_json(store.outputs/'metrics/dair'/job/'metrics.json', metrics)
            for name in ('table_for_thesis','matched_error_summary','coverage_by_image_height','matching_sensitivity'):
                write_csv(store.outputs/f'minority/{name}.csv', [{'class':'Pedestrian','value':1}])
            original = pd.read_csv
            def without_reference(path, *args, **kwargs):
                if 'reference' in Path(path).parts:
                    raise AssertionError('Reproduction must not read a reference table')
                return original(path, *args, **kwargs)
            with patch.object(pd, 'read_csv', side_effect=without_reference):
                destination = collect(store, {5})
            table = original(destination/'dair_ap40.csv')
            self.assertEqual(set(table['3D_AP40_moderate_strict']), {12.3456})

    def test_reference_comparison_is_limited_to_the_reproduced_experiments(self):
        from thesis3d.reporting.results import Results
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = pd.read_csv(ROOT/'results/reference/dair_ap40.csv').iloc[:2].copy()
            source.to_csv(root/'dair_ap40.csv', index=False)
            study = Study(ROOT, root/'workspace', root/'outputs')
            results = Results(ROOT, directory=root)
            keys, columns = ['job_id','class'], ['3D_AP40_moderate_strict']
            self.assertTrue(study.compare_reference(results, 'dair_ap40.csv', keys, columns).empty)
            source.loc[source.index[0], columns[0]] += 1
            source.to_csv(root/'dair_ap40.csv', index=False)
            changes = study.compare_reference(results, 'dair_ap40.csv', keys, columns)
            self.assertEqual(len(changes), 1)
            self.assertAlmostEqual(changes.iloc[0]['różnica'], 1.)

    def test_all_notebooks_request_the_complete_experiment_series(self):
        """Execute all cells against a recording backend; do not run research jobs."""
        import matplotlib
        matplotlib.use('Agg')
        import thesis3d.experiments.notebook as module
        import thesis3d.reporting.plots as plots
        import thesis3d.geometry.horizontal_control as horizontal_control
        for number, filename in enumerate(('01_transfer_i_adaptacja','02_kalibracja_i_geometria',
                                           '03_simpletrack_i_informacja_czasowa'), 5):
            with self.subTest(chapter=number), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                calls = []
                class RecordingStudy(Study):
                    def __init__(self, *args, **kwargs):
                        super().__init__(ROOT, root/'workspace', root/'outputs')
                    def check_environment(self):
                        pass
                    def prepare(self, dataset):
                        calls.append(('prepare', dataset))
                    def stage(self, stage, identifier='', model='imvoxelnet', variant='ST', scope='full'):
                        calls.append((stage, identifier, model, variant, scope))
                        if stage == 'select-spd':
                            write_json(self.store.workspace/f'experiments/results/temporal/spd_continued_finetuning_v1/selection/{model}/selected_checkpoint.json',
                                       {'candidate':'continued_epoch8','all_candidates':{'continued_epoch8':1.0}})
                    def collect(self, chapter):
                        class Tables:
                            reference = root/'tables'
                            def chapter5(self): return {}
                            def chapter6(self): return {}
                            def chapter7(self): return {}
                            def table(self, path): return pd.DataFrame()
                            def spd_splits(self): return pd.DataFrame()
                        return Tables()
                    def compare_reference(self, *args, **kwargs):
                        return pd.DataFrame()
                previous = Path.cwd()
                def record_horizontal(store, models):
                    calls.append(('horizontal-control', tuple(models)))
                    return pd.DataFrame(columns=['model', 'class', 'variant', 'alpha',
                        'BEV_AP40_moderate_strict', '3D_AP40_moderate_strict',
                        '3D_AP40_moderate_loose', 'delta_3D_AP40_moderate_strict_vs_G0_pp'])
                try:
                    os.chdir(ROOT)
                    namespace = {'__name__':'__main__'}
                    with patch.object(module, 'Study', RecordingStudy), contextlib.redirect_stdout(io.StringIO()), \
                         patch.object(horizontal_control, 'run', side_effect=record_horizontal), \
                         patch.multiple(plots, adaptation_figures=lambda *a: None, geometry_figures=lambda *a: None,
                                        temporal_figures=lambda *a: None, minority_figure=lambda *a: None):
                        notebook = read_json(ROOT/f'notebooks/{filename}.ipynb')
                        for cell in notebook['cells']:
                            if cell['cell_type'] == 'code':
                                exec(compile(''.join(cell['source']), filename, 'exec'), namespace)
                finally:
                    os.chdir(previous)
                count = Counter(call[0] for call in calls)
                if number == 5:
                    self.assertEqual(count['training'], 13)
                    self.assertEqual(count['inference'], 15)
                    self.assertEqual(count['evaluation'], 15)
                    self.assertEqual(count['minority'], 1)
                elif number == 6:
                    self.assertEqual(count['training'], 2)
                    self.assertEqual(count['inference'], 28)
                    self.assertEqual(count['evaluation'], 44)
                    self.assertEqual(count['geometry'], 1)
                    self.assertEqual(count['horizontal-control'], 1)
                else:
                    self.assertEqual(count['training'], 6)
                    self.assertEqual(count['candidate'], 14)
                    self.assertEqual(count['select-spd'], 2)
                    self.assertEqual(count['inference'], 6)
                    self.assertEqual(count['track'], 2)
                    self.assertEqual(count['temporal-ap'], 8)
                    self.assertEqual(count['diagnostics'], 2)
                    self.assertEqual(count['stability'], 2)


@unittest.skipUnless(importlib.util.find_spec('mmdet3d'), 'Optional detector environment is unavailable')
class InferenceCompletionTests(unittest.TestCase):
    def _run_fake_inference(self, directory, fail=False):
        from types import SimpleNamespace
        from thesis3d.experiments.run import run_model
        store = Artifacts(ROOT, directory, Path(directory)/'outputs')
        (store.workspace/'annotation.pkl').write_bytes(b'annotation')
        (store.workspace/'weights.pth').write_bytes(b'weights')
        record = {'predictions':'result/predictions.pkl', 'annotations':'annotation.pkl',
                  'dataset':'dair', 'model':'smoke', 'config':'synthetic.json'}
        store.catalog['inference']['synthetic'] = record
        cfg = SimpleNamespace(load_from=str(store.workspace/'weights.pth'))
        def test():
            temporary = Path(cfg.test_evaluator[-1]['out_file_path'])
            temporary.write_bytes(b'complete predictions')
            if fail:
                raise RuntimeError('Synthetic interruption')
            return {'metric':1.0}
        with patch('thesis3d.experiments.run.configure', return_value=cfg), \
             patch('thesis3d.experiments.run.configuration_hash', return_value='synthetic'), \
             patch('mmdet3d.utils.register_all_modules'), patch('thesis3d.evaluation.rotated_iou.install'), \
             patch('mmengine.runner.Runner.from_cfg', return_value=SimpleNamespace(test=test)):
            return run_model(store, 'inference', 'synthetic')

    def test_inference_becomes_complete_after_success(self):
        previous = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as directory:
                result = self._run_fake_inference(directory)
                self.assertEqual(result.read_bytes(), b'complete predictions')
                self.assertFalse(result.with_name('predictions.partial.pkl').exists())
                self.assertEqual(read_json(result.parent/'publication_complete.json')['status'], 'complete')
        finally:
            os.chdir(previous)

    def test_interrupted_inference_does_not_leave_a_completed_prediction(self):
        previous = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(RuntimeError, 'Synthetic interruption'):
                    self._run_fake_inference(directory, fail=True)
                destination = Path(directory)/'result'
                self.assertFalse((destination/'predictions.pkl').exists())
                self.assertFalse((destination/'publication_complete.json').exists())
        finally:
            os.chdir(previous)


if __name__ == '__main__':
    unittest.main()
