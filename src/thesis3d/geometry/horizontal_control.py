"""Horizontal-road control at the same alpha as the existing RANSAC correction.

Only saved predictions are processed. No training or detector inference is run,
and neither the historical predictions nor the reference tables are overwritten.
"""
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from thesis3d.evaluation.cache import saved_evaluation
from thesis3d.io import read_json, sha256, write_json
from thesis3d.reporting.collect import CLASSES, ap_values

ALPHA = 0.25
VARIANT = 'g3a_horizontal_ray_a025'
FREE_VARIANT = 'g3b_free_ray_a025'
OUTPUT_NAME = 'horizontal_control_a025_v1'


def run(store, models=('smoke', 'imvoxelnet')):
    """Save the new predictions, evaluate AP40, and return a matched comparison.

    Prerequisite: the notebook's geometry stage has fitted both road models on
    training annotations and generated the existing free-plane predictions.
    The horizontal plane reuses exactly that train-only robust median fit.
    """
    from thesis3d.evaluation.dair import evaluate_saved
    from thesis3d.experiments.run import evaluate
    from thesis3d.geometry import ground, scene

    models = tuple(models)
    if not models or len(set(models)) != len(models) or any(m not in CLASSES for m in models):
        raise ValueError('Wybierz niepowtarzające się modele smoke i/lub imvoxelnet.')
    geometry = store.outputs / 'geometry'
    planes_path, catalog_path = geometry / 'road_planes.json', geometry / 'camera_catalog.json'
    if not planes_path.is_file() or not catalog_path.is_file():
        raise FileNotFoundError('Najpierw wykonaj etap 3: STUDY.stage("geometry").')
    planes, catalog = read_json(planes_path), read_json(catalog_path)
    if not planes or any(p.get('fit_split') != 'train' or p.get('fit_class') != 'Car'
                         for p in planes.values()):
        raise ValueError('Płaszczyzny muszą pochodzić wyłącznie z treningowych adnotacji Car.')
    mapping = {value['signature']: camera for camera, value in catalog.items()}
    spec = ground.CorrectionSpec(
        VARIANT, 'horizontal', 'ray', ALPHA,
        'Horizontal z=z0 fitted on train; ray correction; alpha=0.25',
    )
    output = store.outputs / 'geometry' / OUTPUT_NAME
    train_path = store.path('data/processed/dair_i_kitti_level/dair_i_level_infos_train.pkl')
    directory = Path(__file__).parent
    rows, sources = [], {}
    for model in models:
        base_id = f'adaptation/{model}/validation/finetune_full_100pct'
        free_id = f'ground_refined/{model}/validation/{FREE_VARIANT}'
        base, free = (store.catalog['evaluation'][key] for key in (base_id, free_id))
        source = store.path(base['predictions'])
        annotation = store.path(base['annotations'])
        if store.path(free['annotations']) != annotation:
            raise ValueError('Porównywane warianty muszą mieć ten sam zbiór walidacyjny.')
        free_predictions = store.path(free['predictions'])
        free_audit_path = free_predictions.parent / 'audit.json'
        free_audit = read_json(free_audit_path)
        expected_spec = {'plane_kind': 'free', 'direction': 'ray', 'alpha': ALPHA}
        if any(free_audit['spec'].get(k) != v for k, v in expected_spec.items()):
            raise ValueError('Wariant porównawczy musi być promieniową korekcją RANSAC z alpha=0.25.')
        if free_audit['source_predictions']['sha256'] != sha256(source):
            raise ValueError('Korekcja RANSAC pochodzi z innych predykcji G0.')

        correction_dir = output / model / VARIANT
        predictions_path, audit_path = correction_dir / 'predictions.pkl', correction_dir / 'audit.json'
        inputs = {'G0': source, 'annotations': annotation, 'training_annotations': train_path,
                  'planes': planes_path, 'camera_catalog': catalog_path,
                  'control_code': Path(__file__), 'correction_code': directory / 'ground.py',
                  'geometry_code': directory / 'scene.py'}

        def correct():
            print('Korekcja pozioma, bez inferencji:', model, flush=True)
            audit = ground.correct_predictions(source, annotation, planes, mapping, spec, predictions_path)
            write_json(audit_path, audit)
            return [predictions_path, audit_path]

        saved_evaluation(correction_dir, inputs, {'spec': asdict(spec), 'fit_split': 'train'}, correct)
        metrics_path = correction_dir / 'evaluation' / 'metrics.json'

        def score():
            print('AP40 nowej korekcji:', model, flush=True)
            evaluate_saved(predictions_path, annotation, CLASSES[model], metrics_path)
            return [metrics_path]

        saved_evaluation(metrics_path.parent, {
            'predictions': predictions_path, 'annotations': annotation,
            'evaluator': store.repository / 'src/thesis3d/evaluation/dair.py',
            'iou': store.repository / 'src/thesis3d/evaluation/rotated_iou.py',
        }, {'classes': CLASSES[model]}, score)
        # The same final evaluator is used for all three variants, not 2D matching
        # or rounded AP values copied from a table in the thesis.
        baseline = evaluate(store, base_id)
        free_metrics = evaluate(store, free_id)
        variants = (
            ('G0', 'none', 0.0, baseline, source),
            (VARIANT, 'horizontal', ALPHA, read_json(metrics_path), predictions_path),
            (FREE_VARIANT, 'free', ALPHA, free_metrics, free_predictions),
        )
        for class_name in CLASSES[model]:
            base_values = ap_values(baseline, class_name)
            for variant, plane, alpha, metrics, path in variants:
                values = ap_values(metrics, class_name)
                rows.append({'model': model, 'class': class_name, 'variant': variant,
                             'plane_kind': plane, 'direction': 'none' if plane == 'none' else 'ray',
                             'alpha': alpha, **values,
                             **{f'delta_{key}_vs_G0_pp': value - base_values[key]
                                for key, value in values.items()},
                             'predictions_path': path.as_posix()})
        sources[model] = {'G0': source.as_posix(), 'RANSAC': free_predictions.as_posix(),
                          'horizontal': predictions_path.as_posix(), 'audit': audit_path.as_posix()}

    result = pd.DataFrame(rows)
    result.to_csv(output / 'comparison_ap40.csv', index=False)
    write_json(output / 'protocol.json', {
        'experiment': VARIANT, 'alpha': ALPHA, 'direction': 'ray',
        'fit_split': 'train', 'fit_class': 'Car',
        'horizontal_fit': 'median z; reject deviations > 0.20 m; median remaining z',
        'plane_parameters': {camera: value['horizontal'] for camera, value in planes.items()},
        'inputs': {name: {'path': path.as_posix(), 'sha256': sha256(path)} for name, path in
                   (('training_annotations', train_path), ('planes', planes_path), ('cameras', catalog_path))},
        'sources': sources, 'training_or_inference': False,
        'reference_tables_modified': False, 'validation_used_to_fit_planes': False,
        'interpretation': 'Exploratory validation comparison; alpha fixed at 0.25, not selected here.',
    })
    print('Zapisano kontrolę poziomej płaszczyzny:', output, flush=True)
    return result
