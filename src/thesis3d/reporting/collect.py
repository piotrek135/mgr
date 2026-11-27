"""Build chapter tables from completed calculations; no reference CSV is read."""
from pathlib import Path
import pandas as pd
from thesis3d.io import read_json, sha256

CLASSES = {'smoke': ('Pedestrian', 'Cyclist', 'Car'), 'imvoxelnet': ('Car',)}
SPD = 'experiments/results/temporal/spd_continued_finetuning_v1'


def dair_metric_path(store, job):
    local = store.outputs/'metrics/dair'/job/'metrics.json'
    if local.is_file():
        return local
    return store.workspace/'experiments/results/unified_evaluation_v1/jobs'/job/'metrics.json'


def ap_values(metrics, name):
    return {f'{d}_AP40_moderate_{mode}': ap(metrics, name, d, mode)
            for d in ('2D', 'BEV', '3D') for mode in ('strict', 'loose')}


def metric_file(*candidates):
    for path in candidates:
        if path.is_file():
            for marker in (path.parent/'complete.json', path.parent/'manifest.json'):
                if not marker.is_file():
                    continue
                record = read_json(marker)
                if record.get('status') != 'complete':
                    raise ValueError(f'Nieukończona ocena: {path}')
                expected = record.get('metrics_sha256') or record.get('outputs', {}).get(path.name)
                if expected and sha256(path) != expected:
                    raise ValueError(f'Zmieniona tabela metryk: {path}')
            return read_json(path)
    raise FileNotFoundError('Brak ukończonej oceny: ' + str(candidates[0]))


def ap(metrics, class_name, dimension='3D', mode='strict'):
    suffix = f'/{class_name}_{dimension}_AP40_moderate_{mode}'
    values = [v for k,v in metrics.items() if k.endswith(suffix)]
    if len(values) != 1:
        raise ValueError('Brak jednoznacznej miary ' + suffix)
    return float(values[0])


def collect(store, chapters, destination=None):
    destination = Path(destination or store.outputs/'recomputed')
    def save(relative, frame):
        path = destination/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    if chapters & {5, 6}:
        rows = []
        frames = len((store.repository/'results/splits/dair_val.txt').read_text().split())
        for job, record in store.catalog['evaluation'].items():
            if 6 not in chapters and record['group'] != 'adaptation':
                continue
            if 5 not in chapters and record['group'] == 'adaptation' and record['variant'] != 'finetune_full_100pct':
                continue
            metrics = metric_file(dair_metric_path(store, job))
            for name in CLASSES[record['model']]:
                rows.append({'job_id': job, 'group': record['group'], 'model': record['model'],
                    'variant': record['variant'], 'split': record['split'], 'camera_id': None,
                    'frames': frames, 'class': name, **ap_values(metrics, name)})
        save('dair_ap40.csv', pd.DataFrame(rows))
    if 5 in chapters:
        for name in ('table_for_thesis', 'matched_error_summary', 'coverage_by_image_height', 'matching_sensitivity'):
            save(f'minority/{name}.csv', pd.read_csv(store.outputs/f'minority/{name}.csv'))
    if 6 in chapters:
        for name in ('road_plane_fit', 'projection_shifts', 'oracle_anchor_summary',
                     'imvoxelnet_range_summary', 'imvoxelnet_range_by_distance'):
            save(f'geometry/{name}.csv', pd.read_csv(store.outputs/f'geometry/{name}.csv'))
        rows = []
        for job, record in store.catalog['evaluation'].items():
            if record['group'] != 'ground_refined':
                continue
            path = store.outputs/f'geometry/{record["model"]}_{record["variant"]}_audit.json'
            if not path.is_file():
                path = (store.workspace/record['predictions']).parent/'audit.json'
            audit = read_json(path)
            rows.append({'model': record['model'], 'variant_id': record['variant'],
                **{k:audit['spec'][k] for k in ('plane_kind', 'direction', 'alpha', 'description')},
                'predictions_corrected': audit['predictions_corrected'],
                'median_translation_m': audit['translation_m']['median'],
                'p90_translation_m': audit['translation_m']['p90'],
                'max_reprojection_error_px': audit['reprojection_error_px']['maximum'],
                'median_plane_residual_before_m': audit['plane_residual_before_m']['median'],
                'median_plane_residual_after_m': audit['plane_residual_after_m']['median']})
        save('geometry/correction_audits.csv', pd.DataFrame(rows))
    if 7 in chapters:
        rows = []
        for model, classes in CLASSES.items():
            selection = read_json(store.path(f'{SPD}/selection/{model}/selected_checkpoint.json'))
            for variant in ('T0', 'ST'):
                for scope in ('full', 'near50'):
                    metrics = metric_file(store.outputs/f'metrics/spd/{model}/{variant}/{scope}/metrics.json')
                    for name in classes:
                        rows.append({'model': model, 'checkpoint': selection['candidate'], 'class': name,
                            'split': 'evaluation', 'variant': variant, 'scope': scope, 'frames': 3441,
                            **ap_values(metrics, name)})
        table = pd.DataFrame(rows)
        save('temporal/ap_comparison.csv', table)
        accuracy, si, training = [], [], []
        for model in ('smoke', 'imvoxelnet'):
            frame = pd.read_csv(store.outputs/f'diagnostics/{model}/parameter_accuracy.csv')
            frame.insert(0, 'model', model)
            accuracy.append(frame)
            for variant in ('T0', 'ST'):
                si.append(pd.read_csv(store.outputs/f'stability/{model}/{variant}/summary.csv'))
            before = metric_file(store.outputs/f'metrics/spd_controls/{model}/transfer_control/metrics.json')
            initial = metric_file(store.outputs/f'metrics/spd_controls/{model}/initial_evaluation/metrics.json')
            selection = read_json(store.path(f'experiments/results/temporal/spd_continued_finetuning_v1/selection/{model}/selected_checkpoint.json'))
            chosen = table[(table.model == model) & (table['class'] == 'Car') &
                           (table.variant == 'T0') & (table.scope == 'full')].iloc[0]
            training.append({'model':model, 'class':'Car', 'before_SPD_3D_AP40':ap(before, 'Car'),
                'epoch4_3D_AP40':ap(initial, 'Car'), 'selected_3D_AP40':chosen['3D_AP40_moderate_strict'],
                'selected_checkpoint':selection['candidate']})
        save('temporal/parameter_accuracy.csv', pd.concat(accuracy, ignore_index=True))
        si = pd.concat(si, ignore_index=True)
        save('temporal/si_comparison.csv', si)
        pairs = si[si.variant == 'ST'].merge(si[si.variant == 'T0'], on=['model','class'], suffixes=('_ST','_T0'))
        changes = pairs[['model','class']].copy()
        for name in ('SI', 'confidence', 'localization', 'extent', 'heading'):
            changes[f'delta_{name}_pp'] = pairs[f'{name}_percent_ST']-pairs[f'{name}_percent_T0']
        save('temporal/si_deltas.csv', changes)
        save('temporal/training_comparison.csv', pd.DataFrame(training))
    print('Zebrano obliczone wyniki:', destination)
    return destination

