"""Explicit stages: cached results first, computation only after --execute."""
import argparse
import json
import os
from pathlib import Path
import sys

from thesis3d.artifacts import Artifacts
from thesis3d.io import read_json, write_json, sha256
from thesis3d.configuration import load_configuration, configuration_hash

CLASSES = {'smoke':('Pedestrian','Cyclist','Car'), 'imvoxelnet':('Car',)}
SPD_ROOT = 'experiments/results/temporal/spd_continued_finetuning_v1'
ST_ROOT = 'experiments/results/temporal/simpletrack_continued_models_v1'


def configure(store, record):
    """Resolve saved experiment configuration without changing scientific settings."""
    from mmengine.config import Config
    def resolve(value):
        if isinstance(value,dict):return {k:resolve(v) for k,v in value.items()}
        if isinstance(value,tuple):return tuple(resolve(v) for v in value)
        if isinstance(value,list):return [resolve(v) for v in value]
        if isinstance(value,str):
            value=value.replace('${WORKSPACE}',store.workspace.as_posix()).replace('${MMDET3D_ROOT}',store.mmdet3d.as_posix())
            if '${' in value:raise ValueError('Nierozwiązany parametr konfiguracji.')
        return value
    cfg = Config(resolve(load_configuration(store.repository,record['config'])))
    return cfg


def run_model(store, stage, identifier, resume=False):
    from mmengine.runner import Runner
    from mmdet3d.utils import register_all_modules
    from thesis3d.evaluation.rotated_iou import install
    from thesis3d.evaluation.dair import UnrestrictedKittiMetric
    from thesis3d.evaluation.spd import SPDNonTruncatedMetric
    install()
    register_all_modules(init_default_scope=False)
    record = store.catalog[stage][identifier]
    cfg = configure(store, record)
    os.chdir(store.workspace)
    if stage == 'training':
        destination = store.workspace / record['workspace_dir']
        pending = destination/'publication_pending.json'
        signature = configuration_hash(store.repository, record['config'])
        if pending.is_file() and read_json(pending)['config_sha256'] != signature:
            raise ValueError('Konfiguracja przerwanego treningu została zmieniona. Wybierz nowy workspace.')
        if any(destination.glob('epoch_*.pth')) and not resume:
            raise FileExistsError(f'Katalog treningu już istnieje: {destination}. Użyj --resume albo nowego workspace.')
        cfg.work_dir = str(destination)
        if resume:
            saved = sorted(destination.glob('epoch_*.pth'), key=lambda p:int(p.stem.split('_')[1]))
            if not saved:
                raise FileNotFoundError('Nie znaleziono epoki do wznowienia.')
            cfg.load_from, cfg.resume = str(saved[-1]), True
        if record.get('continuation'):
            from thesis3d.experiments.continuation import SPDContinuationRunner
            runner_class = SPDContinuationRunner
        else:
            runner_class = Runner
        destination.mkdir(parents=True,exist_ok=True)
        write_json(pending, {'config_sha256': signature, 'experiment': identifier})
        cfg.dump(destination / 'publication_train_config.py')
        runner_class.from_cfg(cfg).train()
        checkpoint = destination / f'epoch_{record["epochs"]}.pth'
        if not checkpoint.is_file():
            raise RuntimeError('Trening nie zapisał oczekiwanej końcowej epoki.')
        write_json(destination / 'publication_complete.json', {'status':'complete', 'epochs':record['epochs'],
            'config_sha256':configuration_hash(store.repository,record['config']),
            'artifact':record['checkpoint'],'bytes':checkpoint.stat().st_size,
            'sha256':sha256(checkpoint),'mtime_ns':checkpoint.stat().st_mtime_ns})
        return checkpoint
    destination = store.workspace / record['predictions']
    if destination.exists():
        raise FileExistsError(f'Nie nadpisuję istniejących predykcji: {destination}. Zaimportuj je albo użyj nowego workspace.')
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary = destination.with_name(destination.stem+'.partial.pkl')
    cfg.work_dir = str(destination.parent)
    cfg.resume = False
    if record.get('checkpoint'):
        cfg.load_from = str(store.path(record['checkpoint']))
    if record['dataset'] == 'spd' and identifier.endswith('/evaluation'):
        chosen = read_json(store.path(f'{SPD_ROOT}/selection/{record["model"]}/selected_checkpoint.json'))
        # A published config may name historical selected weights: always honor the local selection.
        cfg.load_from = str(store.workspace / chosen['checkpoint']) if not Path(chosen['checkpoint']).is_absolute() else chosen['checkpoint']
    cfg.test_evaluator = [dict(type='SPDNonTruncatedMetric' if record['dataset']=='spd' else 'UnrestrictedKittiMetric',
                               ann_file=str(store.path(record['annotations'])), metric='bbox'),
                          dict(type='DumpResults', out_file_path=str(temporary))]
    values = Runner.from_cfg(cfg).test()
    temporary.replace(destination)
    write_json(destination.parent / 'publication_metrics.json', {str(k):float(v) for k,v in values.items()})
    dependencies = [{'path': record['annotations'], 'sha256': sha256(store.path(record['annotations']))},
                    {'path': str(cfg.load_from), 'sha256': sha256(cfg.load_from)}]
    if record['dataset'] == 'spd' and identifier.endswith('/evaluation'):
        selection_path = f'{SPD_ROOT}/selection/{record["model"]}/selected_checkpoint.json'
        dependencies.append({'path': selection_path, 'sha256': sha256(store.path(selection_path))})
    write_json(destination.parent/'publication_complete.json',{'status':'complete','artifact':record['predictions'],
        'bytes':destination.stat().st_size,'sha256':sha256(destination),'mtime_ns':destination.stat().st_mtime_ns,
        'config_sha256':configuration_hash(store.repository,record['config']), 'dependencies': dependencies})
    candidate_names={'old_epoch3','old_epoch4'}|{f'continued_epoch{i}' for i in range(4,9)}
    if record['dataset']=='spd' and identifier.split('/')[-1] in candidate_names:
        candidate=identifier.split('/')[-1]
        write_json(store.workspace/SPD_ROOT/'validation'/record['model']/f'{candidate}.json',
                   {'split':'development','candidate':candidate,'checkpoint':cfg.load_from,
                    'metrics':{str(k):float(v) for k,v in values.items()},'clockwise':False,
                    'checkpoint_sha256':sha256(cfg.load_from)})
    return destination


def evaluate(store, identifier, output=None):
    from thesis3d.evaluation.cache import saved_evaluation
    record = store.catalog['evaluation'][identifier]
    predictions, annotations = store.path(record['predictions']), store.path(record['annotations'])
    output = output or store.outputs/'metrics/dair'/identifier/'metrics.json'
    inputs = {'predictions': predictions, 'annotations': annotations,
              'evaluator': store.repository/'src/thesis3d/evaluation/dair.py',
              'iou': store.repository/'src/thesis3d/evaluation/rotated_iou.py'}
    def compute():
        historical = store.workspace/'experiments/results/unified_evaluation_v1/jobs'/identifier/'metrics.json'
        marker = historical.parent/'manifest.json'
        if historical.is_file() and marker.is_file():
            proof = read_json(marker)
            same_inputs = all(record.get(k+'_sha256') == sha256(path)
                              for k, path in (('predictions', predictions), ('annotations', annotations)))
            if same_inputs and proof.get('status') == 'complete' and proof.get('metrics_sha256') == sha256(historical):
                write_json(output, read_json(historical))
                print('Wczytano ukończone AP:', identifier)
                return [output]
        from thesis3d.evaluation.dair import evaluate_saved
        evaluate_saved(predictions, annotations, CLASSES[record['model']], output)
        return [output]
    saved_evaluation(output.parent, inputs, {'classes': CLASSES[record['model']]}, compute)
    return read_json(output)


def tracker(store, model):
    import copy
    import subprocess
    import mmengine
    import yaml
    from thesis3d.tracking.simpletrack import process_frames, frame_metadata
    from thesis3d.io import write_csv
    settings=read_json(store.repository/'configs/simpletrack.json')
    git=['git','-c',f'safe.directory={store.simpletrack}','-C',str(store.simpletrack)]
    commit=subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()
    if commit != settings['upstream_commit']:
        raise ValueError('Niewłaściwa wersja SimpleTrack.')
    subprocess.run(git+['diff','--exit-code','--ignore-space-at-eol','HEAD','--','mot_3d','configs'],check=True)
    sys.path.insert(0,str(store.simpletrack))
    source=store.path(f'{SPD_ROOT}/inference/{model}/evaluation/predictions.pkl')
    destination=store.workspace/ST_ROOT/'tracking'/model/'evaluation/ST'
    configurations={}
    for name,relative in settings['upstream_configs'].items():
        conf=yaml.safe_load((store.simpletrack/relative).read_text())
        for key,value in settings['overrides'].items():
            section,field=key.split('.');conf[section][field]=value
        configurations[name]=conf
    if (destination/'predictions.pkl').exists():
        saved = read_json(destination/'configuration.json')
        if saved.get('configs') != configurations or saved.get('upstream_commit') != commit:
            raise ValueError('Zapisane śledzenie ma inne ustawienia. Wybierz nowy workspace.')
        saved_gap = saved.get('max_gap_seconds')
        if saved_gap is None:
            saved_gap = read_json(store.workspace/ST_ROOT/'experiment_plan.json')['plan']['config']['max_gap_seconds']
        if saved_gap != settings['max_gap_seconds']:
            raise ValueError('Zmieniono dopuszczalny odstęp między klatkami śledzenia.')
        expected_source = saved.get('source_predictions_sha256') or saved.get('source_model', {}).get('predictions_sha256')
        if expected_source != sha256(source):
            raise ValueError('Wejściowe detekcje różnią się od wejścia ukończonego śledzenia.')
        marker = destination/'publication_complete.json'
        if marker.is_file():
            expected = read_json(marker)['predictions_sha256']
        else:
            job = read_json(store.workspace/ST_ROOT/'jobs/track'/f'{model}.json')
            if job.get('status') != 'complete':
                raise ValueError('Śledzenie nie ma potwierdzenia ukończenia.')
            expected = job['outputs'][(destination/'predictions.pkl').relative_to(store.workspace/ST_ROOT).as_posix()]
        if expected != sha256(destination/'predictions.pkl'):
            raise ValueError('Zmieniony zapis wyników śledzenia.')
        print('Wczytaj istniejący wynik:', destination/'predictions.pkl')
        return destination/'predictions.pkl'
    metadata=mmengine.load(store.path('data/processed/spd_kitti_level_v2/spd_v2_infos_evaluation.pkl'))['data_list']
    predictions,trace,counts=process_frames(mmengine.load(source),[frame_metadata(s) for s in metadata],
                                           CLASSES[model],configurations,max_gap=settings['max_gap_seconds'])
    destination.mkdir(parents=True,exist_ok=True)
    mmengine.dump(predictions,destination/'predictions.pkl')
    write_csv(destination/'tracks.csv',trace);write_csv(destination/'frame_counts.csv',counts)
    write_json(destination/'configuration.json', {'configs': configurations, 'upstream_commit': commit,
                                                'max_gap_seconds': settings['max_gap_seconds'],
                                                'source_predictions_sha256': sha256(source)})
    write_json(destination/'publication_complete.json', {'status': 'complete',
               'predictions_sha256': sha256(destination/'predictions.pkl')})
    return destination/'predictions.pkl'


def temporal_metrics(store, model, scope='full', variant='ST'):
    from thesis3d.evaluation.spd import evaluate_saved
    from thesis3d.evaluation.rotated_iou import install
    install()
    source=f'{SPD_ROOT}/inference/{model}/evaluation/predictions.pkl' if variant=='T0' else f'{ST_ROOT}/tracking/{model}/evaluation/ST/predictions.pkl'
    output=store.outputs/'metrics/spd'/model/variant/f'{scope}.json'
    from thesis3d.evaluation.cache import saved_evaluation
    # Scope-specific directories keep completion records independent.
    output = output.parent / scope / 'metrics.json'
    annotation = store.path('data/processed/spd_kitti_level_v2/spd_v2_infos_evaluation.pkl')
    inputs = {'predictions': store.path(source), 'annotations': annotation,
              'evaluator': store.repository/'src/thesis3d/evaluation/spd.py',
              'iou': store.repository/'src/thesis3d/evaluation/rotated_iou.py'}
    def compute():
        evaluate_saved(inputs['predictions'], annotation, CLASSES[model], output,
                       distance_max=50. if scope=='near50' else None)
        return [output]
    return saved_evaluation(output.parent, inputs, {'scope': scope, 'classes': CLASSES[model]}, compute)


def diagnostics(store, model):
    from thesis3d.evaluation.accuracy import run_diagnostics
    from thesis3d.evaluation.cache import saved_evaluation
    settings=read_json(store.repository/'configs/simpletrack.json')
    paths = {'T0': store.path(f'{SPD_ROOT}/inference/{model}/evaluation/predictions.pkl'),
             'ST': store.path(f'{ST_ROOT}/tracking/{model}/evaluation/ST/predictions.pkl')}
    annotation = store.path('data/processed/spd_kitti_level_v2/spd_v2_infos_evaluation.pkl')
    destination = store.outputs/'diagnostics'/model
    inputs = {**paths, 'annotations': annotation,
              'code': store.repository/'src/thesis3d/evaluation/accuracy.py'}
    return saved_evaluation(destination, inputs, settings['diagnostics'],
        lambda: run_diagnostics(paths, annotation, model, settings['diagnostics'], destination))


def stability(store, model):
    from thesis3d.evaluation.si import evaluate
    from thesis3d.evaluation.si_core import load_official, SOURCE_SHA256
    from thesis3d.evaluation.cache import saved_evaluation
    annotation = store.path('data/processed/spd_kitti_level_v2/spd_v2_infos_evaluation.pkl')
    for variant in ('T0', 'ST'):
        relative = (f'{SPD_ROOT}/inference/{model}/evaluation/predictions.pkl' if variant == 'T0'
                    else f'{ST_ROOT}/tracking/{model}/evaluation/ST/predictions.pkl')
        source = store.path(relative)
        destination = store.outputs/'stability'/model/variant
        inputs = {'predictions': source, 'annotations': annotation,
                  'adapter': store.repository/'src/thesis3d/evaluation/si.py',
                  'core': store.repository/'src/thesis3d/evaluation/si_core.py',
                  'coordinates': store.repository/'src/thesis3d/tracking/coordinates.py'}
        def compute():
            evaluate(model, variant, source, annotation, destination, load_official())
            return [destination/name for name in ('pairs.csv', 'summary.csv', 'summary.json')]
        saved_evaluation(destination, inputs, {'model': model, 'variant': variant,
                         'upstream': SOURCE_SHA256, 'frames': 3441}, compute)


def spd_control(store, model, kind):
    from thesis3d.evaluation.cache import saved_evaluation
    if kind not in ('transfer_control', 'initial_evaluation'):
        raise ValueError('Nieznana kontrola SPD: ' + kind)
    record = store.catalog['inference'][f'spd/{model}/{kind}']
    source, annotation = store.path(record['predictions']), store.path(record['annotations'])
    output = store.outputs/f'metrics/spd_controls/{model}/{kind}/metrics.json'
    def compute():
        from thesis3d.evaluation.spd import evaluate_saved
        from thesis3d.evaluation.rotated_iou import install
        install()
        evaluate_saved(source, annotation, CLASSES[model], output)
        return [output]
    return saved_evaluation(output.parent, {'predictions': source, 'annotations': annotation,
        'evaluator': store.repository/'src/thesis3d/evaluation/spd.py',
        'iou': store.repository/'src/thesis3d/evaluation/rotated_iou.py'}, {'classes': CLASSES[model]}, compute)


def candidate(store, model, name):
    """Reuse development validation, or reconstruct it from a saved checkpoint."""
    identifier = f'spd/{model}/{name}'
    record = store.catalog['inference'][identifier]
    path = store.workspace/SPD_ROOT/'validation'/model/f'{name}.json'
    if path.is_file():
        saved = read_json(path)
        valid = saved.get('split') == 'development' and saved.get('clockwise') is False
        if saved.get('checkpoint_sha256'):
            valid &= saved['checkpoint_sha256'] == sha256(store.path(record['checkpoint']))
        if valid and any(k.endswith('/Car_3D_AP40_moderate_strict') for k in saved['metrics']):
            print('Wczytano walidację części kontrolnej:', model, name)
            return saved
    if not store.completed('inference', identifier):
        run_model(store, 'inference', identifier)
        if path.is_file():
            return read_json(path)
    from thesis3d.evaluation.spd import evaluate_saved
    from thesis3d.evaluation.rotated_iou import install
    install()
    metrics_path = store.outputs/f'metrics/spd_development/{model}/{name}.json'
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    values = evaluate_saved(store.path(record['predictions']), store.path(record['annotations']), CLASSES[model], metrics_path)
    result = {'split': 'development', 'candidate': name, 'clockwise': False, 'metrics': values,
              'checkpoint_sha256': sha256(store.path(record['checkpoint']))}
    write_json(path, result)
    return result


def minority(store):
    from thesis3d.evaluation.cache import saved_evaluation
    from thesis3d.reporting.collect import ap_values
    record = store.catalog['evaluation']['adaptation/smoke/validation/finetune_full_100pct']
    values = evaluate(store, record['job_id'])
    destination = store.outputs/'minority'
    ap_path = store.outputs/'metrics/minority_input_ap.csv'
    from thesis3d.io import write_csv
    write_csv(ap_path, [{'model': 'smoke', 'experiment': 'finetune_full', 'fraction': '100', 'class': name,
                         **ap_values(values, name)} for name in CLASSES['smoke']])
    def compute():
        from thesis3d.evaluation.minority import run_analysis
        run_analysis(store.path(record['predictions']), store.path(record['annotations']), ap_path, destination)
        return sorted(destination.glob('*.csv'))+[destination/'protocol.json']
    return saved_evaluation(destination, {'predictions': store.path(record['predictions']),
        'annotations': store.path(record['annotations']), 'AP': ap_path,
        'code': store.repository/'src/thesis3d/evaluation/minority.py'},
        {'score': .1, 'IoU': .25}, compute)


def select_spd(store, model):
    candidates=['old_epoch3','old_epoch4']+[f'continued_epoch{i}' for i in range(4,9)]
    rows=[]
    for name in candidates:
        path=store.path(f'{SPD_ROOT}/validation/{model}/{name}.json')
        record=read_json(path)
        if record.get('split')!='development': raise ValueError('Wybór wag wymaga części kontrolnej.')
        values=record['metrics']
        scores=[float(v) for k,v in values.items() if k.endswith('/Car_3D_AP40_moderate_strict')]
        if len(scores)!=1: raise ValueError('Brak jednoznacznego kryterium wyboru wag.')
        rows.append((name,scores[0],record))
    name,score,winner=max(rows,key=lambda row:row[1])
    relative=(f'experiments/results/temporal/spd_adapted_v2/train/{model}/epoch_{name[-1]}.pth' if name.startswith('old')
              else f'{SPD_ROOT}/train/{model}/epoch_{name[-1]}.pth')
    result={'model':model,'candidate':name,'score':score,'selection_split':'development',
            'selection_metric':'Car_3D_AP40_moderate_strict','checkpoint':relative,
            'all_candidates':{n:s for n,s,_ in rows},'evaluation_used_for_selection':False}
    path=store.workspace/SPD_ROOT/'selection'/model/'selected_checkpoint.json'
    if path.exists():
        previous=read_json(path)
        if previous['candidate']!=name: raise ValueError('Wybór nie zgadza się z zapisanym wynikiem; zachowano stary plik.')
        return previous
    write_json(path,result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('training','inference','evaluation','geometry','track','temporal-ap','diagnostics','stability','select-spd','minority','candidate','spd-control'),required=True)
    parser.add_argument('--id',default='')
    parser.add_argument('--model',choices=tuple(CLASSES),default='imvoxelnet')
    parser.add_argument('--variant',default='ST',choices=('T0','ST'))
    parser.add_argument('--scope',default='full',choices=('full','near50'))
    parser.add_argument('--workspace',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--execute',action='store_true',help='Jawnie wykonaj wybrany etap; domyślnie tylko plan.')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();store=Artifacts(workspace=args.workspace, output_dir=args.output_dir)
    if args.stage in store.catalog:
        if args.id not in store.catalog[args.stage]:
            print('\n'.join(store.catalog[args.stage]));return
        if args.stage in ('training','inference') and store.completed(args.stage,args.id):
            record=store.catalog[args.stage][args.id]
            print('Wczytaj istniejący wynik:',record.get('checkpoint') if args.stage=='training' else record['predictions']);return
        if not args.execute:
            print(json.dumps(store.catalog[args.stage][args.id],indent=2,ensure_ascii=False))
        else:
            print('Etap:', args.stage, args.id, flush=True)
    else:
        details = f', model={args.model}' if args.stage in ('track','candidate','select-spd','spd-control','temporal-ap','diagnostics','stability') else ''
        if args.stage == 'temporal-ap':
            details += f', wariant={args.variant}, zakres={args.scope}'
        print(('Etap: ' if args.execute else 'Plan: ')+args.stage+details, flush=True)
    if not args.execute:
        print('Tylko plan. Żadnych obliczeń. Aby wykonać etap, dodaj --execute.');return
    store.workspace.mkdir(parents=True,exist_ok=True)
    if args.stage in ('training','inference'):run_model(store,args.stage,args.id,args.resume)
    elif args.stage=='evaluation':evaluate(store,args.id)
    elif args.stage=='geometry':
        from thesis3d.geometry.workflow import run
        run(store)
    elif args.stage=='track':tracker(store,args.model)
    elif args.stage=='temporal-ap':temporal_metrics(store,args.model,args.scope,args.variant)
    elif args.stage=='diagnostics':diagnostics(store,args.model)
    elif args.stage=='stability':stability(store,args.model)
    elif args.stage=='select-spd':print(select_spd(store,args.model))
    elif args.stage=='minority':minority(store)
    elif args.stage=='candidate':candidate(store,args.model,args.id)
    elif args.stage=='spd-control':spd_control(store,args.model,args.id)


if __name__=='__main__':main()
