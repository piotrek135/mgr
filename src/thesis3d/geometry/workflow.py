"""Generate exactly the chapter-6 geometry inputs and corrected predictions."""
import copy
from pathlib import Path
import tempfile
from thesis3d.io import write_json, read_json, sha256


def run(store):
    from thesis3d.evaluation.cache import saved_evaluation
    directory = Path(__file__).parent
    inputs = {'train': store.path('data/processed/dair_i_kitti_level/dair_i_level_infos_train.pkl'),
              'val': store.path('data/processed/dair_i_kitti_level/dair_i_level_infos_val.pkl'),
              'metadata': store.path('data/raw/dair_i/single-infrastructure-side/data_info.json'),
              **{name: directory/name for name in ('scene.py', 'ground.py', 'workflow.py')}}
    for model in ('smoke', 'imvoxelnet'):
        record = store.catalog['evaluation'][f'adaptation/{model}/validation/finetune_full_100pct']
        inputs[model] = store.path(record['predictions'])
    return saved_evaluation(store.outputs/'geometry', inputs, {'workspace': str(store.workspace),
                            'threshold_m': .2, 'seed': 2026}, lambda: _compute(store))


def _compute(store):
    import mmengine
    import pandas as pd
    from thesis3d.geometry import scene, ground
    train=scene.load_info(store.path('data/processed/dair_i_kitti_level/dair_i_level_infos_train.pkl'))
    val=scene.load_info(store.path('data/processed/dair_i_kitti_level/dair_i_level_infos_val.pkl'))
    raw=store.path('data/raw/dair_i/single-infrastructure-side/data_info.json')
    catalog,mapping=scene.build_camera_catalog(train,val,raw_data_info=raw)
    # Nominal camera must use the training cameras, not validation observations.
    train_catalog,_=scene.build_camera_catalog(train,train,raw_data_info=raw)
    nominal=scene.build_nominal_calibration(train_catalog)
    output=store.outputs/'geometry';output.mkdir(parents=True,exist_ok=True)
    derived=[]
    write_json(output/'nominal_calibration.json',nominal)
    write_json(output/'camera_catalog.json',catalog)
    root=store.workspace/'experiments/results/scene_geometry/final_geometry_v1/calibration_variants'
    shifts=[]
    for variant in scene.calibration_variants():
        path=root/variant['id']/'dair_i_level_infos_val_variant.pkl'
        if not path.is_file():
            path.parent.mkdir(parents=True,exist_ok=True)
            payload={'metainfo':copy.deepcopy(val['metainfo']),
                     'data_list':[scene._updated_sample_calibration(s,variant,nominal) for s in val['data_list']]}
            mmengine.dump(payload,path)
        else:
            payload=mmengine.load(path)
        measurements=scene.audit_variant_info(val,payload,variant)
        derived.append(path)
        shifts.append({**variant,**{k:v for k,v in measurements.items() if k!='variant'}})
    pd.DataFrame(shifts).to_csv(output/'projection_shifts.csv',index=False)
    planes=scene.estimate_road_levels(train,mapping,inlier_threshold_m=.20,seed=2026)
    write_json(output/'road_planes.json',planes)
    pd.DataFrame(scene.road_level_fit_rows(planes)).to_csv(output/'road_plane_fit.csv',index=False)
    ranges=scene.analyze_imvoxelnet_range(val,mapping)
    scene.save_range_tables(ranges,output)
    oracle=ground.oracle_anchor_diagnostics(val,planes,mapping)
    ground.summarise_oracle(oracle).to_csv(output/'oracle_anchor_summary.csv',index=False)
    for model in ('smoke','imvoxelnet'):
        base=store.catalog['evaluation'][f'adaptation/{model}/validation/finetune_full_100pct']
        source=store.path(base['predictions'],required=False)
        if not source.is_file():
            print('Brak predykcji G0; najpierw inferencja:',model);continue
        for spec in ground.default_specs():
            matches=[r for r in store.catalog['evaluation'].values() if r['model']==model
                     and r['group']=='ground_refined' and r['variant']==spec.variant_id]
            if len(matches)!=1: raise ValueError(spec.variant_id)
            destination=store.path(matches[0]['predictions'],required=False)
            audit_path=output/f'{model}_{spec.variant_id}_audit.json'
            original_audit=destination.parent/'audit.json'
            if destination.is_file():
                if original_audit.is_file():
                    audit=read_json(original_audit)
                    expected=audit.get('source_predictions',{}).get('sha256')
                    if expected and expected != sha256(source):
                        raise ValueError('Zmieniły się predykcje G0; wybierz nowy workspace dla korekcji G3.')
                else:
                    # Reconstruct the missing audit without overwriting existing predictions.
                    import torch
                    with tempfile.TemporaryDirectory(prefix='thesis3d_g3_') as temporary:
                        check=Path(temporary)/'predictions.pkl'
                        audit=ground.correct_predictions(source,store.path(base['annotations']),planes,mapping,spec,check)
                        actual, saved=mmengine.load(check),mmengine.load(destination)
                        if len(actual) != len(saved):
                            raise ValueError('Niekompletny zapis korekcji G3.')
                        for a,b in zip(actual,saved):
                            a,b=a['pred_instances_3d'],b['pred_instances_3d']
                            torch.testing.assert_close(a['bboxes_3d'].tensor,b['bboxes_3d'].tensor)
                    audit['output_predictions']=scene.file_record(destination)
                    write_json(original_audit,audit)
                print('Wczytano korekcję:',model,spec.variant_id)
            else:
                destination.parent.mkdir(parents=True,exist_ok=True)
                audit=ground.correct_predictions(source,store.path(base['annotations']),planes,mapping,spec,destination)
                write_json(original_audit,audit)
            write_json(audit_path,audit)
            derived.extend((destination,original_audit))
    print('Przygotowano geometrię. Inferencję G1/G2 i AP uruchom osobno; nie zmieniono tabel referencyjnych.')
    return [p for p in output.iterdir() if p.suffix in ('.csv','.json') and p.name != 'complete.json']+derived
