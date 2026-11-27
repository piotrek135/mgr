"""Recreate final camera-only data from the original datasets and frozen splits."""
import argparse
import csv
import random
import shutil
from pathlib import Path
import sys

import numpy as np
from thesis3d.artifacts import Artifacts
from thesis3d.io import read_json, write_json


def prepare_dair(store):
    import mmengine
    from thesis3d.data.dair_labels import frame_transform, convert_label, format_matrix
    from thesis3d.data.coordinates import source_path
    sys.path.insert(0,str(store.mmdet3d))
    from tools.dataset_converters.kitti_data_utils import get_kitti_image_info
    from tools.dataset_converters.update_infos_to_v2 import update_kitti_infos
    source=store.workspace/'data/raw/dair_i/single-infrastructure-side'
    root=store.workspace/'data/processed/dair_i_kitti_level'
    indices = [root/f'dair_i_level_infos_{split}.pkl' for split in ('train','val','trainval','test')]
    if all(path.is_file() for path in indices):
        for split, path in zip(('train','val','trainval','test'), indices):
            expected = len((store.repository/f'results/splits/dair_{split}.txt').read_text().split())
            if len(mmengine.load(path)['data_list']) != expected:
                raise ValueError(f'Nieprawidłowa liczba próbek w istniejącym indeksie: {path}')
        prepare_subsets(indices[0])
        print('Indeksy DAIR istnieją; uzupełniono brakujące podzbiory.');return
    if any(path.exists() for path in indices):
        raise FileExistsError('Niekompletny zestaw indeksów DAIR. Zachowano pliki; wybierz nowy workspace.')
    if not (source/'data_info.json').is_file():
        raise FileNotFoundError(f'Brak surowych danych DAIR w {source}. Pobieranie i układ katalogów: docs/dane_i_modele.md.')
    metadata=read_json(source/'data_info.json')
    selected=set()
    for split in ('train','val'):
        selected.update((store.repository/f'results/splits/dair_{split}.txt').read_text().split())
    for name in ('image_2','label_2','calib'):(root/'training'/name).mkdir(parents=True,exist_ok=True)
    (root/'ImageSets').mkdir(parents=True,exist_ok=True)
    for split in ('train','val','test','trainval'):
        shutil.copyfile(store.repository/f'results/splits/dair_{split}.txt',root/'ImageSets'/f'{split}.txt')
    print(f'DAIR: konwersja etykiet i kalibracji dla {len(selected)} klatek.',flush=True)
    converted=0
    for record in metadata:
        frame=Path(record['image_path']).stem
        if frame not in selected:continue
        rotation,translation,camera_rotation=frame_transform(read_json(source_path(source,record['calib_virtuallidar_to_camera_path'])))
        intrinsic=np.asarray(read_json(source_path(source,record['calib_camera_intrinsic_path']))['cam_K']).reshape(3,3)
        projection=np.zeros((3,4));projection[:,:3]=intrinsic@camera_rotation
        labels=[line for item in read_json(source_path(source,record['label_camera_std_path']))
                if (line:=convert_label(item,rotation,translation)) is not None]
        (root/'training/label_2'/f'{frame}.txt').write_text('\n'.join(labels)+'\n',encoding='utf8')
        transform=np.column_stack((rotation,translation))
        calib=[format_matrix(f'P{i}',projection) for i in range(4)]+[
            format_matrix('R0_rect',np.eye(3)),format_matrix('Tr_velo_to_cam',transform),format_matrix('Tr_imu_to_velo',transform)]
        (root/'training/calib'/f'{frame}.txt').write_text('\n'.join(calib)+'\n')
        image=root/'training/image_2'/f'{frame}.jpg'
        if not image.exists():image.symlink_to(source_path(source,record['image_path']))
        converted+=1
        if converted%250==0 or converted==len(selected):
            print(f'DAIR: klatki {converted}/{len(selected)}',flush=True)
    for split in ('train','val','trainval','test'):
        ids=[int(s) for s in (root/'ImageSets'/f'{split}.txt').read_text().split()]
        print(f'DAIR: tworzenie indeksu {split}, {len(ids)} klatek.',flush=True)
        infos=get_kitti_image_info(str(root),training=True,label_info=True,velodyne=False,calib=True,image_ids=ids)
        for info in infos:
            # No cloud is loaded or fed to either detector. Keep the compatibility metadata.
            info['point_cloud']['velodyne_path']=f'training/velodyne/{info["image"]["image_idx"]:06d}.bin'
            if 'annos' in info:info['annos']['num_points_in_gt']=np.full(len(info['annos']['name']),-1,dtype=np.int32)
        path=root/f'dair_i_level_infos_{split}.pkl';mmengine.dump(infos,path)
        update_kitti_infos(str(path),out_dir=str(root))
    prepare_subsets(root/'dair_i_level_infos_train.pkl')
    print('DAIR: konwersja i podzbiory gotowe:',root,flush=True)


def prepare_subsets(path):
    import mmengine
    path=Path(path);payload=mmengine.load(path)
    indices=list(range(len(payload['data_list'])));random.Random(2026).shuffle(indices)
    for code,fraction in [('001',.01),('005',.05),('010',.10),('025',.25),('100',1.)]:
        target=path.with_name(path.stem+f'_{code}pct.pkl')
        count=max(1, round(len(indices)*fraction))
        subset={**payload,'data_list':[payload['data_list'][i] for i in indices[:count]]}
        if target.exists():
            existing = mmengine.load(target)['data_list']
            if [s['sample_idx'] for s in existing] != [s['sample_idx'] for s in subset['data_list']]:
                raise ValueError(f'Istniejący podzbiór różni się od losowania 2026: {target}')
            continue
        mmengine.dump(subset,target)


def prepare_spd(store):
    import mmengine
    from collections import defaultdict
    from thesis3d.data.coordinates import world_transform, source_path
    from thesis3d.data.spd_sample import make_sample, write_indices
    from thesis3d.evaluation.spd import annotate_protocol
    sys.path.insert(0,str(store.mmdet3d))
    from mmdet3d.datasets.convert_utils import get_kitti_style_2d_boxes
    source=store.workspace/'data/raw/V2X-Seq-SPD/infrastructure-side'
    output=store.workspace/'data/processed/spd_kitti_level_v2';output.mkdir(parents=True,exist_ok=True)
    if all((output/f'spd_v2_infos_{s}.pkl').exists() for s in ('train','development','evaluation')):
        for split, count in (('train',6759),('development',1075),('evaluation',3441)):
            if len(mmengine.load(output/f'spd_v2_infos_{split}.pkl')['data_list']) != count:
                raise ValueError(f'Nieprawidłowa liczba próbek istniejącej części SPD: {split}')
        print('Indeksy SPD istnieją; zachowano je.');return
    if any(output.glob('spd_v2_infos_*.pkl')):
        raise FileExistsError('Niekompletny zestaw indeksów SPD. Zachowano pliki; wybierz nowy workspace.')
    if not (source/'data_info.json').is_file():
        raise FileNotFoundError(f'Brak surowych danych SPD w {source}. Pobieranie i układ katalogów: docs/dane_i_modele.md.')
    with (store.repository/'results/splits/spd_frame_manifest.csv').open(encoding='utf8',newline='') as stream:
        rows=list(csv.DictReader(stream))
    records=read_json(source/'data_info.json');lookup={r['frame_id']:r for r in records}
    references={}
    for record in sorted(records,key=lambda r:(r['sequence_id'],int(r['image_timestamp']))):
        references.setdefault(record['sequence_id'],record)
    references={s:world_transform(read_json(source_path(source,r['calib_virtuallidar_to_world_path']))) for s,r in references.items()}
    excluded={(r['sequence_id'],r['camera_key'],r['class'],str(r['track_id']))
              for r in read_json(store.repository/'results/splits/spd_gt_track_exclusions.json')}
    groups=defaultdict(list)
    converted=0
    print('SPD: konwersja adnotacji, kalibracji i kontrola geometrii.',flush=True)
    for row in rows:
        role=row['role']
        split=role if role in ('development','evaluation') else 'train' if row['split']=='train' and role=='unused_train' else None
        if split is None:continue
        sample,checks=make_sample(lookup[row['frame_id']],row,source,excluded,references[row['sequence_id']],get_kitti_style_2d_boxes)
        if checks['max_corner_error_m']>1e-8 or checks['max_reprojection_error_px']>1e-5:
            raise ValueError('Konwersja nie zachowała geometrii.')
        groups[split].append(annotate_protocol(sample))
        converted+=1
        if converted%250==0:
            print(f'SPD: przetworzone klatki {converted}',flush=True)
    if {s:len(v) for s,v in groups.items()}!={'train':6759,'development':1075,'evaluation':3441}:
        raise ValueError('Podziały SPD różnią się od użytych w pracy.')
    for split,samples in groups.items():
        print(f'SPD: zapis indeksu {split}, {len(samples)} klatek.',flush=True)
        write_indices(output/f'spd_v2_infos_{split}.pkl',samples)
    print(f'SPD: konwersja gotowa, {converted} klatek: {output}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=('dair','spd','subsets'),required=True)
    parser.add_argument('--workspace',type=Path)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();store=Artifacts(workspace=args.workspace)
    if not args.execute:
        print(f'Plan przygotowania {args.dataset}. Dodaj --execute, aby utworzyć brakujące pliki.');return
    print(f'Przygotowanie danych {args.dataset}; workspace: {store.workspace}',flush=True)
    if args.dataset=='dair':prepare_dair(store)
    elif args.dataset=='spd':prepare_spd(store)
    else:prepare_subsets(store.path('data/processed/dair_i_kitti_level/dair_i_level_infos_train.pkl'))


if __name__=='__main__':main()
