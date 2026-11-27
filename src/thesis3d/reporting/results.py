"""Small final tables: pandas only; never loads models, tensors or predictions."""
from pathlib import Path
import pandas as pd
from thesis3d.io import repository_root, read_json, sha256


class Results:
    def __init__(self, repository=None, directory=None):
        self.repository=repository_root(repository)
        self.reference=Path(directory or self.repository/'results/reference')

    def table(self, relative):
        path=self.reference/relative
        if not path.is_file() or path.stat().st_size<2:
            raise FileNotFoundError(f'Brak zapisanej tabeli {relative}. Nie uruchomiono obliczeń.')
        return pd.read_csv(path,keep_default_na=True)

    def verify_reference(self):
        for record in read_json(self.repository/'results/manifest.json')['sources']:
            path = self.repository/record['file']
            if not path.is_file() or sha256(path) != record['published_sha256']:
                raise ValueError(f'Zmieniona lub brakująca tabela referencyjna: {path}')

    def dair(self, group=None, model=None, class_name=None):
        frame=self.table('dair_ap40.csv')
        for field,value in [('group',group),('model',model),('class',class_name)]:
            if value is not None:frame=frame[frame[field]==value]
        return frame.copy()

    def chapter5(self):
        frame=self.dair(group='adaptation')
        return {'zero_shot':frame[frame.variant=='zero_shot_000pct'].copy(),
                'fractions':frame[frame.variant.str.startswith('finetune_full_')].copy(),
                'initialization':frame[frame.variant.isin(['scratch_control_100pct','finetune_full_100pct'])].copy(),
                'strategies':frame[(frame.model=='imvoxelnet')&frame.variant.isin(['finetune_partial_100pct','finetune_full_100pct'])].copy()}

    def chapter6(self):
        return {'calibration':self.dair(group='calibration',class_name='Car'),
                'ground':self.dair(group='ground_refined'),
                'planes':self.table('geometry/road_plane_fit.csv'),
                'projection_shifts':self.table('geometry/projection_shifts.csv'),
                'corrections':self.table('geometry/correction_audits.csv'),
                'range':self.table('geometry/imvoxelnet_range_summary.csv'),
                'oracle':self.table('geometry/oracle_anchor_summary.csv')}

    def chapter7(self):
        return {name:self.table(f'temporal/{name}.csv') for name in
                ('ap_comparison','parameter_accuracy','training_comparison','si_comparison','si_deltas')}

    def spd_splits(self):
        data=pd.read_csv(self.repository/'results/splits/spd_sequence_manifest.csv',dtype={'sequence_id':str})
        data['part']=data.role.map({'unused_train':'Trening','development':'Część kontrolna','evaluation':'Ocena końcowa'})
        table=data.dropna(subset=['part']).groupby('part').agg(
            sekwencje=('sequence_id','nunique'),klatki=('frames','sum'),segmenty=('segments','sum'),
            Car=('objects_Car','sum'),Pedestrian=('objects_Pedestrian','sum'))
        return table.reindex(['Trening','Część kontrolna','Ocena końcowa']).reset_index()

    def export_tables(self, tables, destination):
        destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
        for name,frame in tables.items():frame.to_csv(destination/f'{name}.csv',index=False)
        return destination
