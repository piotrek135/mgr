"""Explicit paths and read-only reuse of existing research artifacts."""
from thesis3d.io import read_json, repository_root, portable_path, sha256
from thesis3d.configuration import configuration_hash


class Artifacts:
    def __init__(self, repository=None, workspace=None, output_dir=None):
        self.repository = repository_root(repository)
        local = self.repository / 'local/paths.json'
        settings = read_json(local) if local.is_file() else {}
        self.workspace = portable_path(workspace or settings.get('workspace', self.repository / 'workspace'))
        self.outputs = portable_path(output_dir or self.repository/'outputs')
        mmdet_default = self.repository/'vendor/mmdetection3d'
        tracker_default = self.repository/'vendor/SimpleTrack'
        self.mmdet3d = portable_path(settings.get('mmdet3d', mmdet_default if mmdet_default.is_dir() else self.workspace/'vendor/mmdetection3d-v1.4.0'))
        self.simpletrack = portable_path(settings.get('simpletrack', tracker_default if tracker_default.is_dir() else self.workspace/'vendor/SimpleTrack-05c96bb7'))
        imported = self.repository / 'local/imported_artifacts.json'
        self.imported = read_json(imported) if imported.is_file() else {}
        imported_workspace=self.imported.get('workspace',settings.get('workspace'))
        if imported_workspace and portable_path(imported_workspace) != self.workspace:
            self.imported={}
        self.catalog = read_json(self.repository / 'configs/experiments.json')

    def path(self, relative, required=True):
        path = self.workspace / relative
        if required and not path.is_file():
            raise FileNotFoundError(f'Brak artefaktu: {path}. Sprawdź docs/reprodukcja.md; niczego nie uruchomiono.')
        return path

    def completed(self, stage, identifier):
        entry = self.imported.get(stage, {}).get(identifier)
        record = self.catalog[stage][identifier]
        relative=record.get('checkpoint') if stage=='training' else record.get('predictions')
        if relative:
            marker=(self.workspace/relative).parent/'publication_complete.json'
            if marker.is_file():entry=read_json(marker)
        if not entry or entry.get('status') != 'complete':
            return False
        if record.get('config') and entry.get('config_sha256') != configuration_hash(self.repository, record['config']):
            raise ValueError('Konfiguracja zmieniła się po imporcie. Nie używam automatycznie starego wyniku.')
        artifact = self.path(entry['artifact'], required=False)
        if not artifact.is_file():
            return False
        if artifact.stat().st_size != entry['bytes']:
            raise ValueError(f'Zaimportowany artefakt zmienił się lub zniknął: {artifact}')
        if entry.get('sha256') and artifact.stat().st_mtime_ns != entry.get('mtime_ns'):
            if sha256(artifact) != entry['sha256']:
                raise ValueError(f'Zmieniona zawartość ukończonego artefaktu: {artifact}')
        for dependency in entry.get('dependencies', []):
            path = self.path(dependency['path'])
            if sha256(path) != dependency['sha256']:
                raise ValueError(f'Zmieniono wejście ukończonego etapu: {path}. Wybierz nowy workspace.')
        return True

    def status(self, stage='training'):
        return [{'id':key, 'status':'wczytaj istniejący wynik' if self.completed(stage,key) else 'niezaimportowany / brak kompletu'}
                for key in self.catalog[stage]]


def import_existing(workspace, repository=None):
    """Import references only: no copying weights, no models, no experiment jobs."""
    from thesis3d.io import write_json
    repo = repository_root(repository)
    workspace = portable_path(workspace)
    if not (workspace / 'experiments/results/unified_evaluation_v1/queue_status.json').is_file():
        raise FileNotFoundError('To nie jest katalog projektu z końcowymi wynikami. Nie zmieniono ustawień.')
    status = read_json(workspace / 'experiments/results/unified_evaluation_v1/queue_status.json')
    if status.get('status') != 'complete':
        raise ValueError('Końcowa ewaluacja nie jest kompletna.')
    store = Artifacts(repo, workspace)
    result = {'training':{}, 'inference':{}, 'evaluation':{}, 'workspace':workspace.as_posix(),
              'origin':'imported completed historical runs'}
    for stage in ('training','inference'):
        for key, record in store.catalog[stage].items():
            relative = record['checkpoint'] if stage == 'training' else record['predictions']
            path = workspace / relative
            if not path.is_file() or path.stat().st_size == 0:
                result[stage][key] = {'status':'missing', 'artifact':relative}
                continue
            # For historical runs require both final checkpoint and evidence of completion.
            if stage == 'training':
                parent = path.parent
                evidence = parent / 'manifest.json' if record['dataset']=='dair' else (
                    parent / 'run_manifest.json' if not record.get('continuation') else
                    workspace / f'experiments/results/temporal/spd_continued_finetuning_v1/jobs/train/{record["model"]}.json')
                if not evidence.is_file():
                    # Continuation job naming differs; the actual LR/validation record proves epoch 8 finished.
                    evidence = workspace / f'experiments/results/temporal/spd_continued_finetuning_v1/validation/{record["model"]}/continued_epoch8.json'
                if not evidence.is_file():
                    result[stage][key] = {'status':'needs_review', 'artifact':relative}
                    continue
                proof = read_json(evidence)
                if record['dataset'] == 'dair':
                    if proof != record['parameters']:
                        raise ValueError(f'Historyczny protokół nie zgadza się z konfiguracją: {key}')
                elif proof.get('status') != 'complete':
                    raise ValueError(f'Brak potwierdzenia ukończenia treningu: {key}')
            previous = store.imported.get(stage, {}).get(key, {})
            unchanged = previous.get('bytes') == path.stat().st_size and previous.get('mtime_ns') == path.stat().st_mtime_ns
            digest = previous.get('sha256') if unchanged else None
            result[stage][key] = {'status':'complete', 'artifact':relative,'bytes':path.stat().st_size,
                'sha256':digest or sha256(path), 'mtime_ns':path.stat().st_mtime_ns,
                'config_sha256':configuration_hash(repo,record['config']),
                'completed_epochs':record.get('epochs'), 'source':'historical import; not a new execution'}
    write_json(repo / 'local/paths.json', {'workspace':workspace.as_posix(),
        'mmdet3d':(workspace/'vendor/mmdetection3d-v1.4.0').as_posix(),
        'simpletrack':(workspace/'vendor/SimpleTrack-05c96bb7').as_posix()})
    write_json(repo / 'local/imported_artifacts.json', result)
    return result
