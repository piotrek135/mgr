"""Small notebook interface: reuse completed stages, execute missing work."""
import os
from pathlib import Path
import re
import subprocess
import sys

from thesis3d.artifacts import Artifacts
from thesis3d.configuration import load_configuration


class Study:
    def __init__(self, repository=None, workspace=None, output_dir=None):
        self.store = Artifacts(repository, workspace, output_dir)
        self.history = []
        self._sources_checked = False

    def check_environment(self):
        if sys.platform != 'linux':
            raise RuntimeError('Wybierz kernel środowiska badawczego w WSL; patrz docs/instalacja.md.')
        import importlib.util
        missing = [name for name in ('torch', 'mmengine', 'mmcv', 'mmdet3d', 'pandas', 'matplotlib')
                   if importlib.util.find_spec(name) is None]
        if missing:
            raise RuntimeError('Brak bibliotek: '+', '.join(missing)+'. Wybierz kernel badawczy lub przygotuj environment/setup_wsl.sh research.')
        print('Python:', sys.executable)
        print('Dane i modele:', self.store.workspace)
        print('Wyniki tego wykonania:', self.store.outputs)

    def _execute(self, arguments):
        """Each model runs in a separate process, releasing its GPU memory on exit."""
        repository = self.store.repository
        environment = os.environ.copy()
        environment['PYTHONPATH'] = os.pathsep.join((str(repository/'src'), str(self.store.mmdet3d),
            str(self.store.simpletrack), environment.get('PYTHONPATH', '')))
        environment['PYTHONUNBUFFERED'] = '1'
        environment['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
        environment['MPLBACKEND'] = 'Agg'
        cuda = Path(environment.get('CUDA_HOME', '/usr/local/cuda-12.8'))
        if cuda.is_dir():
            environment['CUDA_HOME'] = str(cuda)
            environment['PATH'] = str(cuda/'bin')+os.pathsep+environment['PATH']
            environment['LD_LIBRARY_PATH'] = str(cuda/'lib64')+os.pathsep+environment.get('LD_LIBRARY_PATH', '')
        logs = self.store.outputs/'logs'
        logs.mkdir(parents=True, exist_ok=True)
        parts = [Path(arguments[0]).stem]
        for flag in ('--stage', '--dataset', '--id', '--model', '--variant', '--scope'):
            if flag in arguments:
                parts.append(str(arguments[arguments.index(flag)+1]))
        label = re.sub(r'[^a-zA-Z0-9_.-]+', '_', '_'.join(parts))[:180]
        log = logs/(label+'.log')
        command = [sys.executable, *map(str, arguments)]
        print('URUCHOMIENIE:', ' '.join(map(str, arguments)), flush=True)
        print('Pełny log:', log, flush=True)
        with log.open('a', encoding='utf8') as stream:
            process = subprocess.Popen(command, cwd=repository, env=environment,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in process.stdout:
                    stream.write(line)
                    stream.flush()
                    progress = re.match(r'^\[.*\]\s*(\d+)/(\d+)', line)
                    if not progress or int(progress[1]) % 250 == 0 or progress[1] == progress[2]:
                        print(line.rstrip(), flush=True)
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                raise
        if code:
            raise RuntimeError(f'Etap zakończył się błędem ({code}). Pełny log: {log}')

    def prepare(self, dataset):
        self._execute(['scripts/prepare_data.py', '--dataset', dataset,
                       '--workspace', self.store.workspace, '--execute'])
        self.history.append(('dane', dataset, 'gotowe'))

    def stage(self, stage, identifier='', model='imvoxelnet', variant='ST', scope='full'):
        store = self.store
        if stage in store.catalog and identifier in store.catalog[stage]:
            model = store.catalog[stage][identifier]['model']
        if stage in ('training', 'inference'):
            if store.completed(stage, identifier):
                record = store.catalog[stage][identifier]
                result = record['checkpoint'] if stage == 'training' else record['predictions']
                print('WCZYTANO:', stage, identifier)
                self.history.append((stage, identifier, 'wczytano ukończony etap'))
                return store.path(result)
            record = store.catalog[stage][identifier]
            configuration = load_configuration(store.repository, record['config'])
            if '/modele/' in str(configuration.get('load_from')) and not self._sources_checked:
                self._execute(['scripts/download_source_models.py', '--workspace', store.workspace, '--execute'])
                self._sources_checked = True
        arguments = ['scripts/run_experiment.py', '--stage', stage, '--workspace', store.workspace,
                     '--output-dir', store.outputs, '--execute']
        if stage in ('track', 'candidate', 'select-spd', 'spd-control', 'temporal-ap', 'diagnostics', 'stability'):
            arguments += ['--model', model]
        if stage == 'temporal-ap':
            arguments += ['--variant', variant, '--scope', scope]
        if identifier:
            arguments += ['--id', identifier]
        if stage == 'training' and any((store.workspace/record['workspace_dir']).glob('epoch_*.pth')):
            arguments.append('--resume')
        self._execute(arguments)
        self.history.append((stage, identifier or model, 'gotowe; szczegóły w logu'))

    def infer_and_evaluate(self, identifier):
        self.stage('inference', identifier)
        self.stage('evaluation', identifier)

    def collect(self, chapter):
        from thesis3d.reporting.collect import collect
        from thesis3d.reporting.results import Results
        directory = collect(self.store, {chapter}, self.store.outputs/f'ch0{chapter}/results')
        return Results(self.store.repository, directory=directory)

    def compare_reference( self, results, relative, keys, columns, output_name='porownanie_z_praca.csv', ):
        """Optional comparison after the calculations; never supplies their input."""
        import pandas as pd
        path = self.store.repository/'results/reference'/relative
        if not path.is_file():
            print('Brak tabeli porównawczej. Wyniki eksperymentu zostały obliczone i zapisane.')
            return pd.DataFrame()
        actual = results.table(relative)
        reference = pd.read_csv(path)
        # A chapter may reproduce only its own subset of the combined DAIR table.
        joined = actual.merge(reference, on=keys, suffixes=('_obliczone', '_praca'), how='left')
        rows = []
        for _, row in joined.iterrows():
            for column in columns:
                a, b = row[column+'_obliczone'], row[column+'_praca']
                if pd.isna(a) or pd.isna(b) or abs(a-b) > .000051:
                    rows.append({**{k:row[k] for k in keys}, 'miara': column,
                                 'obliczone': a, 'praca': b, 'różnica': a-b})
        if not rows:
            print('Wyniki zgodne z pracą z dokładnością jej raportowania.')
        frame = pd.DataFrame(rows)
        frame.to_csv(results.reference.parent / output_name, index=False)
        return frame

    def summary(self):
        import pandas as pd
        return pd.DataFrame(self.history, columns=['Etap', 'Eksperyment', 'Status'])
