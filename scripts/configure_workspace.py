"""Write local paths for a new reproduction workspace; never import old results."""
import argparse
import json
from pathlib import Path


def configure(repository, workspace):
    repository, workspace = Path(repository).resolve(), Path(workspace).expanduser().resolve()
    target = repository / 'local/paths.json'
    settings = {
        'workspace': workspace.as_posix(),
        'mmdet3d': (repository / 'vendor/mmdetection3d').as_posix(),
        'simpletrack': (repository / 'vendor/SimpleTrack').as_posix(),
    }
    if target.is_file() and json.loads(target.read_text(encoding='utf8')) != settings:
        raise FileExistsError(f'Istnieje inna konfiguracja: {target}. Użyj osobnej kopii repozytorium.')
    for relative in ('data/raw/dair_i', 'data/raw/V2X-Seq-SPD'):
        (workspace / relative).mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf8')
    print('Konfiguracja:', target)
    print('Dane, modele i wyniki etapów:', workspace)
    print('Nie zaimportowano wcześniejszych wyników ani nie uruchomiono eksperymentów.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, help='Default: workspace/ in this repository.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    configure(root, args.workspace or root / 'workspace')
