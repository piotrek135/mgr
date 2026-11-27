"""Reuse a completed evaluation only when inputs, settings and outputs agree."""
import hashlib
import json
from pathlib import Path

from thesis3d.io import read_json, sha256, write_json


def saved_evaluation(destination, inputs, settings, compute):
    destination = Path(destination)
    specification = {
        'inputs': {name: sha256(path) for name, path in inputs.items()},
        'settings': settings,
    }
    signature = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    marker = destination / 'complete.json'
    if marker.is_file():
        previous = read_json(marker)
        if previous['signature'] != signature:
            raise ValueError(f'Zmienione wejście lub ustawienia: {destination}. Wybierz nowy katalog wyników.')
        paths = {Path(name) if Path(name).is_absolute() else destination/name: expected
                 for name, expected in previous['outputs'].items()}
        if any(path.is_file() and sha256(path) != expected for path, expected in paths.items()):
            raise ValueError(f'Zmieniona zawartość ukończonej oceny: {destination}')
        if all(path.is_file() for path in paths):
            print('Wczytano ukończoną ocenę:', destination)
            return list(paths)
        print('Odtwarzanie brakujących plików oceny:', destination)
    destination.mkdir(parents=True, exist_ok=True)
    outputs = compute()
    write_json(marker, {'status': 'complete', 'signature': signature, 'specification': specification,
                       'outputs': {(Path(p).relative_to(destination).as_posix() if Path(p).is_relative_to(destination)
                                    else Path(p).as_posix()): sha256(p) for p in outputs}})
    return outputs
