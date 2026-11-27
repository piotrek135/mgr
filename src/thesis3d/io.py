"""Small shared file helpers. Importing this module performs no work."""
import csv
import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def portable_path(value):
    """Translate a user-supplied Windows/WSL path on the current OS."""
    import os
    import re
    value = str(value).replace('\\', '/')
    if os.name == 'nt':
        value = re.sub(r'^/mnt/([a-z])/', lambda m: m[1].upper()+':/', value)
    else:
        value = re.sub(r'^([A-Za-z]):/', lambda m: '/mnt/'+m[1].lower()+'/', value)
    return Path(value).expanduser().resolve()


def repository_root(start=None):
    for path in (Path(start or __file__).resolve(), *Path(start or __file__).resolve().parents):
        if (path / 'configs/experiments.json').is_file() and (path / 'pyproject.toml').is_file():
            return path
    raise FileNotFoundError('Nie znaleziono repozytorium publikacyjnego.')
