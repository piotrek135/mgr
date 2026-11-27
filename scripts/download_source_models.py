"""Download only original KITTI checkpoints, verifying their recorded SHA-256."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import urllib.request
from thesis3d.artifacts import Artifacts
from thesis3d.io import read_json,sha256

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--workspace',type=Path)
    args=parser.parse_args();store=Artifacts(workspace=args.workspace)
    for name,record in read_json(store.repository/'configs/source_models.json').items():
        path=store.path(record['path'],required=False)
        if path.exists():
            actual=sha256(path)
            if actual!=record['sha256']:
                raise ValueError(f'Niezgodny plik: {path}\nOczekiwano SHA-256: {record["sha256"]}\nOtrzymano SHA-256: {actual}')
            print('Zachowano istniejące wagi:',name,flush=True);continue
        print(name,record['url'],'->',path,flush=True)
        if args.execute:
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix('.partial')
            if not temporary.is_file() or sha256(temporary)!=record['sha256']:
                urllib.request.urlretrieve(record['url'],temporary)
            actual=sha256(temporary)
            if actual!=record['sha256']:
                raise ValueError(f'Niepoprawny skrót pobranych wag: {name}\nURL: {record["url"]}\nOczekiwano SHA-256: {record["sha256"]}\nOtrzymano SHA-256: {actual}')
            temporary.replace(path)
            print('Gotowe:',name,'SHA-256:',actual,flush=True)
    if not args.execute:print('Tylko plan; pobieranie wymaga --execute.')
