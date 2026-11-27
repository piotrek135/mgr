"""Register an existing workspace without copying datasets or running experiments."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from thesis3d.artifacts import import_existing

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace')
    args=parser.parse_args()
    result=import_existing(args.workspace)
    for stage in ('training','inference'):
        complete=sum(r['status']=='complete' for r in result[stage].values())
        print(f'{stage}: {complete}/{len(result[stage])} istniejących artefaktów; żadnych obliczeń.')
