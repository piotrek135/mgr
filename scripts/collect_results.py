"""Collect completed calculations without model execution or reference tables."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from thesis3d.artifacts import Artifacts
from thesis3d.reporting.collect import collect

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chapter', choices=('5','6','7','all'), default='all')
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    collect(Artifacts(workspace=args.workspace, output_dir=args.output_dir),
            {5,6,7} if args.chapter == 'all' else {int(args.chapter)})
