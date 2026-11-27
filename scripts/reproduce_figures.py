"""Generate chapter 5–7 figures/tables from saved results; no research jobs."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from thesis3d.reporting.results import Results
from thesis3d.reporting.plots import (
    adaptation_figures, geometry_figures, minority_figure, temporal_figures,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables', type=Path, help='Alternate collected tables; default: published reference')
    parser.add_argument('--chapter', choices=('5','6','7','all'), default='all')
    args = parser.parse_args()
    import matplotlib.pyplot as plt
    results = Results(ROOT)
    if args.tables:
        results.reference = args.tables.resolve()
    else:
        results.verify_reference()
    for number, table_reader, plotter in (
        ('5', results.chapter5, adaptation_figures),
        ('6', results.chapter6, geometry_figures),
        ('7', results.chapter7, temporal_figures),
    ):
        if args.chapter not in ('all', number):
            continue
        chapter, tables = 'ch0'+number, table_reader()
        results.export_tables(tables, ROOT/'outputs'/chapter/'tables')
        plotter(results, ROOT/'outputs'/chapter/'figures')
        plt.close('all')
    if args.chapter in ('all', '5'):
        minority_figure(results, ROOT/'outputs/ch05/figures')
    plt.close('all')
    print('Gotowe: outputs/ch05, outputs/ch06, outputs/ch07. Bez treningu i inferencji.')


if __name__ == '__main__':
    main()
