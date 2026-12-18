"""Run independent train/validation jobs, then test each selected checkpoint once."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys
from prepare import load

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', nargs='+', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device')
    parser.add_argument('--variant', choices=('full', 'constant', 'learned'), default='full')
    parser.add_argument('--keep-improvements', action='store_true')
    parser.add_argument('--save-masks', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    jobs = [(load(m)['dataset'], m) for m in args.manifest]
    if len(set(ds for ds, _ in jobs)) != len(jobs) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Duplicate datasets or seeds')
    if args.out.exists():
        parser.error('Use a new --out directory for each batch')
    if not args.dry_run:
        args.out.mkdir(parents=True)
    reports = []
    for dataset, manifest in jobs:
        for seed in args.seeds:
            run = args.out/dataset/args.variant/f'seed_{seed}'
            common = ['--manifest', str(manifest), '--run', str(run), '--workers', str(args.workers)]
            if args.device:
                common += ['--device', args.device]
            tr = ['--seed', str(seed), '--variant', args.variant, '--batch-size', str(args.batch_size)]
            if args.epochs is not None:
                tr += ['--epochs', str(args.epochs)]
            if args.keep_improvements:
                tr += ['--keep-improvements']
            for script, flags in [('train.py', tr), ('test.py', ['--save-masks'] if args.save_masks else [])]:
                print(dataset, seed, script, run, flush=True)
                if not args.dry_run:
                    subprocess.run([sys.executable, '-B', str(HERE/script), *common, *flags], check=True)
            if not args.dry_run:
                reports.append(json.loads((run/'test'/'metrics.json').read_text(encoding='utf-8')))
    if args.dry_run:
        return
    with (args.out/'runs.csv').open('x', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    with (args.out/'summary.csv').open('x', newline='', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        writer.writerow(['dataset', 'variant', 'metric', 'unit', 'n_valid', 'mean', 'sample_sd'])
        for dataset, _ in jobs:
            group = [r for r in reports if r['dataset'] == dataset]
            for key in ('dice','iou','precision','recall','specificity','accuracy','f1','hd95','asd'):
                values = [r[key] for r in group if r[key] is not None]
                unit = group[0]['distance_unit'] if key in ('hd95','asd') else 'fraction'
                writer.writerow([dataset, args.variant, key, unit, len(values),
                                 statistics.mean(values) if values else None,
                                 statistics.stdev(values) if len(values) >= 2 else None])


if __name__ == '__main__':
    main()
