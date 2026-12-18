"""Evaluate only the validation-selected model after training has completed."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import torch
from PIL import Image
from dataset import loader
from metrics import confusion, overlap, distances, summarize
from model import make_model
from prepare import load, save_json, sha


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--save-masks', action='store_true')
    a = parser.parse_args()
    torch.set_num_threads(4)
    out = a.run/'test'
    if out.exists():
        parser.error('Test output already exists. No repeated evaluation or overwrite.')
    picked = json.loads((a.run/'selection.json').read_text(encoding='utf-8'))
    config = json.loads((a.run/'config.json').read_text(encoding='utf-8'))
    weights = a.run/'best_validation.pth'
    if sha(a.run/'config.json') != picked['config_sha256'] or sha(weights) != picked['weights_sha256']:
        raise ValueError('Selected checkpoint or run configuration changed')
    if sha(a.manifest) != config['manifest_sha256']:
        raise ValueError('Use the exact split manifest used for training')
    m = load(a.manifest, a.root)
    batches = loader(m, 'test', a.batch_size, a.workers)
    model = make_model(config['variant'])
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    model.to(a.device).eval()
    patients = defaultdict(list)
    rows, masks = [], []
    for x, y in batches:
        logits, _ = model(x.to(a.device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Non-finite predictions')
        for p, g in zip((logits.sigmoid() > config['threshold']).cpu().numpy()[:, 0], y.numpy()[:, 0] > 0.5):
            r = batches.dataset.rows[len(rows)]
            step = r['spacing_rc'] if m['unit'] == 'mm' else (1., 1.)
            row = dict(name=r['name'], patient=r['patient'], unit=m['unit'],
                       **overlap(confusion(p, g)), **distances(p, g, step))
            rows.append(row)
            patients[r['patient']].append(row)
            if a.save_masks:
                masks.append(Image.fromarray(p.astype('uint8') * 255))
    if len(rows) != m['counts']['test']['slices']:
        raise RuntimeError('Incomplete test evaluation')
    patient_rows = [dict(patient=k, unit=m['unit'], **summarize(v)) for k, v in sorted(patients.items())]
    report = dict(dataset=m['dataset'], seed=config['seed'], variant=config['variant'],
                  selected_epoch=picked['best_epoch'], val_dice=picked['val_dice'],
                  distance_unit=m['unit'], patients=len(patients), **summarize(rows))
    out.mkdir()
    write_csv(out/'slices.csv', rows)
    write_csv(out/'patients.csv', patient_rows)
    if masks:
        (out/'masks').mkdir()
        for r, image in zip(rows, masks):
            image.save(out/'masks'/(r['name']+'.png'))
    save_json(out/'metrics.json', report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
