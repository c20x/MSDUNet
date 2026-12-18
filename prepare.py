"""Build a private split index. Does not copy, rename or modify input images."""
import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

SPLITS = ('train', 'val', 'test')
PRESETS = {
    'Prostate158': [(70, 395), (12, 64), (19, 102)],
    'HY': [(82, 276), (11, 39), (20, 68)],
    'BreastDM': [(21, 214), (3, 39), (6, 36)],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def patient_id(dataset, name):
    stem = Path(name).stem
    if dataset == 'Prostate158':
        match = re.fullmatch(r'(\d+)_t2.*slice_?\d+', stem, re.I)
        if match:
            return match.group(1).zfill(3)
    elif dataset == 'BreastDM':
        match = re.fullmatch(r'(.+?)_SUB1_.+', stem, re.I)
        if match:
            return match.group(1)
    elif '_' in stem and stem.rsplit('_', 1)[0]:
        return stem.rsplit('_', 1)[0]
    raise ValueError(f'Unexpected {dataset} filename. Check patient_id() and the input dataset.')


def check(rows):
    patients, images, counts = set(), set(), {}
    for split in SPLITS:
        group = [r for r in rows if r['split'] == split]
        ids = {r['patient'] for r in group}
        digests = {r['image_sha256'] for r in group}
        if not ids or patients & ids or images & digests:
            raise ValueError(f'{split}: empty subset, patient overlap or duplicate image across splits')
        patients.update(ids)
        images.update(digests)
        counts[split] = {'patients': len(ids), 'slices': len(group)}
    if sum(x['slices'] for x in counts.values()) != len(rows):
        raise ValueError('Unknown split')
    return counts


def file_names(folder):
    return {p.name for p in folder.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg') and p.is_file()}


def build(dataset, root, spacing_file=None, existing=False):
    root = root.resolve()
    auto = not existing and dataset != 'Prostate158'
    if auto and (root/'val').exists():
        raise ValueError('Found val/. Use --existing to preserve a three-way split.')
    if spacing_file and dataset != 'Prostate158':
        raise ValueError('Only Prostate158 supports calibrated spacing in this protocol.')
    spacing = json.loads(spacing_file.read_text(encoding='utf-8-sig'))['records'] if spacing_file else {}
    rows = []
    for source in (('train', 'test') if auto else SPLITS):
        images, masks = root/source/'images', root/source/'masks'
        names = file_names(images)
        if not names or names != file_names(masks):
            raise ValueError(f'{source}: expected nonempty, identically named image/mask pairs')
        for name in sorted(names):
            row = dict(patient=patient_id(dataset, name), split=source, source=source, name=name,
                       image_sha256=sha(images/name), mask_sha256=sha(masks/name))
            if spacing_file and source == 'test':
                sp = spacing[name]
                if any(row[k] != sp[k] for k in ('image_sha256', 'mask_sha256')):
                    raise ValueError('Spacing map does not match the input pair')
                dims, mm = sp['native_shape_rc'], sp['native_spacing_rc_mm']
                step = [n * s / 256 for n, s in zip(dims, mm)]
                if len(step) != 2 or not all(math.isfinite(s) and s > 0 for s in step):
                    raise ValueError('Invalid spacing')
                row['spacing_rc'] = step
            rows.append(row)
    excluded = 0
    if auto:
        test = {r['patient'] for r in rows if r['split'] == 'test'}
        overlap = [r for r in rows if r['split'] == 'train' and r['patient'] in test]
        if overlap and (dataset != 'HY' or len(overlap) != 15 or len({r['patient'] for r in overlap}) != 4):
            raise ValueError('Unexpected train/test patient overlap; inspect source data')
        excluded = len(overlap)
        rows = [r for r in rows if r['split'] == 'test' or r['patient'] not in test]
        pool = sorted({r['patient'] for r in rows if r['split'] == 'train'})
        random.Random(42).shuffle(pool)
        val = set(pool[PRESETS[dataset][0][0]:])
        for r in rows:
            if r['patient'] in val:
                r['split'] = 'val'
    counts = check(rows)
    if not existing and [(v['patients'], v['slices']) for v in counts.values()] != PRESETS[dataset]:
        raise ValueError(f'Counts differ from preset: {counts}. Check inputs or use --existing with three folders.')
    official = root/'manifest.json'
    if dataset == 'Prostate158' and not existing:
        if not official.exists():
            raise ValueError('Official manifest.json required for preset; use --existing for your own split.')
        metadata = json.loads(official.read_text(encoding='utf-8-sig'))
        for row in rows:
            if row['patient'] not in metadata['official_patient_ids'][row['split']]:
                raise ValueError('Patient outside official split')
    return dict(dataset=dataset, root=str(root), split_seed=42 if auto else None,
                excluded_train_slices=excluded, counts=counts, unit='mm' if spacing_file else 'px', rows=rows)


def load(path, root=None):
    manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    if check(manifest['rows']) != manifest['counts']:
        raise ValueError('Invalid manifest counts')
    for r in manifest['rows']:
        if patient_id(manifest['dataset'], r['name']) != r['patient']:
            raise ValueError('Invalid patient assignment')
    manifest['root'] = Path(root or manifest['root'])
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=PRESETS, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--spacing', type=Path, help='Verified Prostate158 test spacing JSON')
    parser.add_argument('--existing', action='store_true', help='Use existing train/val/test folders and custom counts')
    args = parser.parse_args()
    data = build(args.dataset, args.root, args.spacing, args.existing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError('Use a new --out path to avoid replacing a fixed split')
    save_json(args.out, data)
    print(args.dataset, data['counts'], 'excluded:', data['excluded_train_slices'], 'unit:', data['unit'])


if __name__ == '__main__':
    main()
