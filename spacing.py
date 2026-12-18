"""Verify the exported Prostate158 T2 slices and derive their in-plane spacing."""
import argparse
from pathlib import Path
import re
import nibabel as nib
import numpy as np
from PIL import Image
from prepare import save_json, sha, patient_id, file_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Root containing test/images and test/masks')
    parser.add_argument('--nifti', type=Path, required=True, help='Directory containing one T2 folder per patient')
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    records = {}
    last = None
    for name in sorted(file_names(a.root/'test'/'images')):
        pid = patient_id('Prostate158', name)
        z = int(re.search(r'slice_?(\d+)$', Path(name).stem, re.I).group(1))
        if pid != last:
            img = nib.load(str(a.nifti/pid/'t2.nii.gz'))
            seg = nib.load(str(a.nifti/pid/'t2_tumor_reader1.nii.gz'))
            axes = img.affine[:3, :2]
            if (img.header.get_xyzt_units()[0] != 'mm' or img.shape != seg.shape
                    or not np.allclose(img.affine, seg.affine) or abs(axes[:, 0] @ axes[:, 1]) >= 1e-5):
                raise ValueError('Expected matching orthogonal T2 and mask grids in mm')
            data, labels = img.get_fdata(), seg.get_fdata()
            last = pid
        v = data[:, :, z]
        scaled = (v-v.min()) / np.ptp(v) if np.ptp(v) else np.zeros_like(v)
        ip, mp = a.root/'test'/'images'/name, a.root/'test'/'masks'/name
        with Image.open(ip) as x, Image.open(mp) as y:
            image_ok = np.array_equal(np.flipud((scaled*255).astype('uint8')), np.asarray(x.convert('L')))
            mask_ok = np.array_equal(np.flipud(labels[:, :, z] > 0), np.asarray(y.convert('L')) > 0)
        if not image_ok or not mask_ok:
            raise ValueError('PNG and original slice differ; cannot assign physical spacing')
        records[name] = dict(native_shape_rc=list(v.shape), native_spacing_rc_mm=np.linalg.norm(axes, axis=0).tolist(),
                             image_sha256=sha(ip), mask_sha256=sha(mp))
    if not records or a.out.exists():
        raise ValueError('Need nonempty test images and a new output path')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(a.out, dict(records=records))
    print('Verified T2 slices:', len(records))


if __name__ == '__main__':
    main()
