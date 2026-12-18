"""Binary segmentation. Overlap pools pixels; boundary distances are per slice."""
import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure, distance_transform_edt


def confusion(p, g):
    return np.asarray([(p & g).sum(), (p & ~g).sum(), (~p & g).sum(), (~p & ~g).sum()], dtype=np.int64)


def overlap(counts):
    tp, fp, fn, tn = map(int, counts)
    def ratio(n, d):
        return n / d if d else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, dice=(2*tp+1)/(2*tp+fp+fn+1),
                iou=(tp+1)/(tp+fp+fn+1), precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                specificity=ratio(tn, tn+fp), accuracy=ratio(tp+tn, tp+fp+fn+tn),
                f1=ratio(2*tp, 2*tp+fp+fn))


def distances(p, g, spacing):
    if not p.any() or not g.any():
        if not p.any() and not g.any():
            return dict(hd95=0., asd=0., status='both_empty')
        return dict(hd95=None, asd=None, status='one_empty_infinite')
    st = generate_binary_structure(2, 1)
    ps = p ^ binary_erosion(p, structure=st)
    gs = g ^ binary_erosion(g, structure=st)
    ds = np.concatenate([distance_transform_edt(~gs, sampling=spacing)[ps],
                         distance_transform_edt(~ps, sampling=spacing)[gs]])
    return dict(hd95=float(np.percentile(ds, 95)), asd=float(ds.mean()), status='finite')


def summarize(rows):
    valid = [r for r in rows if r['status'] != 'one_empty_infinite']
    totals = [sum(r[k] for r in rows) for k in ('tp', 'fp', 'fn', 'tn')]
    return dict(**overlap(totals), samples=len(rows), valid_pairs=len(valid),
                empty_mismatches=len(rows)-len(valid),
                hd95=float(np.mean([r['hd95'] for r in valid])) if valid else None,
                asd=float(np.mean([r['asd'] for r in valid])) if valid else None)
