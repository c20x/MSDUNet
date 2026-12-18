"""Paired grayscale MRI slices; no stochastic augmentation."""
import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset, DataLoader, RandomSampler
from prepare import sha


class Slices(Dataset):
    def __init__(self, manifest, split):
        self.rows = [r for r in manifest['rows'] if r['split'] == split]
        self.root = manifest['root']
        self.cutoff = 0 if manifest['dataset'] == 'Prostate158' else 128
        self.train = split == 'train'
        for row in self.rows:
            for folder, key in [('images', 'image_sha256'), ('masks', 'mask_sha256')]:
                if sha(self.root/row['source']/folder/row['name']) != row[key]:
                    raise ValueError(f'{split}: {folder} changed after split preparation')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        folder = self.root/r['source']
        with Image.open(folder/'images'/r['name']) as im, Image.open(folder/'masks'/r['name']) as gt:
            if im.size != gt.size:
                raise ValueError('Image/mask size mismatch')
            x = np.asarray(im.convert('L').resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.
            mask = np.asarray(gt.convert('L').resize((256, 256), Image.Resampling.NEAREST))
            # Accept both 0/1 and 0/255 binary masks.
            y = (mask > (0 if mask.max() <= 1 else self.cutoff)).astype(np.float32)
        pair = (torch.from_numpy(x[None]), torch.from_numpy(y[None]))
        if not self.train:
            return pair
        edge = cv2.Canny((y * 255).astype(np.uint8), 0, 1)
        dist = distance_transform_edt(edge == 0).astype(np.float32)
        if dist.max() > 0:
            dist /= dist.max()
        return (*pair, torch.from_numpy(dist[None]))


class TrainBatches:
    """Keep every example; rebalance a singleton tail for batch normalization."""
    def __init__(self, dataset, size, seed):
        if len(dataset) < 2 or size < 2:
            raise ValueError('Training needs at least two examples and batch size >= 2')
        self.sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(seed))
        self.size = size

    def __iter__(self):
        ids = list(self.sampler)
        groups = [ids[i:i+self.size] for i in range(0, len(ids), self.size)]
        if len(groups[-1]) == 1:
            if self.size == 2:
                groups[-2].extend(groups.pop())
            else:
                groups[-1].insert(0, groups[-2].pop())
        yield from groups


def loader(manifest, split, size, workers, seed=0):
    data = Slices(manifest, split)
    kwargs = dict(num_workers=workers, persistent_workers=workers > 0,
                  generator=torch.Generator().manual_seed(seed))
    if split == 'train':
        return DataLoader(data, batch_sampler=TrainBatches(data, size, seed), **kwargs)
    return DataLoader(data, batch_size=size, shuffle=False, **kwargs)
