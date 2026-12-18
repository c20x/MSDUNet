"""Train MSDUNet and select by pooled validation Dice. No test loader here."""
import argparse
import csv
from pathlib import Path
import random
import numpy as np
import torch
from dataset import loader
from loss import CombinedLoss
from model import make_model
from metrics import confusion, overlap
from prepare import load, save_json, sha


def save_weights(model, path):
    tmp = path.with_suffix('.tmp')
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)


def run_epoch(model, batches, device, criterion=None, optimizer=None):
    training = optimizer is not None
    model.train(training)
    counts = np.zeros(4, dtype=np.int64)
    loss_sum = 0.
    with torch.set_grad_enabled(training):
        for x, y, *extra in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x.to(device))
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Non-finite logits')
            if training:
                loss, *_ = criterion(logits, y.to(device), extra[0].to(device))
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss')
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * x.shape[0]
            p = (logits.detach().sigmoid() > 0.5).cpu().numpy()
            counts += confusion(p, y.numpy() > 0.5)
    return overlap(counts), loss_sum / len(batches.dataset) if training else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, help='Override the data root after moving the dataset')
    parser.add_argument('--run', type=Path, required=True, help='New output directory')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, help='Defaults: Prostate158/HY 50, BreastDM 100')
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--variant', choices=('full', 'learned', 'constant'), default='full')
    parser.add_argument('--keep-improvements', action='store_true', help='Archive every validation improvement')
    a = parser.parse_args()
    m = load(a.manifest, a.root)
    if a.epochs is None:
        a.epochs = 100 if m['dataset'] == 'BreastDM' else 50
    if a.epochs < 1 or a.lr <= 0 or a.workers < 0:
        parser.error('Invalid training options')
    if a.run.exists():
        parser.error('--run must be a new directory')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    train = loader(m, 'train', a.batch_size, a.workers, a.seed)
    val = loader(m, 'val', a.batch_size, a.workers, a.seed)
    model = make_model(a.variant).to(a.device)
    criterion = CombinedLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    config = dict(dataset=m['dataset'], counts=m['counts'], split_seed=m['split_seed'],
                  manifest_sha256=sha(a.manifest), variant=a.variant, seed=a.seed,
                  epochs=a.epochs, batch_size=a.batch_size, optimizer='Adam', lr=a.lr,
                  weight_decay=1e-4, loss_weights=[0.4, 0.4, 0.2], threshold=0.5,
                  image_size=256, augmentation=False, selection='max pooled validation Dice, first tie',
                  torch_version=str(torch.__version__), device=a.device,
                  source_sha256={f.name: sha(f) for f in Path(__file__).parent.glob('*.py')})
    a.run.mkdir(parents=True)
    save_json(a.run/'config.json', config)
    best_dice, best_epoch = -1., 0
    best = a.run/'best_validation.pth'
    with (a.run/'history.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'train_loss', 'train_dice', 'train_iou', 'val_dice', 'val_iou', 'improved'])
        for epoch in range(1, a.epochs+1):
            tr, loss = run_epoch(model, train, a.device, criterion, optimizer)
            va, _ = run_epoch(model, val, a.device)
            improved = va['dice'] > best_dice
            if improved:
                best_dice, best_epoch = va['dice'], epoch
                save_weights(model, best)
                if a.keep_improvements:
                    save_weights(model, a.run/f'best_epoch_{epoch:04d}.pth')
            writer.writerow([epoch, loss, tr['dice'], tr['iou'], va['dice'], va['iou'], improved])
            stream.flush()
            print(f"Epoch {epoch}/{a.epochs}: loss={loss:.5f} train={tr['dice']:.5f} "
                  f"val={va['dice']:.5f} best={best_dice:.5f} @ {best_epoch}", flush=True)
    save_weights(model, a.run/'final_epoch.pth')
    save_json(a.run/'selection.json', dict(best_epoch=best_epoch, val_dice=best_dice,
              weights_sha256=sha(best), config_sha256=sha(a.run/'config.json')))


if __name__ == '__main__':
    main()
