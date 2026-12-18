# MSDUNet

Patient-level training, validation and testing for 2D MRI lesion segmentation.

This standalone implementation trains the 2D MSDUNet segmentation model and its learned/constant prior variants. It implements a **new validation-selected protocol**. It does not reproduce historical best-test-selected scores. No training images, patient lists, weights, or historical results are bundled. This package covers MSDUNet, not third-party baselines such as nnU-Net.

## Setup

Use a fresh environment (tested with Python 3.9.21 and PyTorch 2.6.0). Install the PyTorch build appropriate for the host, then `python -m pip install -r requirements.txt`. Run commands from this directory. Use `--device cpu` for a CPU run. CUDA is used when available. On Windows start with `--workers 0` (default).

## Prepare input

Start with exported 2D grayscale MRI slices. Each split has `images/` and `masks/` with exactly matching filenames (PNG/JPEG). Use a binary foreground mask (0/255 or 0/1). The code verifies patient disjointness, image-file hashes across splits, and image/mask pairing. Identifiers are inferred from filenames; adapt `patient_id()` before preparing a different export. Check identifiers against the source cohort. Keep generated manifests and outputs private.

| Dataset | Train patients / images | Validation | Test | Default epochs |
|---|---:|---:|---:|---:|
| Prostate158 T2 | 70 / 395 | 12 / 64 | 19 / 102 | 50 |
| HY | 82 / 276 | 11 / 39 | 20 / 68 | 50 |
| BreastDM SUB1 | 21 / 214 | 3 / 39 | 6 / 36 | 100 |

- **Prostate158**: use lesion-bearing T2 PNGs with names like `001_t2_slice_7.png` in `train/`, `val/`, `test/` derived from the official patient lists. The preset checks `ROOT/manifest.json` with `official_patient_ids` mapping `train`, `val`, `test` to lists of zero-padded three-character ID strings. If you already have the three folders but not the official metadata, use `--existing`. This checks patient disjointness but does not certify official membership.
- **HY**: provide `train/` and `test/`. The patient ID precedes the last underscore in `<id>_<slice>.png`. When using the original export, exclude the 15 training images of the four patients also present in test. Already audited input without duplicates is supported.
- **BreastDM**: provide `train/` and `test/` for the single subtraction phase SUB1 only, with `<id>_SUB1_<slice>.png`. Do not supply all eight phases.
- For the two-way HY and BreastDM inputs, the test set stays fixed. Sort the remaining training IDs lexicographically and shuffle separately with Python `random.Random(42)`. Assign the first 82 or 21 patients to training and the remainder to validation. The training seed never changes the split. Presets enforce the table counts. For user-supplied, already disjoint `train/val/test` directories, add `--existing` to preserve their membership and allow different counts. Preparation creates an index; it does not move files.

```bash
python spacing.py --root data/Prostate158 --nifti data/original_test --out private/spacing.json
python prepare.py --dataset Prostate158 --root data/Prostate158 --spacing private/spacing.json --out private/Prostate158.json
python prepare.py --dataset HY --root data/HY --out private/HY.json
python prepare.py --dataset BreastDM --root data/BreastDM --out private/BreastDM.json
```

`spacing.py` checks the original test NIfTIs (`<id>/t2.nii.gz` and `<id>/t2_tumor_reader1.nii.gz`), the zero-based slice number, vertical flip, per-slice intensity scaling, mask, affine and mm units. No crop is assumed. Omit `spacing.py` and `--spacing` if unavailable; distances will explicitly be in pixels. The physical grid step for each axis is `native_spacing_mm * native_size / 256`.

## Train and evaluate

```bash
python train.py --manifest private/HY.json --run runs/hy42 --seed 42 --keep-improvements
python test.py --manifest private/HY.json --run runs/hy42 --save-masks
```

`train.py` performs training and validation only. Each run needs a new folder. `history.csv` records training loss and train/validation Dice and IoU. Save `best_validation.pth` at the highest pooled validation Dice (earliest tie), `final_epoch.pth` at the last epoch, and optionally `best_epoch_NNNN.pth` for each improvement. `selection.json` records the selected epoch and hashes. `test.py` checks the manifest, config and weights and evaluates only the selected checkpoint. Existing test results are not overwritten. If moving a dataset, supply the same, unchanged manifest and override `--root` on both commands. Do not publish generated manifests: they contain local paths and patient identifiers.

For sequential runs across datasets and seeds, use a fresh output directory. The following seeds are examples, not a claim about previous experiments. Add `--dry-run` to preview. Use `--epochs 200 --batch-size 8` only for a deliberately changed protocol. The variants are `--variant full` (default), `learned` and `constant`.

```bash
python run.py --manifest private/Prostate158.json private/HY.json private/BreastDM.json --seeds 42 43 44 45 46 --out runs/batch01
```

## Protocol and results

MSDUNet uses base width 64, all four BSB and channel recalibration stages, first-stage multiscale gating and the pooled bottleneck. The learned variant uses separate biased 1x1 projections followed by division by 1.2 and sigmoid at four stages; the constant variant returns 0.5. Training uses Adam (learning rate and weight decay both 1e-4), batch size 6 by default, and no augmentation, pretraining or test-time augmentation. A singleton tail is rebalanced without dropping samples. Loss = 0.4 BCE + 0.4 soft Dice loss + 0.2 boundary-weighted BCE (normalized Canny edge distance, strength 1, sigma 0.05). Resize to 256 x 256 (bilinear images, nearest masks), grayscale / 255; masks >0 for Prostate158, >128 for HY/BreastDM (or >0 for 0/1 masks). Threshold sigmoid outputs at >0.5.

`test/metrics.json`, `test/slices.csv` and `test/patients.csv` report pooled confusion counts and metrics, and 2D boundary distances. Scores are fractions, not percentages. Dice and IoU add one to numerator and denominator; F1 is unsmoothed. Undefined ratios are null. HD95 is the 95th percentile of concatenated bidirectional 4-connected boundary distances. ASD is their mean. One-sided empty masks count as mismatches and are excluded only from the finite boundary means; both empty gives 0. Test overlap includes all slices. Distances are averaged over valid slices; if none qualify, report null. Batch `runs.csv` and `summary.csv` give individual runs, valid run counts, means and sample SD across seeds. Keep test evaluation separate from model selection and report newly measured scores under this protocol.
