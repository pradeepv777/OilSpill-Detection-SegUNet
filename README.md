# Marine Oil Spill Detection with SegUNet

A PyTorch semantic segmentation pipeline for detecting marine oil spills in SAR (Synthetic Aperture Radar) satellite imagery from ALOS-2 PALSAR and Sentinel-1. Its centerpiece is **SegUNet**, a hybrid encoder-decoder that fuses SegNet's max-unpooling indices with U-Net's skip connections and an `8x8` bottleneck, achieving **73.70% IoU**, **84.86% F1/Dice**, and **97.25% ROC-AUC** on 1,615 held-out test images.

---

## Why SegUNet

Each pixel in a `256x256` grayscale SAR image is classified as either **oil spill** or **background**.

- **SegNet** preserves crisp boundary placement with `max_unpool2d` indices, but drops context without skip connections (**67.49%** test IoU).
- **U-Net** retains rich multi-scale features via skip connections, but produces softer boundaries and more false alarms (**72.36%** test IoU).
- **SegUNet** combines both: 5 encoder blocks store max-pooling indices *and* pre-pool feature maps, an `8x8` bottleneck captures wider ocean context to filter out calm-water look-alikes, and each decoder block concatenates the unpooled features with the matching skip connection before `DoubleConv`.

All three neural models were trained with the **exact same apples-to-apples recipe** (`50` epochs, `BCE + Dice` loss, random horizontal/vertical flips, `--val-split 0.1` with fixed seed `42`, `--batch-size 32`, `Adam lr=1e-3`, `fp16` mixed precision on 2x Tesla T4). SegUNet beat both baselines on every overall metric while training **~21% faster** (~71 s/ep vs ~90 s/ep) and staying **19% smaller** (**96.2 MB** vs 118.5 MB) than U-Net.

![All Models Visual Comparison](evaluation/comparisons/all_models_visual_comparison.png)

---

## Results

All four models were evaluated on the exact same held-out test set: **1,615 image/mask pairs** (776 PALSAR + 839 Sentinel = 105,840,640 pixels), resized with bilinear interpolation and thresholded at `0.5`.

![All Models Metrics Bar Chart](evaluation/comparisons/all_models_metrics_bar.png)

| Metric | Otsu Baseline | SegNet | U-Net | SegUNet |
|---|---:|---:|---:|---:|
| Accuracy | 60.33% | 90.25% | 91.26% | **91.79%** |
| Precision | 37.85% | **83.97%** | 80.62% | 81.81% |
| Recall | 80.92% | 77.47% | 87.60% | **88.15%** |
| Specificity | 53.05% | **94.77%** | 92.56% | 93.07% |
| F1 / Dice | 51.58% | 80.59% | 83.97% | **84.86%** |
| IoU | 34.75% | 67.49% | 72.36% | **73.70%** |
| ROC-AUC | 84.09% | 95.76% | 96.91% | **97.25%** |
| Avg Precision | 67.03% | 90.00% | 92.69% | **93.43%** |
| Best Epoch (val loss) | - | 46 | 48 | 49 |
| Train Speed (2x T4) | - | ~50 s/ep | ~90 s/ep | ~71 s/ep |
| Checkpoint Size | - | 62.9 MB | 118.5 MB | 96.2 MB |

*Controlled apples-to-apples comparison: all three neural models share the exact same 5,810 train / 645 val split (seed `42`), `BCE+Dice` loss, random flips, `50` epochs, `batch-size 32`, `Adam lr=1e-3`, `fp16` AMP, and 1,615 held-out test images (105,840,640 pixels).*

![Training Curves](evaluation/comparisons/all_models_training_curves.png)

---

## Real-World Case Studies

- [Prestige Tanker Oil Spill (Galicia Coast, Spain)](evaluation/comparisons/prestige_oilspill_comparison.png)
- [Tuapse Oil Spill (Black Sea)](evaluation/comparisons/tuapse_oil_spill_test.png)

---

## Dataset

```text
dataset/
├── train/
│   ├── palsar/        # 3,101 *_sat.jpg + *_mask.png pairs (co-located)
│   └── sentinel/      # 3,354 *_sat.jpg + *_mask.png pairs (co-located)
└── test/
    ├── palsar/
    │   ├── sat/       # 776 *_sat.jpg
    │   └── gt/        # 776 *_mask.png
    └── sentinel/
        ├── sat/       # 839 *_sat.jpg
        └── gt/        # 839 *_mask.png
```

- **PALSAR**: L-band SAR from ALOS-2 (3,101 train / 776 test pairs)
- **Sentinel**: C-band SAR from Sentinel-1 (3,354 train / 839 test pairs)
- Images are grayscale JPEGs; masks are binary PNGs (oil spill = white, background = black)
- Test images and masks are paired by filename stem (`*_sat` to `*_mask`) and fail fast if a mask is missing.

---

## Project Structure

```text
OilSpill-Detection-SegUNet/
├── baseline/
│   └── run_baseline.py        # Otsu thresholding baseline + reports/plots
├── dataset/                   # SAR images and ground-truth masks (gitignored)
├── evaluation/
│   ├── segnet/                # SegNet confusion matrix, ROC, PR, metrics CSV
│   ├── unet/                  # U-Net confusion matrix, ROC, PR, metrics CSV
│   ├── segunet/               # SegUNet confusion matrix, ROC, PR, metrics CSV
│   └── comparisons/           # 4-way charts & real-world case studies
├── models/
│   └── saved_models/          # Saved .pth checkpoints (gitignored)
├── outputs/
│   ├── training_plots/
│   │   ├── segnet/            # SegNet curves, CSV, hyperparameters
│   │   ├── unet/              # U-Net curves & CSV
│   │   └── segunet/           # SegUNet curves & CSV
│   └── sample_outputs/        # 4-way side-by-side test comparisons
├── tests/
│   └── test_smoke.py          # Model shapes, dataset pairing, metric math checks
├── dataset.py                 # OilSpillDataset (PyTorch Dataset + optional flips)
├── model.py                   # SegNet, UNet, SegUNet, MODELS dict, get_device()
├── train.py                   # Training loop (AMP, DataParallel, val split, BCE+Dice)
├── evaluate.py                # Batched test evaluation & plots
├── predict.py                 # Single-image inference with contour overlay
└── requirements.txt
```

---

## Setup

**Python 3.9+** recommended.

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
```

GPU acceleration is auto-detected for CUDA (with automatic `fp16` AMP and multi-GPU `DataParallel`), Apple MPS, and DirectML.

---

## Usage

### Train

```bash
python train.py --arch segunet --loss bce_dice --augment --epochs 50 --batch-size 32 --lr 1e-3 --val-split 0.1 --num-workers 4
```

| Argument | Default | Description |
|---|---|---|
| `--arch` | `segnet` | Architecture: `segnet`, `unet`, `segunet` |
| `--loss` | `bce` | Loss function: `bce`, `bce_dice` |
| `--augment` | off | Enable random horizontal/vertical flips on train split |
| `--epochs` | `100` | Number of training epochs |
| `--batch-size` | `2` | Batch size |
| `--lr` | `1e-3` | Initial learning rate (Adam + `ReduceLROnPlateau`) |
| `--sensor` | `both` | Sensor subset: `palsar`, `sentinel`, `both` |
| `--val-split` | `0.1` | Fraction of training data held out for validation |
| `--num-workers` | `0` | `DataLoader` worker processes |

Saves `{arch}_best_model.pth`, `{arch}_epoch{N}.pth` (every 10 epochs), and `{arch}_final_model.pth` to `models/saved_models/`, plus training curves and `training_history.csv` to `outputs/training_plots/{arch}/`.

### Evaluate

```bash
python evaluate.py --arch segunet --checkpoint models/saved_models/segunet_best_model.pth --output evaluation/segunet --batch-size 32
```

| Argument | Default | Description |
|---|---|---|
| `--arch` | `segnet` | Architecture: `segnet`, `unet`, `segunet` |
| `--checkpoint` | `models/saved_models/segnet_best_model.pth` | Path to model checkpoint |
| `--sensor` | `both` | Sensor subset: `palsar`, `sentinel`, `both` |
| `--output` | `evaluation/segnet` | Directory for evaluation outputs |
| `--batch-size` | `4` | Evaluation batch size |

Produces `confusion_matrix.png`, `roc_curve.png`, `pr_curve.png`, and `metrics_summary.csv`.

### Predict (single image)

```bash
python predict.py --arch segunet --image dataset/test/palsar/sat/10003_sat.jpg --checkpoint models/saved_models/segunet_best_model.pth --output outputs/
```

Saves a 3-panel figure (original SAR image, predicted mask, red-contour overlay).

### Smoke tests

```bash
python tests/test_smoke.py -v
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `torch` | Models, training, AMP, inference |
| `torchvision` | Image/mask transforms |
| `numpy` | Array operations |
| `opencv-python` | Otsu baseline & contour overlays |
| `scikit-learn` | ROC, PR curves, AP |
| `matplotlib` | Plot generation |
| `tqdm` | Training progress bars |
