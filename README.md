<div align="center">

# Cross-Domain Robustness of CNN vs Transformer Detectors for Underwater Object Detection
**CV703**  

**Abdulla Alshehhi · Buthaina Almulla · Shamma Yaqoob**

<p>
  <img src="https://img.shields.io/badge/Python-3.10-blue" />
  <img src="https://img.shields.io/badge/PyTorch-2.10.0-purple" />
  <img src="https://img.shields.io/badge/CUDA-11.8+-76b900" />
  <img src="https://img.shields.io/badge/Framework-DETR%20%7C%20YOLO-pink" />
</p>
<p>
  <img src="https://img.shields.io/badge/Task-Underwater%20Object%20Detection-0ea5e9" />
  <img src="https://img.shields.io/badge/Status-Reproducible-success" />
</p>

<p>
  This repository contains the code, trained model weights, and reproduction instructions
  for our CV703 final project on <b>cross-domain robustness in underwater object detection</b>.
</p>

</div>

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Data Preparation](#data-preparation)
- [Inference / Evaluation](#inference--evaluation)
- [Training from Scratch](#training-from-scratch)
- [Robustness Evaluation](#robustness-evaluation)
- [Label Noise Audit](#label-noise-audit)
- [Key Results](#key-results)
- [Contact](#contact)


## Overview

This project compares **CNN-based** and **Transformer-based** object detectors under **cross-domain underwater distribution shift**.

We study:

- **DETR** as the Transformer detector
- **YOLO** as the CNN detector
- **DUO** and **RUOD** as underwater detection benchmarks
- **Cross-domain generalization**
- **Corruption robustness**
- **Noise-aware + consistency-based training variants**

> [!IMPORTANT]
> RUOD is filtered to remove overlapping DUO images before cross-domain evaluation.  
> Without this step, evaluation is contaminated by train-test leakage.


## Repository Structure

<details>
<summary><b>Click to expand / collapse</b></summary>

```text
CV703-Underwater-Project/
├── README.md
├── requirements.txt
├── assets/
│   └── method_diagram.svg          # dual-view training methodology diagram
├── checkpoints/                    # all trained model weights
│   ├── detr_duo/                   # DETR baseline trained on DUO
│   ├── detr_ruod/                  # DETR baseline trained on RUOD
│   ├── yolo_duo/                   # YOLO method ablations trained on DUO
│   │   ├── yolo_baseline.pt
│   │   ├── yolo_cons_only.pt
│   │   ├── yolo_weight_only.pt
│   │   └── yolo_full.pt
│   ├── yolo_ruod/                  # YOLO method ablations trained on RUOD
│   └── pretrained/                 # base pretrained weights
│       ├── yolov8s.pt
│       └── yolo26n.pt
├── cleanup_dataset/
│   ├── dedup_phash.py
│   └── filter_ruod_overlap.py
├── experiments/
│   ├── configs/
│   │   ├── duo.yaml
│   │   └── ruod_filtered_v2.yaml
│   ├── 01_dedup_and_dataset_stats.ipynb
│   ├── 02_yolov8_baselines.ipynb
│   ├── 03_detr_baselines.ipynb
│   ├── 04_cross_domain_eval_shared4.ipynb
│   ├── 05_corruptions_robustness_curves.ipynb
│   ├── 06_detr_method_ablations.ipynb
│   ├── 07_yolo_method_ablation_study.ipynb
│   ├── 08_results_visualizations.ipynb
│   └── 09_label_noise_audit.ipynb
├── results/
│   ├── DETR_Baselines/
│   ├── DETR_Ablations/
│   ├── DETR_Corruptions/
│   ├── YOLO_Ablation_DUO/
│   ├── YOLO_Ablation_RUOD/
│   ├── YOLO_Corruptions/
│   ├── figs/
│   └── label_noise_audit/
└── src/
    ├── data/
    │   ├── duo/DUO/
    │   └── RUOD_filtered_v2/
    ├── enhance/
    │   └── enhancer.py
    ├── losses/
    │   ├── consistency.py
    │   └── noise_weighting.py
    ├── models/
    │   ├── DETR/
    │   │   ├── train_detr.py
    │   │   ├── train_detr_method.py
    │   │   └── eval_detr_shared_classes.py
    │   └── YOLO/
    │       ├── train_yolo.py
    │       └── eval_yolo_shared_classes.py
    └── utils/
        ├── coco_to_yolo.py
        ├── results_analysis.py
        └── visualise_predictions.py
````

</details>



## Environment Setup

<details open>
<summary><b>Click to expand / collapse</b></summary>

### Requirements

* Linux (tested on Ubuntu 22.04)
* CUDA 11.8 or newer
* NVIDIA GPU with at least **12 GB VRAM**

### Install

```bash
# 1. Create conda environment
conda create -n cv703-uw python=3.10.12 -y
conda activate cv703-uw

# 2. Install dependencies
pip install -r requirements.txt
```

### Verify installation

```bash
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "from transformers import DetrForObjectDetection; print('transformers OK')"
python -c "from ultralytics import YOLO; print('ultralytics OK')"
```

</details>



## Data Preparation

<details open>
<summary><b>Click to expand / collapse</b></summary>

### Download the datasets

* [DUO Dataset](https://github.com/chongweiliu/DUO)
* [RUOD Dataset](https://github.com/xiaoDetection/RUOD)

### Expected directory layout

#### DUO — place under `src/data/duo/DUO/`

```text
images/train/*.jpg
images/test/*.jpg
annotations/instances_train.json
annotations/instances_test.json
```

#### RUOD — place under `src/data/RUOD/`

```text
RUOD_pic/train/*.jpg
RUOD_pic/test/*.jpg
RUOD_ANN/instances_train.json
RUOD_ANN/instances_test.json
```

### Dataset deduplication

RUOD contains roughly **3,000 images overlapping with DUO**. Remove them before evaluation.

```bash
# Step 1: remove exact duplicates
python cleanup_dataset/filter_ruod_overlap.py \
  --ruod_root src/data/RUOD \
  --exact_csv cleanup_dataset/cleanup_reports/duo_ruod_phash_matches_exact.csv \
  --out_root src/data/RUOD_filtered

# Step 2: remove near-duplicates (pHash threshold 4)
python cleanup_dataset/filter_ruod_overlap.py \
  --ruod_root src/data/RUOD_filtered \
  --exact_csv cleanup_dataset/cleanup_reports/duo_ruod_filtered_phash_matches_exact.csv \
  --near_csv  cleanup_dataset/cleanup_reports/duo_ruod_filtered_phash_matches_near.csv \
  --remove_near --near_thr 4 \
  --out_root src/data/RUOD_filtered_v2

# Step 3: verify no near-duplicates remain
python cleanup_dataset/dedup_phash.py \
  --a src/data/duo/DUO/images \
  --b src/data/RUOD_filtered_v2/images \
  --threshold 4
```

### Convert COCO annotations to YOLO format

```bash
# DUO train
python src/utils/coco_to_yolo.py \
  --coco src/data/duo/DUO/annotations/instances_train.json \
  --images_dir src/data/duo/DUO/images/train \
  --out_labels src/data/duo/DUO/labels/train \
  --id_mode contiguous0

# DUO test
python src/utils/coco_to_yolo.py \
  --coco src/data/duo/DUO/annotations/instances_test.json \
  --images_dir src/data/duo/DUO/images/test \
  --out_labels src/data/duo/DUO/labels/test \
  --id_mode contiguous0

# RUOD train
python src/utils/coco_to_yolo.py \
  --coco src/data/RUOD_filtered_v2/RUOD_ANN/instances_train.json \
  --images_dir src/data/RUOD_filtered_v2/images/train \
  --out_labels src/data/RUOD_filtered_v2/labels/train \
  --id_mode contiguous0

# RUOD test
python src/utils/coco_to_yolo.py \
  --coco src/data/RUOD_filtered_v2/RUOD_ANN/instances_test.json \
  --images_dir src/data/RUOD_filtered_v2/images/test \
  --out_labels src/data/RUOD_filtered_v2/labels/test \
  --id_mode contiguous0
```

### Shared-class mapping

```text
holothurian -> 0
echinus     -> 1
scallop     -> 2
starfish    -> 3
```

</details>



## Inference / Evaluation

<details open>
<summary><b>Click to expand / collapse</b></summary>

All trained weights are stored in `checkpoints/`. Results can be reproduced without retraining.

### DETR — in-domain (DUO -> DUO)

```bash
python src/models/DETR/eval_detr_shared_classes.py \
    --img_root    src/data/duo/DUO/images/test \
    --gt_coco     src/data/duo/DUO/annotations/instances_test.json \
    --weights     checkpoints/detr_duo \
    --num_classes 4 \
    --out_dir     results/eval_detr_duo_on_duo
```

### DETR — cross-domain (DUO -> RUOD, shared 4 classes)

```bash
python src/models/DETR/eval_detr_shared_classes.py \
    --img_root    src/data/RUOD_filtered_v2/images/test \
    --gt_coco     src/data/RUOD_filtered_v2/RUOD_ANN/instances_test.json \
    --weights     checkpoints/detr_duo \
    --num_classes 4 \
    --shared_eval \
    --out_dir     results/eval_detr_duo_on_ruod
```

### YOLO — cross-domain (DUO -> RUOD, shared 4 classes)

```bash
python src/models/YOLO/eval_yolo_shared_classes.py \
    --weights     checkpoints/yolo_duo/yolo_baseline.pt \
    --data_yaml   experiments/configs/duo.yaml \
    --images_dir  src/data/RUOD_filtered_v2/images/test \
    --gt_coco     src/data/RUOD_filtered_v2/RUOD_ANN/instances_test.json \
    --out_dir     results/eval_yolo_duo_on_ruod
```

Each evaluation script writes:

* `preds.json`
* `metrics.json`

### Notebook entry points

| Notebook                                 | Purpose                               |
| - | - |
| `01_dedup_and_dataset_stats.ipynb`       | Dataset deduplication and statistics  |
| `02_yolov8_baselines.ipynb`              | YOLO baseline training                |
| `03_detr_baselines.ipynb`                | DETR baseline training                |
| `04_cross_domain_eval_shared4.ipynb`     | Cross-domain and in-domain evaluation |
| `05_corruptions_robustness_curves.ipynb` | Corruption robustness curves          |
| `06_detr_method_ablations.ipynb`         | DETR ablation training and evaluation |
| `07_yolo_method_ablation_study.ipynb`    | YOLO ablation training and evaluation |
| `08_results_visualizations.ipynb`        | Paper figures and tables              |
| `09_label_noise_audit.ipynb`             | Label noise audit (auto-scan → review → adjusted mAP) |

</details>



## Training from Scratch

<details>
<summary><b>Click to expand / collapse</b></summary>

Training takes roughly **10+ hours per model** on one GPU.

### DETR baseline

```bash
# Train on DUO
python src/models/DETR/train_detr.py \
    --img_root   src/data/duo/DUO/images/train \
    --ann_train  src/data/duo/DUO/annotations/instances_train.json \
    --num_classes 4 --epochs 50 --batch 2 --lr 1e-5 \
    --out checkpoints/detr_duo

# Train on RUOD
python src/models/DETR/train_detr.py \
    --img_root   src/data/RUOD_filtered_v2/images/train \
    --ann_train  src/data/RUOD_filtered_v2/RUOD_ANN/instances_train.json \
    --num_classes 10 --epochs 50 --batch 2 --lr 1e-5 \
    --out checkpoints/detr_ruod
```

### YOLO baseline

```bash
python src/models/YOLO/train_yolo.py \
    --data   experiments/configs/duo.yaml \
    --model  checkpoints/pretrained/yolov8s.pt \
    --epochs 50 --batch 16 --imgsz 640 \
    --name   yolo_duo
```

### Method ablations

* **DETR**: `06_detr_method_ablations.ipynb`
* **YOLO**: `07_yolo_method_ablation_study.ipynb`

</details>



## Robustness Evaluation

<details>
<summary><b>Click to expand / collapse</b></summary>

```bash
jupyter notebook experiments/05_corruptions_robustness_curves.ipynb
```

This notebook generates corrupted versions of the DUO test set at severity levels **1–5** for:

* attenuation
* haze
* turbidity
* blur

and evaluates the chosen detector on each.

</details>



## Label Noise Audit

<details open>
<summary><b>Click to expand / collapse</b></summary>

```bash
jupyter notebook experiments/09_label_noise_audit.ipynb
```

A four-section interactive audit pipeline for identifying label noise in the evaluation sets:

**Section 1 — Auto-scan**  
Scans all `results/` eval folders (except corruptions and `YOLO_Ablation_DUO_No_Enhanced_Img`) for high-confidence unmatched predictions (score ≥ 0.30, IoU < 0.10 with any GT box). Saves `auto_scan_summary.csv`.

**Section 2 — Reviewer split**  
Top 120 images by unmatched-prediction count are split round-robin across three reviewers (A / B / C), deduplicating on physical filename so no image is assigned twice.

**Section 3 — Interactive review widget**  
Each reviewer opens the widget for their queue. For each image:
- GT boxes are drawn in class colors (no text labels)
- Unmatched model predictions are drawn in yellow
- A dropdown selects which prediction box to inspect
- A dropdown assigns one of five verdicts: `CONFIRMED_UNLABELLED`, `GT_MISLABEL`, `CLASS_CONFUSION`, `FALSE_POSITIVE`, `AMBIGUOUS`
- An optional free-text notes field
- Findings are appended to `findings_reviewer_X.csv`

**Section 4 — Merge and analysis**  
Merges all reviewer CSVs, plots verdict distributions, and computes:

| Output | Description |
| - | - |
| `adjusted_metrics.csv` | Full-test mAP after patching GT with confirmed missing annotations |
| `adjusted_metrics_subset.csv` | mAP on audited images only (original vs patched), with ΔmAP |
| `label_noise_rates.csv` | Missing-label and mislabel rates vs both full test set and audited subset |

**Verdict taxonomy**

| Verdict | Meaning |
| - | - |
| `CONFIRMED_UNLABELLED` | Real object, missing from GT entirely |
| `GT_MISLABEL` | Wrong class assigned in GT annotation |
| `CLASS_CONFUSION` | Correct GT box, model predicted wrong class |
| `FALSE_POSITIVE` | Model hallucination — nothing there |
| `AMBIGUOUS` | Unclear / reviewer uncertain |

</details>



## Key Results

<details open>
<summary><b>Click to expand / collapse</b></summary>

### Cross-domain mAP (shared 4 classes)

| Direction   | Model            |   mAP |  AP50 |
| -- | - | -: | -: |
| DUO -> RUOD | DETR baseline    | 0.285 | 0.608 |
| DUO -> RUOD | DETR full (ours) | 0.294 | 0.614 |
| DUO -> RUOD | YOLO baseline    | 0.066 | 0.173 |
| DUO -> RUOD | YOLO weight_only | 0.069 | 0.185 |

### In-domain mAP

| Model | Train | Test |   mAP |  AP50 |
| -- | -- | - | -: | -: |
| DETR  | DUO   | DUO  | 0.426 | 0.694 |
| DETR  | RUOD  | RUOD | 0.351 | 0.655 |

### Corruption robustness (DETR DUO baseline, clean mAP = 0.426)

| Corruption  | Severity 5 mAP |
| -- | -: |
| Haze        |          0.053 |
| Turbidity   |          0.108 |
| Attenuation |          0.272 |
| Blur        |          0.352 |

</details>








