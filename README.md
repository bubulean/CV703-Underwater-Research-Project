# Cross-Domain Robustness of CNN vs Transformer Detectors for Underwater Object Detection

**CV703 Visual Recognition — MBZUAI 2026**  
**Abdulla Alshehhi** · **Buthaina Almulla** · **Shamma Yaqoob**

This repository contains the code, trained model weights, and reproduction instructions for our CV703 final project.

---

## 1. Repository Structure

```text
CV703-Underwater-Project/
├── README.md
├── requirements.txt
├── assets/
│   └── method_diagram.svg          # dual-view training methodology diagram
├── checkpoints/                    # all trained model weights
│   ├── detr_duo/                   # DETR baseline trained on DUO
│   ├── detr_ruod/                  # DETR baseline trained on RUOD
│   ├── yolo_duo/                   # YOLO method ablations trained on DUO (with enhanced images)
│   │   ├── yolo_baseline.pt
│   │   ├── yolo_cons_only.pt
│   │   ├── yolo_weight_only.pt
│   │   └── yolo_full.pt
│   ├── yolo_ruod/                  # YOLO method ablations trained on RUOD (with enhanced images)
│   ├── yolo_duo_no_enhanced/       # YOLO method ablations trained on DUO (without enhanced images)
│   └── pretrained/                 # base pretrained weights (not fine-tuned)
│       ├── yolov8s.pt
│       └── yolo26n.pt
├── cleanup_dataset/                # dataset deduplication scripts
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
│   └── 07_yolo_method_ablation_study.ipynb
├── results/                        # all evaluation outputs
│   ├── DETR_Baselines/
│   ├── DETR_Ablations/
│   ├── DETR_Corruptions/
│   ├── YOLO_Ablation_DUO/
│   ├── YOLO_Ablation_RUOD/
│   └── YOLO_Ablation_DUO_No_Enhanced_Img/
└── src/
    ├── data/
    │   ├── duo/DUO/                # DUO dataset (images + COCO annotations)
    │   └── RUOD_filtered_v2/       # RUOD dataset (filtered, overlap-free)
    ├── enhance/
    │   └── enhancer.py             # classical UIE used as second view E(x)
    ├── losses/
    │   ├── consistency.py          # feature L2 consistency loss L_cons
    │   └── noise_weighting.py      # w = g(u) uncertainty reweighting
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
        └── visualise_predictions.py
```

---

## 2. Environment Setup

```bash
# 1. Create conda environment
conda create -n cv703-uw python=3.10 -y
conda activate cv703-uw

# 2. Install PyTorch (adjust cuda version for your system)
conda install pytorch==2.1.0 torchvision==0.16.0 pytorch-cuda=11.8 \
              -c pytorch -c nvidia -y

# 3. Install remaining dependencies
pip install -r requirements.txt
```

### Requirements

* Linux (tested on Ubuntu 22.04)
* CUDA 11.8 or newer
* NVIDIA GPU with at least 12 GB VRAM (trained on RTX 6000 24 GB and RTX 5000 Ada 32 GB)

### Verify installation

```bash
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "from transformers import DetrForObjectDetection; print('transformers OK')"
python -c "from ultralytics import YOLO; print('ultralytics OK')"
```

---

## 3. Data Preparation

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

#### RUOD — place under `src/data/RUOD_filtered_v2/`

```text
RUOD_pic/train/*.jpg
RUOD_pic/test/*.jpg
RUOD_ANN/instances_train.json
RUOD_ANN/instances_test.json
```

### Dataset deduplication (RUOD contains ~3,000 DUO images)

Run these steps in order, or execute notebook `01_dedup_and_dataset_stats.ipynb`.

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
  --b src/data/RUOD_filtered_v2/RUOD_pic \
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
  --images_dir src/data/RUOD_filtered_v2/RUOD_pic/train \
  --out_labels src/data/RUOD_filtered_v2/labels/train \
  --id_mode contiguous0

# RUOD test
python src/utils/coco_to_yolo.py \
  --coco src/data/RUOD_filtered_v2/RUOD_ANN/instances_test.json \
  --images_dir src/data/RUOD_filtered_v2/RUOD_pic/test \
  --out_labels src/data/RUOD_filtered_v2/labels/test \
  --id_mode contiguous0
```

### Shared-class mapping (used at evaluation time)

```
holothurian → 0
echinus     → 1
scallop     → 2
starfish    → 3
```

---

## 4. Inference / Evaluation (no retraining needed)

All trained weights are in `checkpoints/`. Results can be reproduced without retraining.

### DETR — in-domain (DUO → DUO)

```bash
python src/models/DETR/eval_detr_shared_classes.py \
    --img_root    src/data/duo/DUO/images/test \
    --gt_coco     src/data/duo/DUO/annotations/instances_test.json \
    --weights     checkpoints/detr_duo \
    --num_classes 4 \
    --out_dir     results/eval_detr_duo_on_duo
```

### DETR — cross-domain (DUO → RUOD, shared 4 classes)

```bash
python src/models/DETR/eval_detr_shared_classes.py \
    --img_root    src/data/RUOD_filtered_v2/RUOD_pic/test \
    --gt_coco     src/data/RUOD_filtered_v2/RUOD_ANN/instances_test.json \
    --weights     checkpoints/detr_duo \
    --num_classes 4 \
    --shared_eval \
    --out_dir     results/eval_detr_duo_on_ruod
```

### YOLO — cross-domain (DUO → RUOD, shared 4 classes)

```bash
python src/models/YOLO/eval_yolo_shared_classes.py \
    --weights     checkpoints/yolo_duo/yolo_baseline.pt \
    --data_yaml   experiments/configs/duo.yaml \
    --images_dir  src/data/RUOD_filtered_v2/RUOD_pic/test \
    --gt_coco     src/data/RUOD_filtered_v2/RUOD_ANN/instances_test.json \
    --out_dir     results/eval_yolo_duo_on_ruod
```

Each eval script writes `preds.json` and `metrics.json` to `--out_dir`.

### Running all evaluations via notebooks

| Notebook | Purpose |
|---|---|
| `04_cross_domain_eval_shared4.ipynb` | Cross-domain + in-domain eval for DETR and YOLO |
| `05_corruptions_robustness_curves.ipynb` | Corruption robustness curves |
| `06_detr_method_ablations.ipynb` | DETR method ablation evaluation |
| `07_yolo_method_ablation_study.ipynb` | YOLO method ablation evaluation |

---

## 5. Training from Scratch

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
    --img_root   src/data/RUOD_filtered_v2/RUOD_pic/train \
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

Method ablation training (all 4 variants: baseline, cons_only, weight_only, full) is driven by notebooks:

* **DETR**: `06_detr_method_ablations.ipynb` — run cells top to bottom; set `TRAIN_ON = "DUO"` or `"RUOD"`
* **YOLO**: `07_yolo_method_ablation_study.ipynb` — run cells top to bottom; set `TRAIN_ON = "DUO"` or `"RUOD"`

Checkpoints are saved to `checkpoints/yolo_{train_on}/` automatically.

---

## 6. Robustness Evaluation

```bash
jupyter notebook experiments/05_corruptions_robustness_curves.ipynb
```

Generates corrupted versions of the DUO test set at severity levels 1–5 for four corruption types (attenuation, haze, turbidity, blur) and evaluates the selected detector on each.

---

## 7. Key Results

> **Note:** RUOD is filtered to remove ~3,000 images that overlap with DUO (exact + near-duplicate matching using pHash, Hamming threshold 4). Without this step, cross-domain evaluation is contaminated.

### Cross-domain mAP (shared 4 classes)

| Direction | Model | mAP | AP50 |
|---|---|---:|---:|
| DUO → RUOD | DETR baseline | 0.285 | 0.608 |
| DUO → RUOD | DETR full (ours) | 0.294 | 0.614 |
| DUO → RUOD | YOLO baseline | 0.066 | 0.173 |
| DUO → RUOD | YOLO weight_only | 0.069 | 0.185 |

### In-domain mAP

| Model | Train | Test | mAP | AP50 |
|---|---|---|---:|---:|
| DETR | DUO | DUO | 0.426 | 0.694 |
| DETR | RUOD | RUOD | 0.351 | 0.655 |

### Corruption robustness (DETR DUO baseline, clean mAP = 0.426)

| Corruption | Severity 5 mAP |
|---|---:|
| Haze | 0.053 |
| Turbidity | 0.108 |
| Attenuation | 0.272 |
| Blur | 0.352 |

---

## 8. Contact




