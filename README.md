# Detection-CoCo-Tests — YOLOv10n Inference, mAP Evaluation & Fine-Tuning

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Keras 3](https://img.shields.io/badge/Keras-3%20%2F%20kyolo-D00000?logo=keras&logoColor=white)](https://keras.io/)

A hands-on object detection experimentation repository built around **YOLOv10n** (`kyolo` on Keras 3 / TensorFlow). It covers end-to-end inference, confidence & IoU threshold sweeps, **from-scratch COCO mAP evaluation**, and fine-tuning on **COCO128**.

---

## What's Inside

1. **Pretrained YOLOv10n Inference (`src/predict.py`, `src/load_model.py`, `src/test_forward.py`)**
   - Loads `yolov10n` (`640 × 640` letterboxed RGB, 80 COCO classes) and converts predictions back to original image coordinates.
2. **Postprocessing & Threshold Sweeps (`src/experiment_nms.py`)**
   - Systematic comparison of confidence and IoU thresholds (`baseline` 0.25/0.45, `low_conf` 0.10, `high_conf` 0.50, `low_iou` 0.25, `high_iou` 0.75), saving annotated visual comparisons to `runs/nms_experiments/`.
3. **From-Scratch Evaluation Metrics (`src/metrics.py`, `src/evaluate.py`, `src/evaluate_checkpoint.py`)**
   - Custom implementation of IoU matching, TP/FP/FN accounting, Precision/Recall, per-class AP, **`mAP@50`**, and **`mAP@50:95`**, paired with ground-truth vs. prediction overlays (`src/visualize_evaluations.py` → `runs/evaluation/`).
4. **COCO128 Fine-Tuning (`src/prepare_coco128_split.py`, `src/training_data.py`, `src/train.py`)**
   - Splits COCO128 into train/val subsets and fine-tunes `YOLODetector(yolov10n)` using `Adam(lr=1e-4)` for 10 epochs with `ModelCheckpoint` and `CSVLogger`.

---

## COCO128 Fine-Tuning Log (`runs/training/coco128-learning-2026-12-07/training.csv`)

| Epoch | Train Loss | Val Box Loss | Val Cls Loss | Val DFL Loss | Val Loss |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 5.6764 | 0.1775 | 3.8987 | 0.9644 | 4.7073 |
| 2 | 3.7692 | 0.1676 | 3.3700 | 0.9169 | 4.3416 |
| **4 (Best)** | **2.8884** | **0.1637** | **3.2976** | **0.9164** | **4.2948** |
| 9 | 2.0736 | 0.1729 | 3.7296 | 0.9389 | 4.6319 |

---

## Visual Examples

| NMS Baseline (`conf=0.25, iou=0.45`) | Evaluation Overlay (GT vs. Pred) |
| :---: | :---: |
| ![NMS Baseline](runs/nms_experiments/baseline.jpg) | ![Eval Sample](runs/evaluation/000000000009_evaluation.jpg) |

---

## Repository Structure

```text
Detection-CoCo-Tests/
├── src/
│   ├── load_model.py             # YOLOv10n weight loading & sanity check
│   ├── predict.py                # Single-image inference & visualization
│   ├── experiment_nms.py         # Confidence & IoU threshold sweep
│   ├── dataset.py                # COCO-format dataset loader
│   ├── metrics.py                # From-scratch IoU, TP/FP/FN, mAP@50 & mAP@50:95
│   ├── evaluate.py               # Pretrained model evaluation + visual overlays
│   ├── evaluate_checkpoint.py    # Fine-tuned checkpoint evaluation
│   ├── prepare_coco128_split.py  # Train/val split generator for COCO128
│   ├── training_data.py          # Letterbox preprocessing & target formatting
│   ├── train.py                  # YOLOv10n fine-tuning loop on COCO128
│   └── visualize_evaluations.py  # Ground-truth vs. prediction rendering
├── assets/images/                # Sample test images
├── runs/
│   ├── nms_experiments/          # Threshold sweep outputs
│   ├── evaluation/               # TP/FP/FN evaluation overlays
│   └── training/                 # Training logs & best checkpoints
└── pyproject.toml
```

---

## Usage

```bash
# Install dependencies (uv)
uv sync

# Run NMS / confidence threshold experiments
uv run python src/experiment_nms.py assets/images/sample1.jpg

# Evaluate pretrained YOLOv10n (Precision, Recall, mAP@50, mAP@50:95)
uv run python src/evaluate.py

# Fine-tune YOLOv10n on the COCO128 split
uv run python src/train.py
```
