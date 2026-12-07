"""Compare pretrained YOLOv10n with a fine-tuned checkpoint on a YOLO split."""

import argparse
from pathlib import Path

import keras
import numpy as np
from kyolo.models import yolov10n
from kyolo.preprocessing import YOLOPreprocessor
from kyolo.training import YOLODetector

from evaluate import convert_predictions_to_original
from metrics import evaluate_map, match_predictions_detailed
from training_data import load_yolo_split


IMAGE_SIZE = 640
NUM_CLASSES = 80
DEFAULT_DATASET_DIR = Path("datasets/coco128_split")
DEFAULT_PRETRAINED_WEIGHTS = Path("weights/yolov10n.weights.h5")
DEFAULT_FINE_TUNED_WEIGHTS = Path(
    "runs/training/coco128-learning-2026-12-07/yolov10n-coco128-best.weights.h5"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare pretrained YOLOv10n against a fine-tuned checkpoint."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Dataset root containing images/<split> and labels/<split>.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val"),
        default="val",
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--pretrained",
        type=Path,
        default=DEFAULT_PRETRAINED_WEIGHTS,
        help="Path to pretrained YOLOv10n weights.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_FINE_TUNED_WEIGHTS,
        help="Path to fine-tuned checkpoint weights.",
    )
    parser.add_argument(
        "--label",
        default="Fine-tuned checkpoint",
        help="Display label for the fine-tuned checkpoint results.",
    )
    return parser.parse_args()


def build_detector(pretrained_weights):
    body = yolov10n(nc=NUM_CLASSES)
    dummy = np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    body(dummy, training=False)
    body.load_weights(pretrained_weights)

    detector = YOLODetector(body)
    detector(dummy, training=False)
    return detector


def evaluate(detector, samples, preprocessor, label):
    all_predictions = []
    all_ground_truth = []
    total_tp = total_fp = total_fn = 0

    for sample in samples:
        image_path = sample["image_path"]
        ground_truth = sample["annotations"]
        batch = preprocessor.from_files(str(image_path))

        detections = detector.detect(
            batch["images"],
            conf_threshold=0.25,
            iou_threshold=0.45,
            max_detections=300,
        )
        detections = keras.ops.convert_to_numpy(detections)[0]
        detections = detections[detections[:, 4] > 0]

        image = keras.utils.load_img(str(image_path))
        ratio = keras.ops.convert_to_numpy(batch["ratio"])[0]
        pad = keras.ops.convert_to_numpy(batch["pad"])[0]
        predictions = convert_predictions_to_original(
            detections, ratio, pad, image.width, image.height
        )

        matching = match_predictions_detailed(
            predictions, ground_truth, iou_threshold=0.5
        )
        total_tp += matching["tp"]
        total_fp += matching["fp"]
        total_fn += matching["fn"]
        all_predictions.append(predictions)
        all_ground_truth.append(ground_truth)

    map_results = evaluate_map(all_predictions, all_ground_truth)
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0

    print(f"\n=== {label} ===")
    print(f"Images: {len(samples)}")
    print(f"TP / FP / FN @ IoU 0.50: {total_tp} / {total_fp} / {total_fn}")
    print(f"Precision / Recall: {precision:.4f} / {recall:.4f}")
    print(f"mAP@50: {map_results['map50']:.4f}")
    print(f"mAP@50:95: {map_results['map50_95']:.4f}")


def main():
    args = parse_args()

    if not args.pretrained.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {args.pretrained}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Fine-tuned checkpoint not found: {args.checkpoint}")

    samples = load_yolo_split(args.split, args.dataset_dir)
    preprocessor = YOLOPreprocessor(
        image_size=IMAGE_SIZE,
        normalize=True,
        letterbox=True,
    )

    print(f"Dataset: {args.dataset_dir} ({args.split})")
    print(f"Checkpoint: {args.checkpoint}")

    pretrained = build_detector(args.pretrained)
    evaluate(pretrained, samples, preprocessor, "Pretrained")

    fine_tuned = build_detector(args.pretrained)
    fine_tuned.load_weights(args.checkpoint)
    evaluate(fine_tuned, samples, preprocessor, args.label)


if __name__ == "__main__":
    main()
