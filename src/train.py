"""Run a short YOLOv10n fine-tuning experiment on the COCO128 split."""

from pathlib import Path

import keras
import numpy as np
from kyolo.models import yolov10n
from kyolo.preprocessing import YOLOPreprocessor
from kyolo.training import YOLODetector

from training_data import load_yolo_split, prepare_training_data


IMAGE_SIZE = 640
NUM_CLASSES = 80
BATCH_SIZE = 2
EPOCHS = 10
LEARNING_RATE = 1e-4

PRETRAINED_WEIGHTS = Path("weights/yolov10n.weights.h5")
DATASET_DIR = Path("datasets/coco128_split")
OUTPUT_DIR = Path("runs/training/coco128-learning-2026-12-07")


def build_detector():
    body = yolov10n(nc=NUM_CLASSES)
    body(
        np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32),
        training=False,
    )
    body.load_weights(PRETRAINED_WEIGHTS)

    detector = YOLODetector(body)
    detector.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    )
    return detector


def main():
    if not PRETRAINED_WEIGHTS.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {PRETRAINED_WEIGHTS}")
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Run output already exists: {OUTPUT_DIR}. Choose a new OUTPUT_DIR before running."
        )

    preprocessor = YOLOPreprocessor(
        image_size=IMAGE_SIZE,
        normalize=True,
        letterbox=True,
    )
    train_samples = load_yolo_split("train", DATASET_DIR)
    val_samples = load_yolo_split("val", DATASET_DIR)

    train_images, train_targets = prepare_training_data(train_samples, preprocessor)
    val_images, val_targets = prepare_training_data(val_samples, preprocessor)
    detector = build_detector()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    checkpoint_path = OUTPUT_DIR / "yolov10n-coco128-best.weights.h5"
    log_path = OUTPUT_DIR / "training.csv"

    history = detector.fit(
        x=train_images,
        y=train_targets,
        validation_data=(val_images, val_targets),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        shuffle=True,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                filepath=checkpoint_path,
                monitor="val_loss",
                save_best_only=True,
                save_weights_only=True,
            ),
            keras.callbacks.CSVLogger(log_path),
        ],
        verbose=2,
    )

    print(f"Training outputs: {OUTPUT_DIR}")
    print(f"Best checkpoint: {checkpoint_path}")
    print("Final epoch metrics:", {name: values[-1] for name, values in history.history.items()})


if __name__ == "__main__":
    main()
