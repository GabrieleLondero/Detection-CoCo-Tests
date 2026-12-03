"""Load YOLO splits and prepare images and targets for ``YOLODetector.fit``."""

from pathlib import Path

import keras
import numpy as np
from keras import ops

from dataset import load_annotations


DEFAULT_DATASET_DIR = Path("datasets/coco8")


def load_yolo_split(split, dataset_dir=DEFAULT_DATASET_DIR):
    """Load an Ultralytics-style ``images/<split>`` and ``labels/<split>`` split."""
    if split not in {"train", "val"}:
        raise ValueError(f"split must be 'train' or 'val'; got {split!r}")

    dataset_dir = Path(dataset_dir)
    images_dir = dataset_dir / "images" / split
    labels_dir = dataset_dir / "labels" / split

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

    image_paths = sorted(
        path for path in images_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise ValueError(f"No images found in {images_dir}")

    samples = []
    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing annotation: {label_path}")

        samples.append({
            "image_path": image_path,
            "annotations": load_annotations(label_path),
        })

    return samples


def _to_letterboxed_xyxy(annotations, width, height, ratio, pad):
    """Convert normalized YOLO ``cxcywh`` boxes to letterboxed pixel ``xyxy``."""
    if len(annotations) == 0:
        return np.empty((0, 4), dtype=np.float32)

    classes = annotations[:, 0]
    if not np.all(classes == np.floor(classes)):
        raise ValueError("Class IDs must be integers")

    centers_x = annotations[:, 1] * width
    centers_y = annotations[:, 2] * height
    box_widths = annotations[:, 3] * width
    box_heights = annotations[:, 4] * height

    boxes = np.stack(
        [
            centers_x - box_widths / 2,
            centers_y - box_heights / 2,
            centers_x + box_widths / 2,
            centers_y + box_heights / 2,
        ],
        axis=1,
    )

    ratio_x, ratio_y = ratio
    pad_x, pad_y = pad
    boxes[:, [0, 2]] = boxes[:, [0, 2]] * ratio_x + pad_x
    boxes[:, [1, 3]] = boxes[:, [1, 3]] * ratio_y + pad_y
    return boxes.astype(np.float32)


def prepare_training_data(samples, preprocessor):
    """Return ``(images, targets)`` arrays ready for ``YOLODetector.fit``.

    Targets use the dictionary expected by ``YOLODetector.compute_loss``:
    pixel ``xyxy`` boxes, integer class IDs, and a mask for padded rows.
    """
    if not samples:
        raise ValueError("samples must contain at least one image")

    processed_images = []
    converted_boxes = []
    labels_per_image = []

    for sample in samples:
        image_path = Path(sample["image_path"])
        image = keras.utils.load_img(str(image_path))
        width, height = image.size
        image_array = keras.utils.img_to_array(image, dtype="uint8")

        batch = preprocessor(image_array)
        processed_images.append(ops.convert_to_numpy(batch["images"])[0])

        ratio = ops.convert_to_numpy(batch["ratio"])[0]
        pad = ops.convert_to_numpy(batch["pad"])[0]
        annotations = np.asarray(sample["annotations"], dtype=np.float32).reshape(-1, 5)

        converted_boxes.append(
            _to_letterboxed_xyxy(annotations, width, height, ratio, pad)
        )
        labels_per_image.append(annotations[:, 0].astype(np.int32))

    max_boxes = max(1, max(len(boxes) for boxes in converted_boxes))
    targets = {
        "boxes": np.zeros((len(samples), max_boxes, 4), dtype=np.float32),
        "labels": np.zeros((len(samples), max_boxes), dtype=np.int32),
        "mask": np.zeros((len(samples), max_boxes), dtype=np.float32),
    }

    for index, (boxes, labels) in enumerate(zip(converted_boxes, labels_per_image)):
        count = len(boxes)
        if count == 0:
            continue
        targets["boxes"][index, :count] = boxes
        targets["labels"][index, :count] = labels
        targets["mask"][index, :count] = 1.0

    return np.stack(processed_images).astype(np.float32), targets
