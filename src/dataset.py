
from pathlib import Path
import numpy as np


DATASET_DIR = Path("datasets/coco5")


def load_annotations(label_path):
    """
    Load YOLO-format annotations from a .txt file.

    Each row:
    class_id, x_center, y_center, width, height
    """

    annotations = []

    with open(label_path, "r") as file:
        for line in file:
            values = line.strip().split()

            if not values:
                continue

            class_id = int(values[0])
            x_center, y_center, width, height = map(float, values[1:])

            annotations.append([
                class_id,
                x_center,
                y_center,
                width,
                height,
            ])

    return np.array(annotations, dtype=np.float32).reshape(-1, 5)


def load_dataset():
    images_dir = DATASET_DIR / "images"
    labels_dir = DATASET_DIR / "labels"

    dataset = []

    for image_path in sorted(images_dir.glob("*.jpg")):
        label_path = labels_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(f"Missing annotation: {label_path}")

        annotations = load_annotations(label_path)

        dataset.append({
            "image_path": image_path,
            "annotations": annotations,
        })

    return dataset


if __name__ == "__main__":
    dataset = load_dataset()

    print(f"Images loaded: {len(dataset)}")

    for sample in dataset:
        print(f"\nImage: {sample['image_path'].name}")
        print(f"Objects: {len(sample['annotations'])}")
        print(sample["annotations"])
