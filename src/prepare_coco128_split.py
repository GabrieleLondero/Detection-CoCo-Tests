"""Create a reproducible train/validation split from paired COCO128 files."""

from pathlib import Path
import random
import shutil


SOURCE_ROOT = Path("datasets/coco128")
OUTPUT_ROOT = Path("datasets/coco128_split")
IMAGE_DIR = SOURCE_ROOT / "images" / "train2017"
LABEL_DIR = SOURCE_ROOT / "labels" / "train2017"
VALIDATION_FRACTION = 0.2
SEED = 42


def main():
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Split already exists: {OUTPUT_ROOT}. Remove or rename it before rebuilding."
        )

    images = sorted(IMAGE_DIR.glob("*.jpg"))
    pairs = [
        (image, LABEL_DIR / f"{image.stem}.txt")
        for image in images
        if (LABEL_DIR / f"{image.stem}.txt").is_file()
    ]
    if not pairs:
        raise ValueError(f"No image/label pairs found under {SOURCE_ROOT}")

    random.Random(SEED).shuffle(pairs)
    validation_count = round(len(pairs) * VALIDATION_FRACTION)
    validation_pairs = pairs[:validation_count]
    training_pairs = pairs[validation_count:]

    for split, split_pairs in (
        ("train", training_pairs),
        ("val", validation_pairs),
    ):
        image_dir = OUTPUT_ROOT / "images" / split
        label_dir = OUTPUT_ROOT / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for image_path, label_path in split_pairs:
            shutil.copy2(image_path, image_dir / image_path.name)
            shutil.copy2(label_path, label_dir / label_path.name)

    print(f"Valid image/label pairs: {len(pairs)}")
    print(f"Training images: {len(training_pairs)}")
    print(f"Validation images: {len(validation_pairs)}")
    print(f"Split seed: {SEED}")
    print(f"Output: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
