
import sys
from pathlib import Path

import keras
import numpy as np

from kyolo.models import yolov10n
from kyolo.preprocessing import YOLOPreprocessor
from kyolo.postprocessing import YOLOPostprocessor
from kyolo.utils import visualize_detections, COCO_CLASS_NAMES

NUM_CLASSES = 80
IMAGE_SIZE = 640

IMAGE_PATH = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "assets/images/sample1.jpg"
)

# Load model and weights
model = yolov10n(nc=NUM_CLASSES)

dummy_input = np.zeros(
    (1, IMAGE_SIZE, IMAGE_SIZE, 3),
    dtype="float32"
)
model(dummy_input, training=False)
model.load_weights("weights/yolov10n.weights.h5")

# Preprocess image
preprocessor = YOLOPreprocessor(
    image_size=IMAGE_SIZE,
    normalize=True,
    letterbox=True,
)

batch = preprocessor.from_files(IMAGE_PATH)
raw_features = model(batch["images"], training=False)

# Experiment configurations
experiments = [
    {"name": "baseline", "conf": 0.25, "iou": 0.45},
    {"name": "low_conf", "conf": 0.10, "iou": 0.45},
    {"name": "high_conf", "conf": 0.50, "iou": 0.45},
    {"name": "low_iou", "conf": 0.25, "iou": 0.25},
    {"name": "high_iou", "conf": 0.25, "iou": 0.75},
]

Path("runs/nms_experiments").mkdir(
    parents=True,
    exist_ok=True
)

for experiment in experiments:

    postprocessor = YOLOPostprocessor(
        nc=NUM_CLASSES,
        reg_max=model.reg_max,
        strides=model.strides,
        conf_threshold=experiment["conf"],
        iou_threshold=experiment["iou"],
        max_detections=300,
        pre_nms_topk=1000,
    )

    detections = postprocessor(raw_features)
    detections = keras.ops.convert_to_numpy(detections)[0]

    # Remove padding rows
    detections = detections[detections[:, 4] > 0]

    output_path = (
        f"runs/nms_experiments/"
        f"{experiment['name']}.jpg"
    )

    image = keras.ops.convert_to_numpy(
        batch["images"]
    )[0]

    visualize_detections(
        image,
        detections,
        class_names=COCO_CLASS_NAMES,
        save_path=output_path,
    )

    print(
        f"{experiment['name']}: "
        f"{len(detections)} detections | "
        f"conf={experiment['conf']} | "
        f"iou={experiment['iou']}"
    )
