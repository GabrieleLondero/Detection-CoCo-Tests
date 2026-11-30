import keras
import numpy as np
import sys
from kyolo.models import yolov10n
from kyolo.preprocessing import YOLOPreprocessor
from kyolo.postprocessing import YOLOPostprocessor
from kyolo.utils import visualize_detections, COCO_CLASS_NAMES
from pathlib import Path

NUM_CLASSES = 80
IMAGE_SIZE = 640


IMAGE_PATH = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "assets/images/sample.jpg"
)

output_name = Path(IMAGE_PATH).stem
output_path = f"runs/{output_name}_prediction.jpg"

# 1. Build the model and load pretrained weights
model = yolov10n(nc=NUM_CLASSES)

dummy_input = np.zeros(
    (1, IMAGE_SIZE, IMAGE_SIZE, 3),
    dtype="float32"
)
model(dummy_input, training=False)

model.load_weights("weights/yolov10n.weights.h5")


# 2. Preprocess the image
preprocessor = YOLOPreprocessor(
    image_size=IMAGE_SIZE,
    normalize=True,
    letterbox=True,
)

batch = preprocessor.from_files(IMAGE_PATH)


# 3. Run inference
raw_features = model(batch["images"], training=False)

print("\nRAW MODEL OUTPUTS")

for i, feature_map in enumerate(raw_features):
    print(f"P{i + 3}: {feature_map.shape}")


# 4. Decode predictions and apply NMS
postprocessor = YOLOPostprocessor(
    nc=NUM_CLASSES,
    reg_max=model.reg_max,
    strides=model.strides,
    conf_threshold=0.25,
    iou_threshold=0.45,
    max_detections=300,
)

detections = postprocessor(raw_features)

print("\nPOST-PROCESSING OUTPUT")

detections = keras.ops.convert_to_numpy(detections)[0]

for i, detection in enumerate(detections[:10]):
    x1, y1, x2, y2, confidence, class_id = detection

    class_name = COCO_CLASS_NAMES[int(class_id)]

    print(
        f"{i + 1}. {class_name:15} "
        f"confidence={confidence:.3f} "
        f"box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
    )

# 5. Convert predictions to NumPy
detections = keras.ops.convert_to_numpy(detections)[0]
image = keras.ops.convert_to_numpy(batch["images"])[0]


# 6. Visualize detections
visualize_detections(
    image,
    detections,
    class_names=COCO_CLASS_NAMES,
    save_path="runs/prediction.jpg",
)

print("Inference completed!")
print("Detections:", len(detections))
print("Saved to runs/prediction.jpg")