import keras
import sys
from kyolo.models import yolov10n
from kyolo.preprocessing import YOLOPreprocessor


IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else "assets/images/sample.jpg"
IMAGE_SIZE = 640
NUM_CLASSES = 80

# 1. Build the model
model = yolov10n(nc=NUM_CLASSES)

# 2. Create the preprocessor
preprocessor = YOLOPreprocessor(
    image_size=IMAGE_SIZE,
    normalize=True,
    letterbox=True,
)

# 3. Load and preprocess the image
batch = preprocessor.from_files(IMAGE_PATH)

images = batch["images"]

print("Preprocessed image shape:", images.shape)
print("Image minimum:", keras.ops.min(images))
print("Image maximum:", keras.ops.max(images))

print("Letterbox ratio:", batch["ratio"])
print("Letterbox padding:", batch["pad"])

# 4. Forward pass
raw_features = model(images, training=False)

print("\nModel outputs:")

for i, feature_map in enumerate(raw_features):
    print(f"P{i + 3}: {feature_map.shape}")
