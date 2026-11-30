import keras
import numpy as np
from kyolo.models import yolov10n

NUM_CLASSES = 80
IMAGE_SIZE = 640

# 1. Create the YOLOv10n architecture
model = yolov10n(nc=NUM_CLASSES)

# 2. Build the model with a dummy input
dummy_input = np.zeros(
    (1, IMAGE_SIZE, IMAGE_SIZE, 3),
    dtype="float32"
)
model(dummy_input, training=False)

# 3. Load pretrained weights
model.load_weights("weights/yolov10n.weights.h5")

print("Pretrained weights loaded successfully!")
print("Parameters:", model.count_params())
print("Backend:", keras.backend.backend())