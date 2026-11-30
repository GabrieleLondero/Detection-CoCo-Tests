
import keras
import numpy as np
from kyolo.models import yolov10n

NUM_CLASSES = 80
IMAGE_SIZE = 640

# Build model
model = yolov10n(nc=NUM_CLASSES)

# Create a random input image
dummy_image = np.random.random(
    (1, IMAGE_SIZE, IMAGE_SIZE, 3)
).astype("float32")

# Forward pass
outputs = model(dummy_image, training=False)

# Inspect outputs
print("Input shape:", dummy_image.shape)
print("\nOutput information:")

for i, output in enumerate(outputs):
    print(f"Output {i}:")
    print("Shape:", output.shape)
    print("Data type:", output.dtype)

