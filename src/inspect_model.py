import keras
from kyolo.models import yolov10n

# Number of classes in the COCO dataset
NUM_CLASSES = 80

# Build YOLOv10n
model = yolov10n(nc=NUM_CLASSES)

# Display model information
model.summary()

print("\nModel successfully created!")
print("Backend:", keras.backend.backend())
print("Number of parameters:", model.count_params())
