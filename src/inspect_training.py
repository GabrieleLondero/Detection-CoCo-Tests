import inspect

from kyolo.losses import YOLODetectionLoss
from kyolo.training import YOLODetector

print("YOLODetectionLoss:")
print(inspect.signature(YOLODetectionLoss))

print("\nYOLODetector:")
print(inspect.signature(YOLODetector))

print("\nYOLODetector.compile:")
print(inspect.signature(YOLODetector.compile))

print("\nYOLODetector.fit:")
print(inspect.signature(YOLODetector.fit))