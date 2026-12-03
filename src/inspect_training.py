import inspect

from kyolo.training import YOLODetector
from kyolo.losses import YOLODetectionLoss
import inspect
from kyolo.training import YOLODetector
import inspect
from kyolo.training import YOLODetector

print("=== YOLODetector._targets ===")
print(inspect.getsource(YOLODetector._targets))

print(inspect.getsource(YOLODetector.compute_loss))

print("=== YOLODetectionLoss class ===")
print(inspect.getsource(YOLODetectionLoss))

print("\n=== YOLODetectionLoss methods ===")
print([
    name for name, value in inspect.getmembers(YOLODetectionLoss)
    if not name.startswith("_") and callable(value)
])

print("\n=== YOLODetector._compute_loss ===")
print(inspect.getsource(YOLODetector._compute_loss))

print("\n=== YOLODetector.__init__ ===")
print(inspect.getsource(YOLODetector.__init__))