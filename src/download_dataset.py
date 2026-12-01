
from pathlib import Path
import requests
import zipfile

url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip"

destination = Path("datasets/coco8.zip")
destination.parent.mkdir(parents=True, exist_ok=True)

print("Downloading COCO8...")

response = requests.get(url, timeout=60)
response.raise_for_status()

destination.write_bytes(response.content)

if not zipfile.is_zipfile(destination):
    raise RuntimeError(
        f"Downloaded file is not a valid ZIP. "
        f"Size: {destination.stat().st_size} bytes"
    )

print(f"Downloaded successfully: {destination.stat().st_size} bytes")

with zipfile.ZipFile(destination) as archive:
    archive.extractall("datasets/")

print("Dataset extracted successfully!")
