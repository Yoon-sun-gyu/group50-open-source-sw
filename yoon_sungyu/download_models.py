from pathlib import Path
from urllib.request import urlretrieve

Path("model").mkdir(exist_ok=True)

files = {
    "model/yolov3.cfg":
        "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
    "model/coco.names":
        "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",
    "model/yolov3.weights":
        "https://data.pjreddie.com/files/yolov3.weights"
}

for path, url in files.items():
    if Path(path).exists():
        print(path, "already exists")
    else:
        print("download:", path)
        urlretrieve(url, path)

print("download complete")
