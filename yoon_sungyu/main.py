import cv2
import numpy as np
import csv

img = cv2.imread("image/input.jpg")

if img is None:
    print("input.jpg 파일을 확인하세요.")
    exit()

height, width, channel = img.shape
print("original image shape:", height, width, channel)

blob = cv2.dnn.blobFromImage(
    img, 1 / 255, (416, 416), (0, 0, 0),
    swapRB=True, crop=False
)

with open("model/coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

net = cv2.dnn.readNetFromDarknet(
    "model/yolov3.cfg",
    "model/yolov3.weights"
)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)

layer_names = net.getLayerNames()
output_layers = [
    layer_names[i - 1]
    for i in np.array(net.getUnconnectedOutLayers()).flatten()
]

net.setInput(blob)
outs = net.forward(output_layers)

class_ids = []
confidence_scores = []
boxes = []

for out in outs:
    for detection in out:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]

        if confidence > 0.4:
            center_x = int(detection[0] * width)
            center_y = int(detection[1] * height)
            w = int(detection[2] * width)
            h = int(detection[3] * height)

            x = int(center_x - w / 2)
            y = int(center_y - h / 2)

            boxes.append([x, y, w, h])
            confidence_scores.append(float(confidence))
            class_ids.append(class_id)

indices = cv2.dnn.NMSBoxes(
    boxes,
    confidence_scores,
    0.4,
    0.35
)

colors = np.random.uniform(0, 255, size=(len(classes), 3))
counts = {}
rows = []

if len(indices) > 0:
    indices = np.array(indices).flatten()

    for i in indices:
        x, y, w, h = boxes[i]
        label = classes[class_ids[i]]
        confidence = confidence_scores[i]
        color = colors[class_ids[i]]

        counts[label] = counts.get(label, 0) + 1
        text = f"{label} {confidence:.2f}"

        cv2.rectangle(img, (x, y), (x + w, y + h), color, 8)
        cv2.putText(
            img,
            text,
            (x, max(y - 15, 40)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.8,
            color,
            5
        )

        rows.append([
            label,
            round(confidence, 4),
            x,
            y,
            w,
            h
        ])

print("\nDetection Result")

for label in counts:
    print(label, ":", counts[label])

print("Total :", len(rows))

cv2.imwrite("result/result.jpg", img)

with open(
    "result/detections.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)
    writer.writerow([
        "class",
        "confidence",
        "x",
        "y",
        "width",
        "height"
    ])
    writer.writerows(rows)

scale = min(1, 900 / img.shape[0])
display = cv2.resize(
    img,
    None,
    fx=scale,
    fy=scale
)

cv2.imshow("Objects", display)
cv2.waitKey()
cv2.destroyAllWindows()
