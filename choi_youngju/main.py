
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Load image
image = cv2.imread("images/sample.jpg")

if image is None:
    print("Failed to load image.")
    exit()

# 2. Resize image
height, width = image.shape[:2]
image = cv2.resize(image, (1000, int(height * 1000 / width)))

# 3. Image preprocessing
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

result = image.copy()
candidates = []

# 4. Ellipse detection
for low, high in [(70, 150), (100, 200), (40, 100)]:

    edges = cv2.Canny(blur, low, high)

    near_edges = cv2.dilate(
        edges, np.ones((7, 7), np.uint8)
    )

    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )

    for contour in contours:

        if len(contour) < 80:
            continue

        ellipse = cv2.fitEllipse(contour)
        (x, y), (w, h), angle = ellipse

        short, long = sorted((w, h))

        if long <= 0 or not 0.45 <= short / long <= 0.85:
            continue

        if not (0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]):
            continue

        # Small dark ellipses
        if 75 <= long <= 125:
            if cv2.contourArea(contour) < 0.85 * np.pi * w * h / 4:
                continue
            if gray[int(y), int(x)] > 55:
                continue

        # Large ellipses
        elif not 250 <= long <= 380:
            continue

        mask = np.zeros_like(edges)
        cv2.ellipse(mask, ellipse, 255, 1)

        score = cv2.countNonZero(
            cv2.bitwise_and(mask, near_edges)
        ) / max(cv2.countNonZero(mask), 1)

        if score >= 0.7:
            candidates.append((score, ellipse))

# 5. Remove duplicate ellipses
detected = []

for score, ellipse in sorted(
    candidates, key=lambda item: item[0], reverse=True
):
    (x, y), (w, h), angle = ellipse

    if any(
        np.hypot(x - other[0][0], y - other[0][1])
        < 0.25 * max(w, h, *other[1])
        for other in detected
    ):
        continue

    detected.append(ellipse)
    cv2.ellipse(result, ellipse, (0, 255, 0), 3)


# Line detection
line_edges = cv2.Canny(blur, 100, 200)

lines = cv2.HoughLinesP(
    line_edges,
    rho=1,
    theta=np.pi / 180,
    threshold=60,
    minLineLength=220,
    maxLineGap=60
)

line_candidates = []

if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line.flatten()

        length = np.hypot(x2 - x1, y2 - y1)

        angle = np.degrees(
            np.arctan2(y2 - y1, x2 - x1)
        ) % 180

        if 68 <= angle <= 78:
            line_candidates.append(
                (length, x1, y1, x2, y2)
            )

line_count = 0

if line_candidates:
    _, x1, y1, x2, y2 = max(
        line_candidates, key=lambda item: item[0]
    )

    cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 4)
    line_count = 1

print("Detected lines:", line_count)

# 6. Print detection count
print("Detected ellipses:", len(detected))

# 7. Display results
plt.figure(figsize=(12, 8))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title(f"Ellipses: {len(detected)}, Lines: {line_count}")
plt.axis("off")

# Save detection result
cv2.imwrite("results/detection_result.jpg", result)

# Save comparison image
plt.tight_layout()
plt.savefig("results/comparison.png", dpi=200)

plt.show()