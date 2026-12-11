
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Load image
image = cv2.imread("images/sample.jpg")

if image is None:
    print("Failed to load image.")
    exit()

# 2. Convert BGR to RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 3. Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 4. Remove noise using Gaussian Blur
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# 5. Canny edge detection
edges = cv2.Canny(blur, 70, 150)

# 6. Display preprocessing results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(blur, cmap="gray")
plt.title("Gaussian Blur")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(edges, cmap="gray")
plt.title("Canny Edge Detection")
plt.axis("off")

plt.tight_layout()
plt.show()
