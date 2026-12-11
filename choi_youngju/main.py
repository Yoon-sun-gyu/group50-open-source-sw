
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
image = cv2.imread("images/sample.jpg")

# Check image
if image is None:
    print("Failed to load image.")
    exit()

# Convert BGR to RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")
plt.show()
