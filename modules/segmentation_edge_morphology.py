
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Paths
image_path = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_train_HR\DIV2K_train_HR\0001.png"
output_path = "outputs"

os.makedirs(output_path, exist_ok=True)

# Read image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image not found!")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.resize(gray, (512, 512))

# 1. Otsu Segmentation
_, segmented = cv2.threshold(
    gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# 2. Canny Edge Detection
canny = cv2.Canny(gray, 100, 200)

# 3. Sobel Edge Detection
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

sobel = cv2.magnitude(sobel_x, sobel_y)
sobel = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX)
sobel = sobel.astype(np.uint8)

# 4. Connected Region Analysis
count, labels, stats, centroids = cv2.connectedComponentsWithStats(
    segmented, connectivity=8
)

regions = cv2.cvtColor(segmented, cv2.COLOR_GRAY2BGR)

for i in range(1, count):
    x, y, w, h, area = stats[i]
    if area > 50:
        cv2.rectangle(regions, (x, y), (x+w, y+h), (0, 255, 0), 1)

# 5. Morphological Operations
kernel = np.ones((5, 5), np.uint8)

erosion = cv2.erode(segmented, kernel, iterations=1)
dilation = cv2.dilate(segmented, kernel, iterations=1)
opening = cv2.morphologyEx(segmented, cv2.MORPH_OPEN, kernel)
closing = cv2.morphologyEx(segmented, cv2.MORPH_CLOSE, kernel)

# Save results
results = {
    "segmented": segmented,
    "canny_edges": canny,
    "sobel_edges": sobel,
    "connected_regions": regions,
    "erosion": erosion,
    "dilation": dilation,
    "opening": opening,
    "closing": closing
}

for name, img in results.items():
    cv2.imwrite(os.path.join(output_path, name + ".png"), img)

# Display comparison
images = [gray, segmented, canny, sobel, erosion, dilation, opening, closing]

titles = [
    "Original", "Otsu Segmentation", "Canny Edges", "Sobel Edges",
    "Erosion", "Dilation", "Opening", "Closing"
]

plt.figure(figsize=(12, 9))

for i in range(8):
    plt.subplot(2, 4, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(output_path, "segmentation_comparison.png"))
plt.close()

print("Segmentation completed!")
print("Canny and Sobel edge detection completed!")
print("Connected regions detected:", count - 1)
print("Erosion, dilation, opening and closing completed!")
print("Results saved in outputs folder.")
