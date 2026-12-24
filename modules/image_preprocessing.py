
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Image paths
image_path = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_train_HR\DIV2K_train_HR\0001.png"
output_path = r"outputs"

os.makedirs(output_path, exist_ok=True)

# Read image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image not found!")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 1. Resize
resized = cv2.resize(image, (512, 512))

# 2. Normalize
normalized = resized / 255.0

# 3. Grayscale and HSV conversion
gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)

# 4. Gaussian smoothing
smooth = cv2.GaussianBlur(resized, (5, 5), 0)

# 5. Image sharpening
kernel = np.array([[0, -1, 0],
                   [-1, 5, -1],
                   [0, -1, 0]])

sharpened = cv2.filter2D(resized, -1, kernel)

# 6. Contrast enhancement
lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
l, a, b = cv2.split(lab)
l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
enhanced = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

# 7. Save processed images
images = {
    "resized": resized,
    "grayscale": gray,
    "hsv": cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB),
    "smoothed": smooth,
    "sharpened": sharpened,
    "contrast_enhanced": enhanced
}

for name, img in images.items():
    cv2.imwrite(
        os.path.join(output_path, name + ".png"),
        cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if len(img.shape) == 3 else img
    )

# 8. RGB histogram
for i, color in enumerate(["red", "green", "blue"]):
    plt.hist(resized[:, :, i].ravel(), bins=256,
             range=(0, 256), alpha=0.4, label=color)

plt.title("RGB Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.legend()
plt.savefig(os.path.join(output_path, "rgb_histogram.png"))
plt.close()

# 9. Display comparison
plt.figure(figsize=(12, 6))

titles = ["Original", "Grayscale", "Smoothed",
          "Sharpened", "Contrast Enhanced"]

results = [resized, gray, smooth, sharpened, enhanced]

for i in range(5):
    plt.subplot(2, 3, i + 1)
    plt.imshow(results[i], cmap="gray" if len(results[i].shape) == 2 else None)
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(output_path, "preprocessing_comparison.png"))
plt.close()

print("Image preprocessing completed successfully!")
print("Original shape:", image.shape)
print("Resized shape:", resized.shape)
print("Normalized range:", normalized.min(), "to", normalized.max())
print("All images and histogram saved in outputs folder.")
