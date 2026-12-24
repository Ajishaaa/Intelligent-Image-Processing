
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from skimage.feature import graycomatrix, graycoprops

# Paths
image_path = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_train_HR\DIV2K_train_HR\0001.png"
output_path = "outputs"

os.makedirs(output_path, exist_ok=True)

# Read image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image not found!")

image = cv2.resize(image, (512, 512))
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 1. SHAPE FEATURES
_, binary = cv2.threshold(
    gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

contours, _ = cv2.findContours(
    binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

shape_data = []

for c in contours:
    area = cv2.contourArea(c)

    if area >= 50:
        perimeter = cv2.arcLength(c, True)
        x, y, w, h = cv2.boundingRect(c)

        shape_data.append([area, perimeter, w, h])

shape_df = pd.DataFrame(
    shape_data,
    columns=["Area", "Perimeter", "Width", "Height"]
)

shape_df.to_csv(os.path.join(output_path, "shape_features.csv"), index=False)

cv2.drawContours(image, contours, -1, (0, 255, 0), 2)
cv2.imwrite(os.path.join(output_path, "shape_contours.png"), image)

# 2. TEXTURE FEATURES (GLCM)
glcm = graycomatrix(
    gray, distances=[1], angles=[0],
    levels=256, symmetric=True, normed=True
)

texture_df = pd.DataFrame([{
    "Contrast": graycoprops(glcm, "contrast")[0, 0],
    "Dissimilarity": graycoprops(glcm, "dissimilarity")[0, 0],
    "Homogeneity": graycoprops(glcm, "homogeneity")[0, 0],
    "Energy": graycoprops(glcm, "energy")[0, 0]
}])

texture_df.to_csv(os.path.join(output_path, "texture_features.csv"), index=False)

# 3. COLOUR FEATURES (RGB)
colour_data = {}

for i, name in enumerate(["Red", "Green", "Blue"]):
    colour_data[name + "_Mean"] = np.mean(rgb[:, :, i])
    colour_data[name + "_Std"] = np.std(rgb[:, :, i])

colour_df = pd.DataFrame([colour_data])

colour_df.to_csv(os.path.join(output_path, "colour_features.csv"), index=False)

# RGB Histogram
for i, colour in enumerate(["red", "green", "blue"]):
    plt.hist(rgb[:, :, i].ravel(), bins=256,
             alpha=0.4, label=colour)

plt.title("RGB Colour Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.legend()
plt.savefig(os.path.join(output_path, "rgb_colour_histogram.png"))
plt.close()

print("Shape features extracted:", len(shape_df))
print("\nTexture Features:\n", texture_df)
print("\nColour Features:\n", colour_df)
print("\nAll feature extraction results saved successfully!")
