import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import time

# Project output folder
OUTPUT_DIR = r"C:\Users\0210r\Downloads\Intelligent_Image_Processing\outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Select one DIV2K validation image
IMAGE_PATH = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_valid_HR\DIV2K_valid_HR\0801.png"

# Load high-resolution image
hr_image = cv2.imread(IMAGE_PATH)

if hr_image is None:
    raise FileNotFoundError("Could not load the DIV2K image.")

# Resize to create a low-resolution image (4x downscaling)
height, width = hr_image.shape[:2]

lr_image = cv2.resize(
    hr_image,
    (width // 4, height // 4),
    interpolation=cv2.INTER_AREA
)

# Bicubic super-resolution
start = time.time()

bicubic_image = cv2.resize(
    lr_image,
    (width, height),
    interpolation=cv2.INTER_CUBIC
)

bicubic_time = time.time() - start

# Lanczos super-resolution
start = time.time()

lanczos_image = cv2.resize(
    lr_image,
    (width, height),
    interpolation=cv2.INTER_LANCZOS4
)

lanczos_time = time.time() - start

# Save results
cv2.imwrite(os.path.join(OUTPUT_DIR, "low_resolution.png"), lr_image)
cv2.imwrite(os.path.join(OUTPUT_DIR, "bicubic_result.png"), bicubic_image)
cv2.imwrite(os.path.join(OUTPUT_DIR, "lanczos_result.png"), lanczos_image)

# Display comparison
images = [
    ("Original HR", hr_image),
    ("Low Resolution", lr_image),
    ("Bicubic", bicubic_image),
    ("Lanczos", lanczos_image)
]

plt.figure(figsize=(16, 8))

for i, (title, image) in enumerate(images):
    plt.subplot(1, 4, i + 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "super_resolution_comparison.png"),
    dpi=150
)
plt.close()

print("Super-resolution comparison completed!")
print("Original image shape:", hr_image.shape)
print("Low-resolution image shape:", lr_image.shape)
print("Bicubic processing time:", bicubic_time)
print("Lanczos processing time:", lanczos_time)
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
    mean_squared_error
)
import pandas as pd
# EDSR Deep Learning Super-Resolution

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "EDSR_x4.pb"
)

print("\nLoading EDSR model...")

sr = cv2.dnn_superres.DnnSuperResImpl_create()

sr.readModel(MODEL_PATH)
sr.setModel("edsr", 4)

print("EDSR model loaded successfully!")

# Perform AI super-resolution
start = time.time()

edsr_image = sr.upsample(lr_image)
# Ensure output dimensions match the original image
if edsr_image.shape[:2] != hr_image.shape[:2]:
    edsr_image = cv2.resize(
        edsr_image,
        (width, height),
        interpolation=cv2.INTER_CUBIC
    )

edsr_time = time.time() - start

# Save EDSR result
cv2.imwrite(
    os.path.join(OUTPUT_DIR, "edsr_result.png"),
    edsr_image
)

print("EDSR super-resolution completed!")
print("EDSR processing time:", edsr_time)
print("EDSR image shape:", edsr_image.shape)

# Calculate metrics

# Calculate metrics for all methods

results = []

methods = {
    "Bicubic": bicubic_image,
    "Lanczos": lanczos_image,
    "EDSR": edsr_image
}

processing_times = {
    "Bicubic": bicubic_time,
    "Lanczos": lanczos_time,
    "EDSR": edsr_time
}

for method_name, result_image in methods.items():

    # Ensure same dimensions
    if result_image.shape != hr_image.shape:
        result_image = cv2.resize(
            result_image,
            (width, height),
            interpolation=cv2.INTER_CUBIC
        )

    psnr = peak_signal_noise_ratio(
        hr_image, result_image, data_range=255
    )

    ssim = structural_similarity(
        hr_image,
        result_image,
        channel_axis=2,
        data_range=255
    )

    mse = mean_squared_error(
        hr_image, result_image
    )

    results.append({
        "Method": method_name,
        "PSNR": psnr,
        "SSIM": ssim,
        "MSE": mse,
        "Processing Time (seconds)": processing_times[method_name]
    })

results_df = pd.DataFrame(results)

print("\nImage Quality Comparison:")
print(results_df.round(4))

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "super_resolution_metrics.csv"),
    index=False
)

print("\nAll three methods saved successfully!")
