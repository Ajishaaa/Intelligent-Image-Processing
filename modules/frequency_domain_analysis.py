
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Paths
image_path = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_train_HR\DIV2K_train_HR\0001.png"
output_path = "outputs"

os.makedirs(output_path, exist_ok=True)

# Read and resize image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image not found!")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.resize(gray, (512, 512))

# 1. Fourier Transform
fft = np.fft.fft2(gray)
fft_shift = np.fft.fftshift(fft)

spectrum = 20 * np.log(np.abs(fft_shift) + 1)

# 2. Low and High Frequency Filtering
rows, cols = gray.shape
mask = np.zeros((rows, cols), np.uint8)

cv2.circle(mask, (cols//2, rows//2), 30, 1, -1)

low = fft_shift * mask
high = fft_shift * (1 - mask)

low_image = np.abs(np.fft.ifft2(np.fft.ifftshift(low)))
high_image = np.abs(np.fft.ifft2(np.fft.ifftshift(high)))

# 3. JPEG Compression
cv2.imwrite(
    os.path.join(output_path, "compressed_image.jpg"),
    gray,
    [cv2.IMWRITE_JPEG_QUALITY, 30]
)

compressed = cv2.imread(
    os.path.join(output_path, "compressed_image.jpg"),
    cv2.IMREAD_GRAYSCALE
)

# 4. Display all results
images = [gray, spectrum, low_image, high_image, compressed]

titles = [
    "Original Image",
    "Fourier Spectrum",
    "Low Frequency",
    "High Frequency",
    "JPEG Compressed"
]

plt.figure(figsize=(12, 7))

for i in range(5):
    plt.subplot(2, 3, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(output_path, "frequency_analysis_comparison.png")
)

plt.close()

print("Fourier Transform completed!")
print("Low and High Frequency analysis completed!")
print("JPEG compression completed!")
print("All results saved in outputs folder.")
