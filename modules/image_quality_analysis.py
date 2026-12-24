
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. DATASET PATHS
# ==========================================

TRAIN_PATH = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_train_HR"
VALID_PATH = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_valid_HR"

OUTPUT_PATH = "outputs"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ==========================================
# 2. FIND ALL IMAGE FILES
# ==========================================

def get_images(folder):

    image_files = []

    for root, dirs, files in os.walk(folder):

        for file in files:

            if file.lower().endswith((".png", ".jpg", ".jpeg")):

                image_files.append(os.path.join(root, file))

    return sorted(image_files)


train_images = get_images(TRAIN_PATH)
valid_images = get_images(VALID_PATH)

all_images = train_images + valid_images

print("========== DATASET EXPLORATION ==========")
print("Training images:", len(train_images))
print("Validation images:", len(valid_images))
print("Total images:", len(all_images))

# ==========================================
# 3. IMAGE QUALITY ANALYSIS
# ==========================================

results = []

for index, image_path in enumerate(all_images):

    image = cv2.imread(image_path)

    if image is None:
        print("Could not read:", image_path)
        continue

    height, width, channels = image.shape

    # Convert BGR to RGB
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Grayscale conversion
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Calculate image properties
    brightness = np.mean(gray)
    contrast = np.std(gray)

    # RGB channel averages
    red_mean = np.mean(rgb[:, :, 0])
    green_mean = np.mean(rgb[:, :, 1])
    blue_mean = np.mean(rgb[:, :, 2])

    # File size in MB
    file_size = os.path.getsize(image_path) / (1024 * 1024)

    results.append({
        "Image_Name": os.path.basename(image_path),
        "Width": width,
        "Height": height,
        "Channels": channels,
        "Resolution": width * height,
        "Brightness": brightness,
        "Contrast": contrast,
        "Red_Mean": red_mean,
        "Green_Mean": green_mean,
        "Blue_Mean": blue_mean,
        "File_Size_MB": file_size
    })

    if (index + 1) % 100 == 0:
        print("Processed", index + 1, "images")


# ==========================================
# 4. CREATE DATAFRAME
# ==========================================

df = pd.DataFrame(results)

print("\n========== IMAGE STATISTICS ==========")

print(df.describe().round(2))

# Save statistical report
df.to_csv(
    os.path.join(OUTPUT_PATH, "image_quality_report.csv"),
    index=False
)

# ==========================================
# 5. IMAGE RESOLUTION ANALYSIS
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(df["Resolution"] / 1000000, bins=20, kde=True)

plt.title("Distribution of Image Resolution")
plt.xlabel("Resolution (Million Pixels)")
plt.ylabel("Number of Images")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "resolution_distribution.png"),
    dpi=300
)


# ==========================================
# 6. BRIGHTNESS ANALYSIS
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(df["Brightness"], bins=25, kde=True)

plt.title("Image Brightness Distribution")
plt.xlabel("Average Brightness")
plt.ylabel("Number of Images")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "brightness_distribution.png"),
    dpi=300
)


# ==========================================
# 7. CONTRAST ANALYSIS
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(df["Contrast"], bins=25, kde=True)

plt.title("Image Contrast Distribution")
plt.xlabel("Standard Deviation of Grayscale Intensity")
plt.ylabel("Number of Images")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "contrast_distribution.png"),
    dpi=300
)


# ==========================================
# 8. RGB COLOUR ANALYSIS
# ==========================================

rgb_means = df[["Red_Mean", "Green_Mean", "Blue_Mean"]].mean()

plt.figure(figsize=(8, 5))

rgb_means.plot(kind="bar")

plt.title("Average RGB Channel Intensity")
plt.xlabel("Colour Channels")
plt.ylabel("Mean Intensity")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "rgb_analysis.png"),
    dpi=300
)


# ==========================================
# 9. FILE SIZE ANALYSIS
# ==========================================

# 1. Resolution Distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["Resolution"] / 1000000, bins=25, kde=True)
plt.title("Image Resolution Distribution")
plt.xlabel("Resolution (Million Pixels)")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "resolution_distribution.png"), dpi=300)
plt.close()

# 2. Brightness Distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["Brightness"], bins=25, kde=True)
plt.title("Image Brightness Distribution")
plt.xlabel("Brightness")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "brightness_distribution.png"), dpi=300)
plt.close()

# 3. Contrast Distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["Contrast"], bins=25, kde=True)
plt.title("Image Contrast Distribution")
plt.xlabel("Contrast")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "contrast_distribution.png"), dpi=300)
plt.close()

# 4. RGB Analysis
plt.figure(figsize=(10, 6))
rgb_means = df[["Red_Mean", "Green_Mean", "Blue_Mean"]].mean()
sns.barplot(x=rgb_means.index, y=rgb_means.values)
plt.title("Average RGB Channel Values")
plt.xlabel("Colour Channels")
plt.ylabel("Average Pixel Intensity")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "rgb_analysis.png"), dpi=300)
plt.close()

# 5. File Size Distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["File_Size_MB"], bins=25, kde=True)
plt.title("Image File Size Distribution")
plt.xlabel("File Size (MB)")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "file_size_distribution.png"), dpi=300)
plt.close()

print("\n========== ANALYSIS COMPLETED ==========")
print("Total successfully analysed images:", len(df))
print("\nAll five plots and the CSV report are saved in the outputs folder.")