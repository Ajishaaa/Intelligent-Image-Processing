
import os
import cv2
import hashlib
import pandas as pd

TRAIN_PATH = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_train_HR"
VALID_PATH = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_valid_HR"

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

records = []
hashes = {}

for path in all_images:
    record = {
        "Filename": os.path.basename(path),
        "Path": path,
        "Format": os.path.splitext(path)[1].lower(),
        "Width": None,
        "Height": None,
        "Channels": None,
        "Status": "Valid",
        "Duplicate": "No"
    }

    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if image is None:
        record["Status"] = "Unreadable"
    else:
        height, width = image.shape[:2]
        channels = 1 if len(image.shape) == 2 else image.shape[2]

        record["Width"] = width
        record["Height"] = height
        record["Channels"] = channels

        if width <= 0 or height <= 0:
            record["Status"] = "Invalid dimensions"
        elif channels != 3:
            record["Status"] = "Unexpected channels"

        with open(path, "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()

        if file_hash in hashes:
            record["Duplicate"] = "Yes"
        else:
            hashes[file_hash] = path

    records.append(record)

df = pd.DataFrame(records)

os.makedirs("outputs", exist_ok=True)
df.to_csv("outputs/data_cleaning_report.csv", index=False)

print("========== DATA CLEANING REPORT ==========")
print("Training images:", len(train_images))
print("Validation images:", len(valid_images))
print("Total images:", len(all_images))

print("\nUnreadable images:", (df["Status"] == "Unreadable").sum())
print("Unexpected channel images:", (df["Status"] == "Unexpected channels").sum())
print("Duplicate images:", (df["Duplicate"] == "Yes").sum())
print("Valid images:", (df["Status"] == "Valid").sum())

print("\nReport saved: outputs/data_cleaning_report.csv")
print("==========================================")
