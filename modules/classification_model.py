
import cv2
import numpy as np
import pandas as pd
import os
import glob
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Dataset path
dataset_path = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_train_HR"

image_paths = glob.glob(
    os.path.join(dataset_path, "**", "*.png"),
    recursive=True
)

features = []

# Extract features from first 200 images
for path in image_paths[:200]:

    image = cv2.imread(path)

    if image is None:
        continue

    image = cv2.resize(image, (128, 128))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness = np.mean(gray)
    contrast = np.std(gray)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    edge_density = np.mean(cv2.Canny(gray, 100, 200)) / 255

    features.append([
        brightness,
        contrast,
        sharpness,
        edge_density
    ])

# Create DataFrame
df_features = pd.DataFrame(
    features,
    columns=["Brightness", "Contrast", "Sharpness", "Edge_Density"]
)

os.makedirs("outputs", exist_ok=True)
df_features.to_csv("outputs/pca_features.csv", index=False)

# Standardization
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df_features)

# Apply PCA
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_features)

# PCA DataFrame
pca_df = pd.DataFrame(
    pca_result,
    columns=["PC1", "PC2"]
)

pca_df.to_csv("outputs/pca_results.csv", index=False)

# Explained variance
print("PCA completed successfully!")
print("Explained variance:", pca.explained_variance_ratio_)
print("Total variance retained:",
      sum(pca.explained_variance_ratio_) * 100, "%")

# PCA visualization
plt.figure(figsize=(8, 6))
plt.scatter(pca_df["PC1"], pca_df["PC2"], alpha=0.6)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - Image Feature Analysis")
plt.savefig("outputs/pca_visualization.png")
plt.show()

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)
import seaborn as sns

# Prepare image-quality classification data
X_data = []
y_data = []
groups = []

rng = np.random.default_rng(42)

for source_id, path in enumerate(image_paths[:200]):

    image = cv2.imread(path)

    if image is None:
        continue

    image = cv2.resize(image, (128, 128))

    # Create four image-quality classes
    blurred = cv2.GaussianBlur(image, (5, 5), 0)

    noisy = np.clip(
        image.astype(np.float32) +
        rng.normal(0, 15, image.shape),
        0, 255
    ).astype(np.uint8)

    success, encoded = cv2.imencode(
        ".jpg", image,
        [cv2.IMWRITE_JPEG_QUALITY, 30]
    )

    if not success:
        continue

    compressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    variants = {
        "Original": image,
        "Blurred": blurred,
        "Noisy": noisy,
        "Compressed": compressed
    }

    for label, variant in variants.items():

        gray = cv2.cvtColor(variant, cv2.COLOR_BGR2GRAY)

        brightness = np.mean(gray)
        contrast = np.std(gray)
        sharpness = cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()
        edge_density = np.mean(
            cv2.Canny(gray, 100, 200)
        ) / 255

        X_data.append([
            brightness, contrast,
            sharpness, edge_density
        ])

        y_data.append(label)
        groups.append(source_id)

# Create dataset
X = np.array(X_data)
y = np.array(y_data)
groups = np.array(groups)

# Split by source image to avoid data leakage
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

# Standardize features for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = []
predictions = {}

for name, model in models.items():

    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        predictions[name] = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        predictions[name] = model.predict(X_test)

    pred = predictions[name]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(
            y_test, pred, average="macro",
            zero_division=0
        ),
        "Recall": recall_score(
            y_test, pred, average="macro",
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, pred, average="macro",
            zero_division=0
        )
    })

# Display comparison
results_df = pd.DataFrame(results)
print("\nMODEL PERFORMANCE COMPARISON")
print(results_df.round(4))

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

# Best model based on F1 score
best_model_name = results_df.loc[
    results_df["F1 Score"].idxmax(), "Model"
]

print("\nBest Model:", best_model_name)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions[best_model_name],
    labels=["Original", "Blurred", "Noisy", "Compressed"]
)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Original", "Blurred", "Noisy", "Compressed"],
    yticklabels=["Original", "Blurred", "Noisy", "Compressed"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Classification Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/classification_confusion_matrix.png")
plt.show()

print("\nClassification completed successfully!")
