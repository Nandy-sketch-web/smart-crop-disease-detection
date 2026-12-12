
import matplotlib
matplotlib.use("Agg")

import tensorflow as tf
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

DATASET_PATH = Path(
    "dataset/raw/PlantVillage/PlantVillage/PlantVillage"
)

MODEL_PATH = Path("models/best_crop_disease_model.keras")
REPORT_PATH = Path("reports")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

REPORT_PATH.mkdir(parents=True, exist_ok=True)

print("\nSMART CROP DISEASE DETECTION")
print("=" * 60)

# ==========================================
# 2. LOAD VALIDATION DATASET
# ==========================================

print("\nLoading validation dataset...")

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

class_names = validation_dataset.class_names
num_classes = len(class_names)

print("Number of categories:", num_classes)

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

print("\nLoading best trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# ==========================================
# 4. GENERATE PREDICTIONS AND LABELS
# ==========================================

print("\nGenerating predictions...")

actual_labels = []
predicted_labels = []

# Process each batch only once so that
# predictions and actual labels stay aligned.

for images, labels in validation_dataset:

    predictions = model(images, training=False)

    batch_predictions = np.argmax(
        predictions.numpy(),
        axis=1
    )

    actual_labels.extend(labels.numpy())
    predicted_labels.extend(batch_predictions)

actual_labels = np.array(actual_labels)
predicted_labels = np.array(predicted_labels)

# ==========================================
# 5. CALCULATE ACCURACY
# ==========================================

accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

print("\nMODEL EVALUATION RESULTS")
print("=" * 60)

print(f"Validation Accuracy: {accuracy * 100:.2f}%")

print("Total validation images:", len(actual_labels))

# ==========================================
# 6. CHECK CLASS DISTRIBUTION
# ==========================================

print("\nVALIDATION CLASS DISTRIBUTION")
print("=" * 60)

for index, class_name in enumerate(class_names):

    count = np.sum(actual_labels == index)

    print(f"{class_name}: {count}")

# ==========================================
# 7. CLASSIFICATION REPORT
# ==========================================

print("\nGenerating classification report...")

labels = list(range(num_classes))

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=labels,
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print("=" * 60)
print(report)

report_file = REPORT_PATH / "classification_report.txt"

with open(report_file, "w") as file:

    file.write("SMART CROP DISEASE DETECTION\n")
    file.write("=" * 60 + "\n")

    file.write(
        f"Validation Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    file.write(report)

# ==========================================
# 8. GENERATE CONFUSION MATRIX
# ==========================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=labels
)

plt.figure(figsize=(18, 14))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title(
    "Smart Crop Disease Detection - Confusion Matrix",
    fontsize=16
)

plt.xlabel("Predicted Disease")
plt.ylabel("Actual Disease")

plt.xticks(rotation=90, fontsize=8)
plt.yticks(rotation=0, fontsize=8)

plt.tight_layout()

plt.savefig(
    REPORT_PATH / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 9. SAVE ACCURACY DETAILS
# ==========================================

with open(
    REPORT_PATH / "evaluation_accuracy.txt",
    "w"
) as file:

    file.write("SMART CROP DISEASE DETECTION\n")
    file.write("=" * 40 + "\n")

    file.write(
        f"Validation Accuracy: {accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Total Validation Images: {len(actual_labels)}\n"
    )

    file.write(
        f"Total Disease Categories: {num_classes}\n"
    )

# ==========================================
# 10. FINAL RESULT
# ==========================================

print("\n" + "=" * 60)
print("MODEL EVALUATION COMPLETED SUCCESSFULLY!")
print("=" * 60)

print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")

print("\nGenerated Files:")

print("1. reports/classification_report.txt")
print("2. reports/confusion_matrix.png")
print("3. reports/evaluation_accuracy.txt")

print("\nAll evaluation reports saved successfully!")
