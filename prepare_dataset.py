
import tensorflow as tf
from pathlib import Path

# Dataset location
DATASET_PATH = Path(
    "dataset/raw/PlantVillage/PlantVillage/PlantVillage"
)

# Image settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

print("Loading training dataset...")

# Load 80% training images
train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

print("\nLoading validation dataset...")

# Load 20% validation images
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Get category names
class_names = train_dataset.class_names

print("\nDATASET PREPARATION COMPLETED")
print("=" * 50)
print("Number of categories:", len(class_names))
print("Categories:")

for name in class_names:
    print("-", name)

# Count images
train_count = sum(
    images.shape[0] for images, labels in train_dataset
)

validation_count = sum(
    images.shape[0] for images, labels in validation_dataset
)

print("\nTraining images:", train_count)
print("Validation images:", validation_count)
print("Total images:", train_count + validation_count)

# Optimize data loading
AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(
    buffer_size=AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    buffer_size=AUTOTUNE
)

print("\nDataset is ready for model training!")
