
import tensorflow as tf
from pathlib import Path
import json

# ----------------------------------
# 1. PROJECT CONFIGURATION
# ----------------------------------

DATASET_PATH = Path(
    "dataset/raw/PlantVillage/PlantVillage/PlantVillage"
)

MODEL_PATH = Path("models/crop_disease_model.keras")
CLASS_NAMES_PATH = Path("models/class_names.json")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
SEED = 42

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

# ----------------------------------
# 2. LOAD TRAINING DATASET
# ----------------------------------

print("Loading training dataset...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

print("Loading validation dataset...")

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names
num_classes = len(class_names)

# Save class names for later predictions
with open(CLASS_NAMES_PATH, "w") as file:
    json.dump(class_names, file, indent=4)

print("Number of classes:", num_classes)

# ----------------------------------
# 3. OPTIMIZE DATA LOADING
# ----------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(
    buffer_size=AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    buffer_size=AUTOTUNE
)

# ----------------------------------
# 4. DATA AUGMENTATION
# ----------------------------------

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])

# ----------------------------------
# 5. LOAD MOBILENETV2
# ----------------------------------

print("\nLoading MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# ----------------------------------
# 6. BUILD THE MODEL
# ----------------------------------

inputs = tf.keras.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

# ----------------------------------
# 7. COMPILE THE MODEL
# ----------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ----------------------------------
# 8. TRAIN THE MODEL
# ----------------------------------


# ----------------------------------
# 8. SAVE CHECKPOINT AFTER EACH EPOCH
# ----------------------------------

checkpoint_path = "models/best_crop_disease_model.keras"

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    monitor="val_accuracy",
    save_best_only=True,
    save_weights_only=False,
    verbose=1
)

# ----------------------------------
# 9. TRAIN THE MODEL
# ----------------------------------

print("\nStarting model training...")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=5,
    callbacks=[checkpoint]
)

# ----------------------------------
# 10. SAVE THE FINAL MODEL
# ----------------------------------

model.save("models/crop_disease_model.keras")

print("\nModel training completed!")
print("Best model:", checkpoint_path)
print("Final model: models/crop_disease_model.keras")

# ----------------------------------
# 11. SAVE TRAINING HISTORY
# ----------------------------------

history_path = Path("reports/training_history.json")
history_path.parent.mkdir(parents=True, exist_ok=True)

with open(history_path, "w") as file:
    json.dump(history.history, file, indent=4)

print("Training history saved successfully!")
