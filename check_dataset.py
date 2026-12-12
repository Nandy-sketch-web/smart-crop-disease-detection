
from pathlib import Path

DATASET_PATH = Path("dataset/raw/PlantVillage/PlantVillage/PlantVillage")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

total_images = 0
total_categories = 0

print("\nSMART CROP DISEASE DETECTION")
print("=" * 65)

for category in sorted(DATASET_PATH.iterdir()):
    if category.is_dir():
        count = sum(
            1 for file in category.rglob("*")
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        total_images += count
        total_categories += 1

        print(f"{category.name:<50} {count:>6}")

print("=" * 65)
print("Total categories:", total_categories)
print("Total images:", total_images)
