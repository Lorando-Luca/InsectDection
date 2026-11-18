import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

# 1. Configuration
SEED = 42
IMAGES_PER_CLASS = 10

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_JSON = SCRIPT_DIR / "train_mini.json"
OUTPUT_JSON = SCRIPT_DIR / "train_mini_10perclass.json"

# Exact paths based on your setup:
# Dataset folder: C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\train_mini
# SOURCE_IMAGES_DIR must be the PARENT of 'train_mini' because file_name starts with 'train_mini/'
DATASET_BASE_DIR = Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet")
SOURCE_IMAGES_DIR = DATASET_BASE_DIR
DEST_IMAGES_DIR = DATASET_BASE_DIR / "train_mini_10perclass"


def to_win_long_path(path: Path) -> str:
    """Prepends \\\\?\\ on Windows to bypass the 260-character MAX_PATH limit."""
    resolved = str(path.resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def generate_mini_json(
    input_json: Path = INPUT_JSON,
    output_json: Path = OUTPUT_JSON,
    images_per_class: int = IMAGES_PER_CLASS,
    seed: int = SEED,
) -> None:
    """Subsamples `images_per_class` images per species and saves a new COCO JSON."""
    random.seed(seed)

    print(f"Loading {input_json}...")
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    anns_by_category = defaultdict(list)
    for ann in data["annotations"]:
        anns_by_category[ann["category_id"]].append(ann)

    print(f"Total categories found: {len(anns_by_category):,}")

    sampled_annotations = []
    for cat_id, anns in anns_by_category.items():
        if len(anns) >= images_per_class:
            sampled_annotations.extend(random.sample(anns, images_per_class))
        else:
            sampled_annotations.extend(anns)

    valid_image_ids = {ann["image_id"] for ann in sampled_annotations}
    sampled_images = [
        img for img in data["images"] if img["id"] in valid_image_ids
    ]

    mini_data = {
        "info": data["info"],
        "licenses": data["licenses"],
        "categories": data["categories"],
        "images": sampled_images,
        "annotations": sampled_annotations,
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(mini_data, f)

    print(f"Saved miniaturized JSON to: {output_json}")
    print(
        f"Final counts -> Categories: {len(mini_data['categories']):,}, "
        f"Images: {len(mini_data['images']):,}, "
        f"Annotations: {len(mini_data['annotations']):,}"
    )


def copy_sampled_images(
    json_path: Path = OUTPUT_JSON,
    source_dir: Path = SOURCE_IMAGES_DIR,
    dest_dir: Path = DEST_IMAGES_DIR,
) -> None:
    """Reads `json_path` and copies only the listed images from `source_dir` to `dest_dir`."""
    print(f"Loading image list from {json_path}...")
    with open(json_path, "r", encoding="utf-8") as f:
        mini_data = json.load(f)

    sampled_images = mini_data["images"]
    print(f"Source root: {source_dir}")
    print(f"Destination root: {dest_dir}")
    print(f"Copying {len(sampled_images):,} images...")

    copied_count = 0
    missing_count = 0

    for idx, img in enumerate(sampled_images, start=1):
        src_path = source_dir / img["file_name"]
        dst_path = dest_dir / img["file_name"]

        src_long = to_win_long_path(src_path)
        dst_long = to_win_long_path(dst_path)

        if os.path.exists(src_long):
            os.makedirs(os.path.dirname(dst_long), exist_ok=True)
            shutil.copy2(src_long, dst_long)
            copied_count += 1
        else:
            missing_count += 1

        if idx % 10000 == 0:
            print(f"Processed {idx:,} / {len(sampled_images):,} images... (Copied: {copied_count:,})")

    print(f"\nDone! Copied: {copied_count:,} | Missing: {missing_count:,}")


if __name__ == "__main__":
    # Run either function independently:
    # generate_mini_json()
    copy_sampled_images()