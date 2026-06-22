"""
prepare_dataset.py
-------------------
Converts the Kaggle "Face Mask Detection" dataset (images/ + annotations/ in
PASCAL VOC XML format) into a clean image-classification dataset that
MobileNetV2 can be trained on.

What it does:
  1. Reads every XML annotation file.
  2. For every <object> bounding box inside it, crops that face region out of
     the corresponding image.
  3. Saves the crop into dataset/<class_name>/<original_name>_<idx>.jpg

By default it produces 2 classes (binary task):
  - with_mask
  - without_mask   (mask_weared_incorrect is merged into without_mask,
                    since "incorrectly worn" still means not properly protected)

Set MERGE_INCORRECT_INTO_NOMASK = False below if you want 3 separate classes
instead (with_mask / without_mask / mask_weared_incorrect).

After cropping, it splits each class into train/ and val/ folders (80/20).

Usage:
    python prepare_dataset.py --images data/images --annotations data/annotations --out dataset
"""

import argparse
import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
MERGE_INCORRECT_INTO_NOMASK = True   # set False to keep 3 classes
VAL_SPLIT = 0.2
RANDOM_SEED = 42
MIN_FACE_SIZE = 20  # px, skip tiny/garbage boxes


def map_label(raw_label: str) -> str:
    raw_label = raw_label.strip().lower()
    if raw_label == "with_mask":
        return "with_mask"
    if raw_label == "mask_weared_incorrect":
        return "without_mask" if MERGE_INCORRECT_INTO_NOMASK else "mask_weared_incorrect"
    return "without_mask"


def crop_faces(images_dir: Path, annotations_dir: Path, crops_dir: Path):
    crops_dir.mkdir(parents=True, exist_ok=True)
    xml_files = sorted(annotations_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No .xml files found in {annotations_dir}")

    total_crops = 0
    skipped = 0

    for xml_path in xml_files:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        filename = root.find("filename").text
        img_path = images_dir / filename
        if not img_path.exists():
            # try common extension fallback
            alt = images_dir / (xml_path.stem + ".png")
            img_path = alt if alt.exists() else img_path
        if not img_path.exists():
            print(f"  [skip] image not found for {xml_path.name}")
            continue

        img = Image.open(img_path).convert("RGB")
        img_w, img_h = img.size

        for idx, obj in enumerate(root.findall("object")):
            label = map_label(obj.find("name").text)
            box = obj.find("bndbox")
            xmin = int(box.find("xmin").text)
            ymin = int(box.find("ymin").text)
            xmax = int(box.find("xmax").text)
            ymax = int(box.find("ymax").text)

            # clamp to image bounds
            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax, ymax = min(img_w, xmax), min(img_h, ymax)

            if (xmax - xmin) < MIN_FACE_SIZE or (ymax - ymin) < MIN_FACE_SIZE:
                skipped += 1
                continue

            crop = img.crop((xmin, ymin, xmax, ymax))
            class_dir = crops_dir / label
            class_dir.mkdir(parents=True, exist_ok=True)

            out_name = f"{xml_path.stem}_{idx}.jpg"
            crop.save(class_dir / out_name, quality=95)
            total_crops += 1

    print(f"\nCropped {total_crops} face images. Skipped {skipped} tiny/invalid boxes.")
    return crops_dir


def split_train_val(crops_dir: Path, dataset_dir: Path):
    random.seed(RANDOM_SEED)
    class_names = [d.name for d in crops_dir.iterdir() if d.is_dir()]

    for split in ("train", "val"):
        for c in class_names:
            (dataset_dir / split / c).mkdir(parents=True, exist_ok=True)

    print("\nClass distribution:")
    for c in class_names:
        files = list((crops_dir / c).glob("*.jpg"))
        random.shuffle(files)
        n_val = int(len(files) * VAL_SPLIT)
        val_files = files[:n_val]
        train_files = files[n_val:]

        for f in train_files:
            shutil.copy(f, dataset_dir / "train" / c / f.name)
        for f in val_files:
            shutil.copy(f, dataset_dir / "val" / c / f.name)

        print(f"  {c:25s} total={len(files):5d}  train={len(train_files):5d}  val={len(val_files):5d}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="Path to folder of original images")
    parser.add_argument("--annotations", required=True, help="Path to folder of .xml annotation files")
    parser.add_argument("--out", default="dataset", help="Output dataset folder (will contain train/ and val/)")
    parser.add_argument("--tmp_crops", default="_crops_tmp", help="Temp folder for cropped faces before split")
    args = parser.parse_args()

    images_dir = Path(args.images)
    annotations_dir = Path(args.annotations)
    dataset_dir = Path(args.out)
    crops_dir = Path(args.tmp_crops)

    if crops_dir.exists():
        shutil.rmtree(crops_dir)
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    print("Step 1/2: cropping faces from bounding boxes...")
    crop_faces(images_dir, annotations_dir, crops_dir)

    print("\nStep 2/2: splitting into train/val...")
    split_train_val(crops_dir, dataset_dir)

    shutil.rmtree(crops_dir)
    print(f"\nDone. Dataset ready at: {dataset_dir.resolve()}")
    print(f"  {dataset_dir}/train/<class>/*.jpg")
    print(f"  {dataset_dir}/val/<class>/*.jpg")


if __name__ == "__main__":
    main()
