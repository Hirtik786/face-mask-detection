"""
compare_models.py
------------------
Evaluates the two already-trained models on the SAME validation set and
prints a side-by-side comparison table. Run this AFTER you have trained
both models:

    python train_mobilenetv2.py  --data dataset
    python train_densenet121.py  --data dataset
    python compare_models.py     --data dataset

This does not retrain anything — it only loads the saved .keras files and
evaluates them, so you can re-run it any time to regenerate the comparison.

Outputs:
    Prints a table of val_accuracy / val_loss / params / inference time
    to the terminal.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = 224
BATCH_SIZE = 32

MODELS = [
    {
        "name": "MobileNetV2",
        "model_path": "mask_detector.keras",
        "classes_path": "class_indices.json",
        "preprocess": tf.keras.applications.mobilenet_v2.preprocess_input,
    },
    {
        "name": "DenseNet121",
        "model_path": "mask_detector_densenet121.keras",
        "classes_path": "class_indices_densenet121.json",
        "preprocess": tf.keras.applications.densenet.preprocess_input,
    },
]


def evaluate_one(cfg: dict, data_dir: Path):
    model_path = Path(cfg["model_path"])
    classes_path = Path(cfg["classes_path"])

    if not model_path.exists():
        print(f"[skip] {cfg['name']}: {model_path} not found yet (train it first).")
        return None

    model = tf.keras.models.load_model(model_path)

    with open(classes_path) as f:
        class_indices = json.load(f)
    num_classes = len(class_indices)
    class_mode = "binary" if num_classes == 2 else "categorical"

    val_aug = ImageDataGenerator(preprocessing_function=cfg["preprocess"])
    val_gen = val_aug.flow_from_directory(
        data_dir / "val",
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode=class_mode,
        shuffle=False,
    )

    val_loss, val_acc = model.evaluate(val_gen, verbose=0)

    # rough single-image inference time, averaged over a few batches
    x_batch, _ = next(iter(val_gen))
    start = time.time()
    for _ in range(5):
        model.predict(x_batch[:1], verbose=0)
    avg_ms = (time.time() - start) / 5 * 1000

    n_params = model.count_params()

    return {
        "name": cfg["name"],
        "val_accuracy": val_acc,
        "val_loss": val_loss,
        "params": n_params,
        "avg_inference_ms": avg_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset", help="Folder containing train/ and val/")
    args = parser.parse_args()

    data_dir = Path(args.data)
    results = []

    for cfg in MODELS:
        print(f"\nEvaluating {cfg['name']}...")
        r = evaluate_one(cfg, data_dir)
        if r:
            results.append(r)

    if not results:
        print("\nNo trained models found. Train at least one model first.")
        return

    print("\n" + "=" * 72)
    print(f"{'Model':<15}{'Val Accuracy':<16}{'Val Loss':<12}{'Params':<14}{'Avg Infer (ms)':<15}")
    print("-" * 72)
    for r in results:
        print(
            f"{r['name']:<15}"
            f"{r['val_accuracy']*100:>6.2f}%{'':<8}"
            f"{r['val_loss']:<12.4f}"
            f"{r['params']:,<14}"
            f"{r['avg_inference_ms']:<15.2f}"
        )
    print("=" * 72)

    if len(results) == 2:
        best = max(results, key=lambda r: r["val_accuracy"])
        print(f"\nHigher validation accuracy: {best['name']} ({best['val_accuracy']*100:.2f}%)")


if __name__ == "__main__":
    main()
