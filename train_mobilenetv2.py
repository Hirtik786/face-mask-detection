"""
train_mobilenetv2.py
---------------------
Trains a face-mask classifier on top of a frozen MobileNetV2 backbone
(transfer learning), using the dataset/train and dataset/val folders
produced by prepare_dataset.py.

Usage:
    python train_mobilenetv2.py --data dataset --epochs 15 --fine_tune_epochs 10

Outputs:
    mask_detector.keras   -> the trained model
    training_curves.png   -> accuracy/loss plots
    class_indices.json    -> maps class index -> class name (needed at inference)
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = 224
BATCH_SIZE = 32


def build_model(num_classes: int) -> tf.keras.Model:
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # freeze backbone for stage 1

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid")(x)
        loss = "binary_crossentropy"
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        loss = "categorical_crossentropy"

    model = models.Model(inputs, outputs)
    return model, base_model, loss


def get_generators(data_dir: Path, num_classes: int):
    class_mode = "binary" if num_classes == 2 else "categorical"

    train_aug = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        rotation_range=15,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        horizontal_flip=True,
        brightness_range=(0.8, 1.2),
    )
    val_aug = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
    )

    train_gen = train_aug.flow_from_directory(
        data_dir / "train",
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode=class_mode,
        shuffle=True,
    )
    val_gen = val_aug.flow_from_directory(
        data_dir / "val",
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode=class_mode,
        shuffle=False,
    )
    return train_gen, val_gen


def plot_history(history_stage1, history_stage2, out_path: Path):
    acc = history_stage1.history.get("accuracy", []) + (history_stage2.history.get("accuracy", []) if history_stage2 else [])
    val_acc = history_stage1.history.get("val_accuracy", []) + (history_stage2.history.get("val_accuracy", []) if history_stage2 else [])
    loss = history_stage1.history.get("loss", []) + (history_stage2.history.get("loss", []) if history_stage2 else [])
    val_loss = history_stage1.history.get("val_loss", []) + (history_stage2.history.get("val_loss", []) if history_stage2 else [])

    epochs_range = range(1, len(acc) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs_range, acc, label="train")
    axes[0].plot(epochs_range, val_acc, label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs_range, loss, label="train")
    axes[1].plot(epochs_range, val_loss, label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved training curves to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset", help="Folder containing train/ and val/")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs for frozen-backbone stage")
    parser.add_argument("--fine_tune_epochs", type=int, default=10, help="Epochs for fine-tuning stage (0 to skip)")
    parser.add_argument("--out_model", default="mask_detector.keras")
    args = parser.parse_args()

    data_dir = Path(args.data)

    # Peek at one generator just to get class count/order
    probe_gen = ImageDataGenerator().flow_from_directory(data_dir / "train", target_size=(IMG_SIZE, IMG_SIZE))
    class_indices = probe_gen.class_indices  # e.g. {'with_mask': 0, 'without_mask': 1}
    num_classes = len(class_indices)
    print(f"Classes found: {class_indices}")

    with open("class_indices.json", "w") as f:
        json.dump(class_indices, f, indent=2)

    train_gen, val_gen = get_generators(data_dir, num_classes)
    model, base_model, loss = build_model(num_classes)

    model.compile(optimizer=optimizers.Adam(learning_rate=1e-3), loss=loss, metrics=["accuracy"])
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ModelCheckpoint(args.out_model, monitor="val_accuracy", save_best_only=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    print("\n=== Stage 1: training classifier head (backbone frozen) ===")
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    history2 = None
    if args.fine_tune_epochs > 0:
        print("\n=== Stage 2: fine-tuning top layers of MobileNetV2 ===")
        base_model.trainable = True
        # only unfreeze the last ~30 layers to avoid destroying pretrained features
        for layer in base_model.layers[:-30]:
            layer.trainable = False

        model.compile(optimizer=optimizers.Adam(learning_rate=1e-5), loss=loss, metrics=["accuracy"])
        history2 = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
        )

    model.save(args.out_model)
    print(f"\nSaved final model to {args.out_model}")

    plot_history(history1, history2, Path("training_curves.png"))

    # Final evaluation
    val_loss, val_acc = model.evaluate(val_gen)
    print(f"\nFinal validation accuracy: {val_acc:.4f}  |  validation loss: {val_loss:.4f}")


if __name__ == "__main__":
    main()
