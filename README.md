# Face Mask Detection — MobileNetV2 vs. DenseNet121

Detects whether a person is wearing a face mask, using transfer learning.
Two backbone architectures are provided so you can train and compare them:

- **MobileNetV2** (`train_mobilenetv2.py`) — primary/lightweight model
- **DenseNet121** (`train_densenet121.py`) — comparative model, architecturally
  distinct from MobileNetV2 (dense feature reuse vs. depthwise-separable convs)

Both are trained on identical data, identical train/val splits, and identical
augmentation/fine-tuning settings, so the only variable between the two runs
is the backbone itself — making the comparison meaningful.

Built for the Kaggle "Face Mask Detection" dataset (images + PASCAL VOC XML
annotations).

## 1. Folder layout (before you start)

Download the dataset from Kaggle and arrange it like this:

```
mask_detection_project/
├── data/
│   ├── images/            <- all .png/.jpg images from Kaggle go here
│   └── annotations/       <- all .xml files from Kaggle go here
├── prepare_dataset.py
├── train_mobilenetv2.py
├── train_densenet121.py
├── compare_models.py
├── predict.py
└── requirements.txt
```

## 2. Setup

```bash
cd mask_detection_project
python3 -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Step 1 — Build the classification dataset from the XML boxes

The Kaggle annotations mark face bounding boxes, not whole-image labels.
This script crops every labeled face out of every image, then splits the
crops into `dataset/train/` and `dataset/val/` folders by class.

```bash
python prepare_dataset.py --images data/images --annotations data/annotations --out dataset
```

You'll see output like:

```
Class distribution:
  with_mask                 total= 3232  train= 2586  val=  646
  without_mask              total=  833  train=  667  val=  166
```

By default `mask_weared_incorrect` is merged into `without_mask`
(binary task). To keep it as a 3rd class instead, open
`prepare_dataset.py` and set:

```python
MERGE_INCORRECT_INTO_NOMASK = False
```

> Note: the two classes are imbalanced (a lot more "with_mask" examples
> than "without_mask" in this dataset). The training script uses data
> augmentation to help, but if accuracy on the minority class is low,
> consider collecting/adding more "without_mask" images, or using
> `class_weight` in `model.fit(...)`.

## 4. Step 2 — Train

### Train the primary model (MobileNetV2)

```bash
python train_mobilenetv2.py --data dataset --epochs 15 --fine_tune_epochs 10
```

### Train the comparative model (DenseNet121)

```bash
python train_densenet121.py --data dataset --epochs 15 --fine_tune_epochs 10
```

Both scripts run in two stages:
1. **Frozen backbone** — only the new classifier head is trained (fast).
2. **Fine-tuning** — the last ~30 layers of the backbone are unfrozen and
   trained at a low learning rate to squeeze out extra accuracy.

Outputs from `train_mobilenetv2.py`:
- `mask_detector.keras` — the trained MobileNetV2 model
- `class_indices.json` — class name ↔ index mapping
- `training_curves.png` — accuracy/loss plots

Outputs from `train_densenet121.py`:
- `mask_detector_densenet121.keras` — the trained DenseNet121 model
- `class_indices_densenet121.json` — class name ↔ index mapping
- `training_curves_densenet121.png` — accuracy/loss plots

If training is slow on CPU, lower `--epochs` and `--fine_tune_epochs`,
or run this on Colab with a GPU runtime instead.

### Compare the two trained models

Once both models above have been trained, run:

```bash
python compare_models.py --data dataset
```

This loads both saved `.keras` files, evaluates them on the same validation
set, and prints a side-by-side table of validation accuracy, validation
loss, parameter count, and average inference time per image — handy for a
report or write-up. `predict.py` still uses MobileNetV2 by default (see
below for pointing it at the DenseNet121 model instead).

## 5. Step 3 — Run predictions

By default `predict.py` loads the MobileNetV2 model (`mask_detector.keras`).
On a single photo (can contain multiple faces):

```bash
python predict.py --image path/to/some_photo.jpg
```

To run predictions with the DenseNet121 model instead, point `predict.py`
at its files and set `--backbone densenet121` (each backbone needs its own
preprocessing function, and the script picks the right one automatically
based on this flag):

```bash
python predict.py --image path/to/some_photo.jpg \
    --model mask_detector_densenet121.keras \
    --classes class_indices_densenet121.json \
    --backbone densenet121
```

This saves `prediction_output.jpg` with bounding boxes drawn around every
detected face, colored green (mask) / red (no mask), labeled with
confidence %.

Or live on your webcam:

```bash
python predict.py --webcam
```

Press `q` to quit the webcam window.

## How it works, in short

1. **Face detection** at inference time uses OpenCV's Haar Cascade — fast
   and dependency-free, good enough for frontal faces. (The training
   data already had ground-truth boxes, so no detector was needed during
   training — we just cropped using the given coordinates.)
2. **Classification** uses transfer learning on two interchangeable
   backbones, both pretrained on ImageNet with their original 1000-class
   head removed and replaced by:
   `GlobalAveragePooling2D → Dropout → Dense(128, relu) → Dropout → Dense(output)`
   - **MobileNetV2** — lightweight, depthwise-separable convolutions with
     inverted residuals; fast and good for edge/CPU deployment.
   - **DenseNet121** — denser connectivity, each layer receives the
     concatenated feature maps of all preceding layers in its block;
     typically higher capacity, at the cost of more parameters and
     slower inference.
   For each, only the new head is trained at first; the backbone is
   fine-tuned afterward for a few epochs at a low learning rate.
3. **Comparison** — `compare_models.py` evaluates both trained models on
   the identical validation split and reports accuracy, loss, parameter
   count, and inference speed side by side.

## Common issues

- **"No .xml files found"** — check `--annotations` path is correct and
  files end in `.xml`.
- **Very low without_mask accuracy** — class imbalance; try
  `class_weight={0: w0, 1: w1}` in `model.fit()` inside
  `train_mobilenetv2.py`, weighted inversely to class frequency.
- **TensorFlow install issues on Apple Silicon / M1/M2 Macs** — use
  `tensorflow-macos` and `tensorflow-metal` instead of plain `tensorflow`
  in requirements.txt.
