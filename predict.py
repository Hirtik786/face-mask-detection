"""
predict.py
----------
Runs a trained mask detector on a new image (or your webcam).
Uses OpenCV's built-in Haar Cascade to find faces, crops each one,
and classifies it with either the trained MobileNetV2 or DenseNet121
model (pick via --backbone, matching whichever --model file you pass).

Usage:
    python predict.py --image path/to/photo.jpg
    python predict.py --webcam
    python predict.py --image path/to/photo.jpg \
        --model mask_detector_densenet121.keras \
        --classes class_indices_densenet121.json \
        --backbone densenet121
"""

import argparse
import json

import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 224
COLORS = {
    "with_mask": (0, 200, 0),       # green
    "without_mask": (0, 0, 255),    # red
    "mask_weared_incorrect": (0, 165, 255),  # orange
}

PREPROCESS_FNS = {
    "mobilenetv2": tf.keras.applications.mobilenet_v2.preprocess_input,
    "densenet121": tf.keras.applications.densenet.preprocess_input,
}


def load_model_and_classes(model_path="mask_detector.keras", classes_path="class_indices.json"):
    model = tf.keras.models.load_model(model_path)
    with open(classes_path) as f:
        class_indices = json.load(f)
    # invert: {0: 'with_mask', 1: 'without_mask'}
    idx_to_class = {v: k for k, v in class_indices.items()}
    is_binary = len(idx_to_class) == 2
    return model, idx_to_class, is_binary


def classify_face(model, face_bgr, idx_to_class, is_binary, preprocess_fn):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))
    arr = preprocess_fn(face_resized.astype("float32"))
    arr = np.expand_dims(arr, axis=0)

    pred = model.predict(arr, verbose=0)

    if is_binary:
        prob = float(pred[0][0])
        # idx 0 vs 1 depends on class_indices.json — handle generically
        class_1_name = idx_to_class[1]
        class_0_name = idx_to_class[0]
        if prob >= 0.5:
            return class_1_name, prob
        else:
            return class_0_name, 1 - prob
    else:
        class_id = int(np.argmax(pred[0]))
        confidence = float(pred[0][class_id])
        return idx_to_class[class_id], confidence


def process_frame(frame, face_cascade, model, idx_to_class, is_binary, preprocess_fn):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    for (x, y, w, h) in faces:
        face_crop = frame[y:y + h, x:x + w]
        if face_crop.size == 0:
            continue
        label, confidence = classify_face(model, face_crop, idx_to_class, is_binary, preprocess_fn)
        color = COLORS.get(label, (255, 255, 255))

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        text = f"{label} ({confidence*100:.1f}%)"
        cv2.putText(frame, text, (x, max(y - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Path to a single image to run inference on")
    parser.add_argument("--webcam", action="store_true", help="Run live on webcam instead")
    parser.add_argument("--model", default="mask_detector.keras")
    parser.add_argument("--classes", default="class_indices.json")
    parser.add_argument(
        "--backbone",
        choices=["mobilenetv2", "densenet121"],
        default="mobilenetv2",
        help="Which backbone's preprocessing to use (must match --model)",
    )
    parser.add_argument("--out", default="prediction_output.jpg", help="Where to save annotated image result")
    args = parser.parse_args()

    if not args.image and not args.webcam:
        parser.error("Provide either --image <path> or --webcam")

    preprocess_fn = PREPROCESS_FNS[args.backbone]
    model, idx_to_class, is_binary = load_model_and_classes(args.model, args.classes)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    if args.webcam:
        cap = cv2.VideoCapture(0)
        print("Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = process_frame(frame, face_cascade, model, idx_to_class, is_binary, preprocess_fn)
            cv2.imshow("Mask Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        frame = process_frame(frame, face_cascade, model, idx_to_class, is_binary, preprocess_fn)
        cv2.imwrite(args.out, frame)
        print(f"Saved annotated result to {args.out}")


if __name__ == "__main__":
    main()
