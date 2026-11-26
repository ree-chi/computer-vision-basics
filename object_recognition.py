"""Object recognition with a pretrained MobileNetV2 (ImageNet, 1000 classes).

Shows the top 3 predictions for an image, or runs live on the webcam.

Usage:
    python object_recognition.py --image cat.jpg
    python object_recognition.py --webcam
"""

import argparse

import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2, decode_predictions, preprocess_input)

model = MobileNetV2(weights="imagenet")


def recognize(frame_bgr, top=3):
    """Return the top predictions as (label, probability) pairs."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224)).astype(np.float32)
    batch = preprocess_input(np.expand_dims(resized, axis=0))
    predictions = decode_predictions(model.predict(batch, verbose=0), top=top)[0]
    return [(label, float(prob)) for _, label, prob in predictions]


def draw_predictions(frame, predictions):
    for i, (label, prob) in enumerate(predictions):
        text = f"{label}: {prob:.2f}"
        cv2.putText(frame, text, (10, 30 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame


def main():
    parser = argparse.ArgumentParser(description="Object recognition")
    parser.add_argument("--image", help="Image path")
    parser.add_argument("--webcam", action="store_true", help="Use the webcam")
    args = parser.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        predictions = recognize(frame)
        for label, prob in predictions:
            print(f"{label}: {prob:.2f}")
        cv2.imshow("Recognition", draw_predictions(frame, predictions))
        cv2.waitKey(0)
    elif args.webcam:
        camera = cv2.VideoCapture(0)
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            cv2.imshow("Recognition", draw_predictions(frame, recognize(frame)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
