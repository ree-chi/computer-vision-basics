"""Traffic sign classification on GTSRB with a Keras CNN (43 classes).

Expects the GTSRB training images in folders by class id:
    gtsrb/Train/0/*.png, gtsrb/Train/1/*.png, ... gtsrb/Train/42/*.png

Usage:
    python traffic_sign_classifier.py train --data gtsrb/Train --epochs 15
    python traffic_sign_classifier.py predict --image sign.png
"""

import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

IMAGE_SIZE = (32, 32)
NUM_CLASSES = 43
MODEL_PATH = "traffic_sign_cnn.keras"


def load_data(data_dir, batch_size=64):
    """Load images from class folders and split 80/20 into train and val."""
    common = dict(
        validation_split=0.2, seed=42, image_size=IMAGE_SIZE,
        batch_size=batch_size, label_mode="int",
        # sort folders as numbers so folder "10" means class 10
        class_names=[str(i) for i in range(NUM_CLASSES)],
    )
    train = tf.keras.utils.image_dataset_from_directory(data_dir, subset="training", **common)
    val = tf.keras.utils.image_dataset_from_directory(data_dir, subset="validation", **common)
    return train, val


def build_model():
    return models.Sequential([
        layers.Input(shape=IMAGE_SIZE + (3,)),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])


def train(data_dir, epochs):
    train_data, val_data = load_data(data_dir)
    model = build_model()
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    stop_early = tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    model.fit(train_data, validation_data=val_data, epochs=epochs, callbacks=[stop_early])

    loss, accuracy = model.evaluate(val_data)
    print(f"Validation accuracy: {accuracy:.3f}")
    model.save(MODEL_PATH)


def predict(image_path):
    model = tf.keras.models.load_model(MODEL_PATH)
    image = tf.keras.utils.load_img(image_path, target_size=IMAGE_SIZE)
    batch = np.expand_dims(tf.keras.utils.img_to_array(image), axis=0)
    probs = model.predict(batch, verbose=0)[0]
    class_id = int(np.argmax(probs))
    print(f"Predicted class: {class_id} ({probs[class_id]:.2f})")


def main():
    parser = argparse.ArgumentParser(description="Traffic sign classifier")
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("--data", default="gtsrb/Train")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--image")
    args = parser.parse_args()

    if args.mode == "train":
        train(args.data, args.epochs)
    else:
        predict(args.image)


if __name__ == "__main__":
    main()
