# Computer Vision Basics

Three small projects from my deep learning and computer vision course,
built with OpenCV, TensorFlow and Keras.

```bash
pip install opencv-python tensorflow numpy
```

## 1. Lane detection (`lane_detection.py`)

Finds lane lines in road images or videos with classic computer vision.
The steps are grayscale, Gaussian blur, Canny edges, a triangle region of interest and Hough lines.
The left and right lines are averaged into one lane line per side.

```bash
python lane_detection.py --source road.jpg
python lane_detection.py --source road.mp4
```

## 2. Object recognition (`object_recognition.py`)

Recognises everyday objects with a MobileNetV2 pretrained on ImageNet (1000 classes).
It shows the top 3 predictions on an image or on a live webcam feed.

```bash
python object_recognition.py --image cat.jpg
python object_recognition.py --webcam
```

## 3. Traffic sign classification (`traffic_sign_classifier.py`)

A Keras CNN that classifies German traffic signs into 43 classes.
It is trained on the GTSRB dataset (German Traffic Sign Recognition Benchmark), using an 80/20 train and validation split with early stopping.

```bash
python traffic_sign_classifier.py train --data gtsrb/Train --epochs 15
python traffic_sign_classifier.py predict --image sign.png
```

The dataset is not included. Download GTSRB from Kaggle and point `--data` to the `Train` folder.
