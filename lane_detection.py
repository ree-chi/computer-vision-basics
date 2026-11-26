"""Lane line detection with OpenCV.

Pipeline: grayscale -> blur -> Canny edges -> region of interest
-> Hough lines -> average left and right lane -> draw on frame.

Usage:
    python lane_detection.py --source road.jpg
    python lane_detection.py --source road.mp4
"""

import argparse

import cv2
import numpy as np


def region_of_interest(edges):
    """Keep only the triangle in front of the car where lanes appear."""
    height, width = edges.shape
    triangle = np.array([[(0, height), (width // 2, int(height * 0.6)), (width, height)]])
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, triangle, 255)
    return cv2.bitwise_and(edges, mask)


def make_line(frame, slope, intercept):
    """Turn slope and intercept into two points from the bottom up to 60% height."""
    height = frame.shape[0]
    y1 = height
    y2 = int(height * 0.6)
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return [x1, y1, x2, y2]


def average_lanes(frame, lines):
    """Split Hough lines into left and right by slope and average each side."""
    left, right = [], []
    if lines is None:
        return []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if x1 == x2:
            continue
        slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)
        if abs(slope) < 0.3:  # ignore almost horizontal lines
            continue
        (left if slope < 0 else right).append((slope, intercept))

    lanes = []
    for side in (left, right):
        if side:
            slope, intercept = np.mean(side, axis=0)
            lanes.append(make_line(frame, slope, intercept))
    return lanes


def detect_lanes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    cropped = region_of_interest(edges)
    lines = cv2.HoughLinesP(cropped, 2, np.pi / 180, threshold=100,
                            minLineLength=40, maxLineGap=5)

    overlay = np.zeros_like(frame)
    for x1, y1, x2, y2 in average_lanes(frame, lines):
        cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 10)
    return cv2.addWeighted(frame, 0.8, overlay, 1, 0)


def main():
    parser = argparse.ArgumentParser(description="Lane detection")
    parser.add_argument("--source", required=True, help="Image or video path")
    args = parser.parse_args()

    if args.source.lower().endswith((".jpg", ".jpeg", ".png")):
        result = detect_lanes(cv2.imread(args.source))
        cv2.imwrite("lanes_output.jpg", result)
        cv2.imshow("Lanes", result)
        cv2.waitKey(0)
    else:
        video = cv2.VideoCapture(args.source)
        while video.isOpened():
            ok, frame = video.read()
            if not ok:
                break
            cv2.imshow("Lanes", detect_lanes(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
