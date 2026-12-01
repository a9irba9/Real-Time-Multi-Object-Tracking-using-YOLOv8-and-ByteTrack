"""CLI entry point for real-time YOLOv3 webcam object detection."""

import argparse
import os

from yolo_detector import (
    CLASS_NAMES,
    YoloV3,
    detect_webcam,
    download_weights,
    load_darknet_weights,
)
from yolo_detector.config import DEFAULT_INPUT_SIZE


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv3 Real-Time Webcam Detection")
    parser.add_argument(
        "--weights",
        type=str,
        default="weights/yolov3.weights",
        help="Path to Darknet yolov3.weights file.",
    )
    parser.add_argument(
        "--download-weights",
        action="store_true",
        help="Download yolov3.weights if missing.",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=DEFAULT_INPUT_SIZE,
        help="Model input image size (default: 416).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print model summary and exit.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model = YoloV3(size=args.input_size, classes=len(CLASS_NAMES))
    if args.summary:
        model.summary()
        return

    if args.download_weights and not os.path.exists(args.weights):
        download_weights(args.weights)

    if os.path.exists(args.weights):
        load_darknet_weights(model, args.weights)
    else:
        raise FileNotFoundError(
            f"Weights file not found at '{args.weights}'. "
            "Pass --download-weights to download it automatically."
        )

    detect_webcam(
        model=model,
        class_names=CLASS_NAMES,
        input_size=args.input_size,
        camera_index=args.camera_index,
    )


if __name__ == "__main__":
    main()
