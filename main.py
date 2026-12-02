"""CLI entry point for real-time YOLOv8 + ByteTrack webcam object tracking."""

import argparse

from yolo_detector import (
    DEFAULT_CONF,
    DEFAULT_IMG_SIZE,
    DEFAULT_MODEL,
    DEFAULT_TRACKER,
    track_webcam,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLOv8 + ByteTrack Real-Time Webcam Object Tracking"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"YOLOv8 model weights (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default=DEFAULT_TRACKER,
        help=f"Tracker config (default: {DEFAULT_TRACKER}).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF,
        help=f"Confidence threshold (default: {DEFAULT_CONF}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMG_SIZE,
        help=f"Inference image size (default: {DEFAULT_IMG_SIZE}).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    track_webcam(
        model_name=args.model,
        tracker=args.tracker,
        conf=args.conf,
        imgsz=args.imgsz,
        camera_index=args.camera_index,
    )


if __name__ == "__main__":
    main()
