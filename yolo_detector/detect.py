"""Real-time webcam multi-object tracking using YOLOv8 + ByteTrack."""

import time

import cv2
from ultralytics import YOLO

from .config import (
    DEFAULT_CONF,
    DEFAULT_IMG_SIZE,
    DEFAULT_MODEL,
    DEFAULT_TRACKER,
)


def track_webcam(
    model_name=DEFAULT_MODEL,
    tracker=DEFAULT_TRACKER,
    conf=DEFAULT_CONF,
    imgsz=DEFAULT_IMG_SIZE,
    camera_index=0,
):
    """Run real-time YOLOv8 + ByteTrack multi-object tracking on a webcam feed."""
    model = YOLO(model_name)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    print(
        f"Starting YOLOv8 ({model_name}) + {tracker} on camera {camera_index}. "
        "Press 'q' or 'Esc' to quit."
    )
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            start_time = time.time()
            results = model.track(
                frame,
                persist=True,
                tracker=tracker,
                conf=conf,
                imgsz=imgsz,
                verbose=False,
            )

            annotated_frame = results[0].plot()

            fps = 1.0 / max(time.time() - start_time, 1e-6)
            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

            cv2.imshow("YOLOv8 + ByteTrack Real-Time Tracking", annotated_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
