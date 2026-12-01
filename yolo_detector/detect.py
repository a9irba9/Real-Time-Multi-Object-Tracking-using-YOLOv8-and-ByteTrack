"""Real-time webcam inference and visualization for YOLOv3."""

import time

import cv2
import tensorflow as tf

from .config import CLASS_NAMES, DEFAULT_INPUT_SIZE
from .utils import transform_images


def detect_webcam(
    model,
    class_names=CLASS_NAMES,
    input_size=DEFAULT_INPUT_SIZE,
    camera_index=0,
):
    """Run real-time YOLOv3 object detection on a webcam feed."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    @tf.function
    def infer(img_tensor):
        return model(img_tensor, training=False)

    print("Starting webcam detection. Press 'q' or 'Esc' to quit.")
    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            start_time = time.time()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            img = tf.expand_dims(frame_rgb, 0)
            img = transform_images(img, input_size)

            boxes, scores, classes, nums = infer(img)

            ih, iw = frame_bgr.shape[:2]
            num = int(nums[0])
            for i in range(num):
                y1, x1, y2, x2 = boxes[0][i].numpy()
                x1 = max(0, min(int(x1 * iw), iw - 1))
                x2 = max(0, min(int(x2 * iw), iw - 1))
                y1 = max(0, min(int(y1 * ih), ih - 1))
                y2 = max(0, min(int(y2 * ih), ih - 1))

                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cls = int(classes[0][i])
                score = float(scores[0][i])
                label = f"{class_names[cls]}: {score:.2f}"
                cv2.putText(
                    frame_bgr,
                    label,
                    (x1, max(y1 - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

            fps = 1.0 / max(time.time() - start_time, 1e-6)
            cv2.putText(
                frame_bgr,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

            cv2.imshow("YOLOv3 Real-Time Detection", frame_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
