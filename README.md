# Real-Time Object Detection using YOLOv3

A modular Python implementation of **YOLOv3** (Darknet-53 backbone with 3-scale detection heads) built with TensorFlow/Keras and OpenCV for real-time webcam object detection.

## Features

- **Real-Time Webcam Detection**: Captures live video from your webcam, runs YOLOv3 inference, and overlays bounding boxes, class labels, confidence scores, and live FPS.
- **80 COCO Classes**: Detects common objects (people, vehicles, animals, household items, etc.) using pretrained Darknet `yolov3.weights`.
- **Automatic Weight Download**: Downloads `yolov3.weights` automatically when `--download-weights` is passed.
- **Graph-Compiled Inference**: Uses `@tf.function` with `model(img, training=False)` for faster frame-by-frame inference.
- **Configurable Input Resolution**: Supports any input size that is a multiple of `32` (e.g., `416`, `320`, `256`) to balance accuracy and FPS.

## Project Structure

- [main.py](main.py) — CLI entry point for launching real-time webcam detection or inspecting the model summary.
- `yolo_detector/` — Core package:
  - [yolo_detector/config.py](yolo_detector/config.py) — Default input size, Darknet layer list, anchor boxes, anchor masks, and 80 COCO class names.
  - [yolo_detector/model.py](yolo_detector/model.py) — Darknet-53 backbone, YOLOv3 feature pyramid neck, 3-scale detection heads, bounding-box decoding, and combined NMS.
  - [yolo_detector/utils.py](yolo_detector/utils.py) — Darknet binary `.weights` loader, image resizing/normalization, IoU helper, and weight downloader.
  - [yolo_detector/detect.py](yolo_detector/detect.py) — OpenCV webcam capture loop, `@tf.function` inference, and bounding-box/FPS rendering.
- [requirements.txt](requirements.txt) — Python package dependencies (`tensorflow`, `opencv-python`, `matplotlib`, `numpy`).

## Prerequisites

- Python 3.10+ (tested on Python 3.12)
- A working webcam

## Setup

1. Create and activate the virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   > **Note:** If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or run `.\.venv\Scripts\python.exe` directly.

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

## Usage

Run real-time webcam detection (auto-downloading `yolov3.weights` to `weights/yolov3.weights` if not present):

```powershell
python main.py --download-weights
```

Once weights are downloaded, you can run:

```powershell
python main.py
```

Press **`q`** or **`Esc`** in the video window to quit.

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--weights` | `weights/yolov3.weights` | Path to the Darknet `yolov3.weights` file. |
| `--download-weights` | `False` | Download `yolov3.weights` automatically if missing. |
| `--input-size` | `416` | Model input image size (must be a multiple of `32`). |
| `--camera-index` | `0` | Webcam device index (use `1`, `2`, etc. for external cameras). |
| `--summary` | `False` | Print the YOLOv3 model summary and exit. |

## Performance Tips

- **Increase FPS**: Lower `--input-size` to `320` or `256` for faster inference on CPU:
  ```powershell
  python main.py --input-size 320
  ```
- **Select a different camera**:
  ```powershell
  python main.py --camera-index 1
  ```
