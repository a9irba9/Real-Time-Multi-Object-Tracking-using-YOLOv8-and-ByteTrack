# Real-Time Multi-Object Tracking using YOLOv8 and ByteTrack

A clean, modular Python implementation of **real-time multi-object detection and tracking** using **Ultralytics YOLOv8** and **ByteTrack** with OpenCV webcam capture.

## Features

- **Real-Time Multi-Object Tracking**: Detects and tracks objects across webcam frames with persistent unique IDs using **ByteTrack**.
- **YOLOv8 Architecture**: Uses Ultralytics `yolov8n.pt` (nano) by default for fast CPU/GPU inference, with support for `yolov8s.pt`, `yolov8m.pt`, etc.
- **80 COCO Classes**: Recognizes people, vehicles, animals, and everyday objects out of the box.
- **Automatic Weight Download**: Ultralytics automatically downloads `yolov8n.pt` on first run.
- **Live FPS & Annotated Overlay**: Displays bounding boxes, class names, tracking IDs, confidence scores, and real-time FPS.

## Project Structure

- [main.py](main.py) — CLI entry point for launching real-time webcam tracking.
- `yolo_detector/` — Core package:
  - [yolo_detector/config.py](yolo_detector/config.py) — Default model, tracker, confidence threshold, and image size settings.
  - [yolo_detector/detect.py](yolo_detector/detect.py) — OpenCV webcam capture loop, `model.track(..., tracker="bytetrack.yaml")`, and FPS overlay.
- [requirements.txt](requirements.txt) — Python package dependencies (`ultralytics`, `opencv-python`).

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

Run real-time YOLOv8 + ByteTrack webcam tracking:

```powershell
python main.py
```

Press **`q`** or **`Esc`** in the video window to quit.

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model` | `yolov8n.pt` | YOLOv8 model weights (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, etc.). |
| `--tracker` | `bytetrack.yaml` | Tracker configuration (`bytetrack.yaml` or `botsort.yaml`). |
| `--conf` | `0.25` | Confidence threshold for detections. |
| `--imgsz` | `640` | Inference image size. |
| `--camera-index` | `0` | Webcam device index (`1`, `2`, etc. for external cameras). |

## Performance Tips

- **Increase FPS**: Lower `--imgsz` to `320` or `480` for faster inference on CPU:
  ```powershell
  python main.py --imgsz 320
  ```
- **Higher Accuracy**: Use a larger model such as `yolov8s.pt`:
  ```powershell
  python main.py --model yolov8s.pt
  ```
