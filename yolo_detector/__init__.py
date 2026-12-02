"""YOLOv8 + ByteTrack Real-Time Object Tracking package."""

from .config import DEFAULT_CONF, DEFAULT_IMG_SIZE, DEFAULT_MODEL, DEFAULT_TRACKER
from .detect import track_webcam

__all__ = [
    "DEFAULT_CONF",
    "DEFAULT_IMG_SIZE",
    "DEFAULT_MODEL",
    "DEFAULT_TRACKER",
    "track_webcam",
]
