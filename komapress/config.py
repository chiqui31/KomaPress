"""Path management and model options."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"   # json results + preview images

YOLO_SEG_PATH = MODELS_DIR / "yolo11s-seg.onnx"

CONF_THRESHOLD = 0.5
IOU_THRESHOLD = 0.45
