"""Path management and model options.

To change some of them on this computer only, write them in
`komapress/config_local.py` (not in the repository), e.g. `FONT_PATH`.
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"

YOLO_SEG_PATH = MODELS_DIR / "yolo11s-seg.onnx"
OCR_DIR = MODELS_DIR / "hayai-ocr"   # hayai_prefill_int4.onnx, hayai_decode_int8.onnx, pos_embedding.npy, tokenizer.json
SUGOI_DIR = MODELS_DIR / "sugoi-v4-ja-en-ctranslate2"   # CTranslate2 model + SentencePiece models
LAMA_PATH = MODELS_DIR / "LaMa-Large-ONNX-FP32.onnx"   # manga LaMa, any image size (ai/inpainter.py)

# Detection
CONF_THRESHOLD = 0.45
IOU_THRESHOLD = 0.45

# OCR: text boxes decoded together (larger = faster, more RAM)
OCR_BATCH_SIZE = 8
# OCR: a text read with a lower confidence is flagged until the user checks it
OCR_FLAG_CONF = 0.9

# Typesetting: font, and type sizes in pixels on a page 1365 pixels high (scaled to the others,
# see core/typeset.py)
FONT_PATH: Path | None = None  # none is provided: set yours in config_local.py
FONT_SIZE = 21
FONT_SIZE_MIN = 18
FONT_SIZE_MAX = 24

try:
    from komapress.config_local import *  # last: replaces the values above
except ModuleNotFoundError:
    pass
