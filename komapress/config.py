"""Path management and model options."""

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
