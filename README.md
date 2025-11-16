# KomaPress

Local, CPU-first manga text detection with ONNX Runtime.

Current scope: detect **panels, speech bubbles, text boxes and sfx** on every
page of a chapter (YOLO11 segmentation) and save the results as JSON.

## Setup

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the model `yolo11s-seg.onnx` from
[huggingface.co/chiqui7/yolo11-manga-seg](https://huggingface.co/chiqui7/yolo11-manga-seg)
and put it here (or modify its path in `config.py`):

```
models/
└── yolo11s-seg.onnx
```

## Usage

```bash
python main.py path/to/chapter              # -> output/<chapter>.json
python main.py path/to/chapter --preview    # + output/<chapter>/<page>.jpg
```

## Layout

```
main.py              run detection over a chapter folder
komapress/
├── config.py        paths and thresholds
├── detector.py      YOLO11-seg ONNX wrapper
├── chapter.py       Element / Page / Chapter + JSON save / load
└── preview.py       draw detections over pages
```
