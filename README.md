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

GUI:

```bash
python -m komapress.gui                     # empty window, then "Open chapter..."
python -m komapress.gui path/to/chapter     # open a chapter folder directly
```

- **Left**: open a chapter folder, run detection on the current page or all
  pages, save, page list. Detections already saved in
  `output/<chapter>.json` are loaded with the chapter.
- **Middle**: the page with its detections. Mouse wheel zooms, drag pans,
  `F` fits the page. The bar below the page changes page (first / previous /
  next / last, or `Home` / `Left` / `Right` / `End`) and shows / hides each
  kind of region. Hovering a region highlights it and shows its confidence.
- **Right**: logs.

Detection runs in the background (pages can be browsed meanwhile, `Cancel`
stops after the current page) and results are saved when it ends.

Command line:

```bash
python main.py path/to/chapter              # -> output/<chapter>.json
python main.py path/to/chapter --preview    # + output/<chapter>/<page>.jpg
python main.py path/to/chapter --gui        # + open the GUI when done
```

## Layout

```
main.py              run detection over a chapter folder (command line)
komapress/
├── config.py        paths and thresholds
├── detector.py      YOLO11-seg ONNX wrapper
├── detection.py     detection loop over pages (shared by main.py and the GUI)
├── chapter.py       Element / Page / Chapter + JSON save / load
├── preview.py       draw detections over pages
├── viewer.py        page view widget (zoom, pan, overlays, hover)
└── gui.py           main window (PySide6)
```
