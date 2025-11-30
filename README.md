# KomaPress

Local, CPU-first manga text detection and OCR with ONNX Runtime.

Current scope: detect **panels, speech bubbles, text boxes and sfx** on every
page of a chapter (YOLO11 segmentation), correct the text boxes by hand, read
them with **MangaOCR**, and save everything as JSON.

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

Models are not in the repository. Put them here (or change their paths in
`komapress/config.py`):

```
models/
├── yolo11s-seg.onnx          detection
└── manga-ocr-onnx/           OCR (MangaOCR, ONNX export)
    ├── encoder_model.onnx
    ├── decoder_model.onnx
    └── vocab.txt
```

- Detection: YOLOv11 segmentation model from
  [huggingface.co/chiqui7/yolo11-manga-seg](https://huggingface.co/chiqui7/yolo11-manga-seg)
- OCR: MangaOCR files from [https://huggingface.co/mayocream/manga-ocr-onnx](https://huggingface.co/mayocream/manga-ocr-onnx)

## Usage

```bash
python main.py
```

- **Left**: open a chapter folder, run detection or OCR on all pages or the
  current page, save, edit tools, page list. Regions and texts already saved
  in `output/<chapter>.json` are loaded with the chapter.
- **Middle**: the page with its regions. Mouse wheel zooms, `F` fits the
  page. The bar below the page changes page (first / previous / next / last,
  or `Home` / `Left` / `Right` / `End`) and shows / hides each kind of region.
  Hovering a region highlights it and shows its confidence.
- **Right**: texts of the current page (click one to select its box), logs,
  and progress with `Cancel`.

Detection and OCR run in the background (pages can be browsed meanwhile,
`Cancel` stops after the current page). Each run is a single undo step
(`Ctrl+Z` restores the pages as they were before it) and is not saved
automatically: save with `Ctrl+S`.
OCR reads the text boxes only (a rotated box is straightened first); moving,
resizing or rotating a box clears its text (run OCR again).

### Editing text boxes

Only text boxes can be edited (boxes are rectangles: meaningless for speech
bubbles and sfx). Panels, bubbles and sfx are only displayed, and hidden by
default: tick them below the page.

| Action | How |
|---|---|
| New text box | drag anywhere on the page, over other regions too |
| Select | click a text box |
| Move | drag the selected box |
| Resize | drag a handle of the selected box (it becomes a rectangle) |
| Rotate | drag the round handle above the selected box (`Shift`: 15° steps) |
| Delete | `Delete` or *Delete text box* |
| Undo / redo | `Ctrl+Z` / `Ctrl+Y` |
| Pan | middle button drag, or `Space` + drag |
| Save | `Ctrl+S` (*Save \** in red means unsaved edits) |

Drawn and edited boxes are saved with `"source": "user"`, detected regions
with `"source": "model"`. Running detection again on a page replaces all its
regions, hand-made ones included (undo the run to get them back).
A rotated box has an `"angle"` (degrees, clockwise; 0 when not rotated): its
`polygon` is the rotated rectangle, its `bbox` the axis-aligned box around it.

## Layout

```
main.py                  opens the app
komapress/
├── config.py            paths and model options
├── core/
│   └── chapter.py       Element / Page / Chapter + JSON save / load
├── ai/                  model wrappers (arrays in, plain results out)
│   ├── detector.py      YOLO11-seg
│   └── ocr.py           MangaOCR
├── pipeline/            steps over pages (run in the background by the GUI)
│   ├── detection.py
│   └── ocr.py           crops + batches across pages
└── gui/                 PySide6
    ├── window.py        main window and panels
    ├── canvas.py        page canvas: zoom, pan, overlays, hover, box editing
    ├── edits.py         undoable edits
    └── worker.py        background thread for the steps
```
