# KomaPress

Local, CPU-first manga text detection and OCR with ONNX Runtime.

Current scope: detect **panels, speech bubbles, text boxes and sfx** on every
page of a chapter (YOLO11 segmentation), correct the text boxes by hand, read
them with **MangaOCR**, sort them in reading order, and save everything as
JSON.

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

- **Left**: open a chapter (its folder of images, or its saved JSON), run
  detection, OCR or ordering on all pages or the current page, save, export
  the texts, edit tools, page list.
- **Middle**: the page with its regions. Mouse wheel zooms, `F` fits the
  page. The bar below the page changes page (first / previous / next / last,
  or `Home` / `Left` / `Right` / `End`) and shows / hides each kind of region.
  Hovering a region highlights it and shows its confidence.
- **Right**: texts of the current page (click one to select its box,
  double-click it to edit its text), logs, and progress with `Cancel`.

Detection, OCR and ordering run in the background (pages can be browsed meanwhile,
`Cancel` stops after the current page). Each run is a single undo step
(`Ctrl+Z` restores the pages as they were before it) and is not saved
automatically: save with `Ctrl+S`.
OCR reads the box of each text region (straightened first when it is
rotated); moving, resizing or rotating a box clears its text (run OCR again).
The text is normalized: one form per sign (half-width ASCII, `...` for
ellipses, `~` for wave dashes, `ー` for dashes), no whitespace, and a run of
one character cut to 3. A text read with low confidence (below
`OCR_FLAG_CONF` in `config.py`, or cut short by the loop guard) is likely
wrong: its row is red and its box filled until you edit or confirm it
(double-click its row, then `OK`).

### Reading order

The text list shows the texts in reading order (detection order until
*Order* runs). *Order* puts each bubble and text in the region holding most
of it (texts: a bubble, else a panel; bubbles: a panel; sfx are left out),
then sorts each level with a recursive X-Y cut (gutters first; top to
bottom, right to left): panels together with the regions outside any panel,
the content of each panel, the texts of each bubble. Regions outside any
panel in the page margin (titles, teasers, ads, footnotes) are read last. A
large uncovered area of the page holding text is treated as a missed panel
while ordering. A panel whose content is mostly tilted (a phone screen drawn
at an angle) is sorted as if turned upright. Only the order of the texts is
kept.

The order then belongs to you: drag a row of the text list to move a text
(undoable). A new box is read last; other edits never reorder. Running
*Order* again sorts all the texts of the page again, manual moves included.

### Editing text boxes

Only text boxes can be edited (boxes are rectangles: meaningless for speech
bubbles and sfx). Panels, bubbles and sfx are only displayed, and hidden by
default: tick them below the page.

| Action | How |
|---|---|
| New text box | drag anywhere on the page, over other regions too |
| Select | click a text box |
| Move | drag the selected box |
| Resize | drag a handle of the selected box |
| Rotate | drag the round handle above the selected box (`Shift`: 15° steps) |
| Delete | `Delete` or *Delete text box* |
| Reorder | drag a row of the text list |
| Edit / confirm text | double-click a row of the text list |
| Undo / redo | `Ctrl+Z` / `Ctrl+Y` |
| Pan | middle button drag, or `Space` + drag |
| Save | `Ctrl+S` (*Save \** in red means unsaved edits) |

Running detection again on a page replaces all its regions, hand-made ones
included (undo the run to get them back).

### Exporting the texts

*Export texts…* writes the texts of the whole chapter in reading order, for
manual translation (unsaved edits included; texts not read yet or empty are
left out):

- `.txt`: each page's image file name, then one text per line, with a blank
  line between pages.
- `.csv`: two columns, `text` and an empty `translation`, with rows in the
  same pattern as the `.txt` lines; opens in any spreadsheet program.

### Saved regions (JSON)

`Save` (`Ctrl+S`) writes the chapter to `<folder name>.json` inside the
chapter folder, next to the images. Opening the folder loads it too.
*Open JSON…* (`Ctrl+Shift+O`) opens a saved chapter directly: its images are
the ones of the folder it is in, matched by file name, and it is saved back
to the same file. Moving or renaming the folder with its JSON keeps the work.

Each page stores its `layout` (panels, bubbles and sfx, only used to order
the texts) and its `texts`, in reading order (the list order is the order).
No link between regions is saved.

- `layout`: `kind`, `conf` and the mask `polygon` of each region.
- `texts`: `conf`, `polygon`, a `box` (`center`, `size`, `angle` in degrees,
  clockwise), the OCR `text` (`null` until read), its `text_conf` (mean
  token probability, 1.0 once edited or confirmed, `null` when not read) and
  a `source`.
  - `"model"`: detected; `polygon` is the segmentation mask, and the box is
    fitted to it (rotated when the text is clearly tilted: 5° to 45°,
    elongated, tighter than a straight box).
  - `"user"`: drawn or edited; the mask is dropped, `polygon` is the 4
    corners of the box and `conf` is 1.0.

The page shows every region's `polygon`; selecting a text shows its box
(thin outline + handles), which is what you edit and what OCR reads.

## Layout

```
main.py                  opens the app
komapress/
├── config.py            paths and model options
├── core/
│   ├── box.py           rotated text box + its fit to a detected mask
│   ├── chapter.py       Region / TextRegion / Page / Chapter + JSON save / load
│   ├── export.py        chapter texts to .txt / .csv (manual translation)
│   └── order.py         reading order of the texts (X-Y cut)
├── ai/                  model wrappers (arrays in, plain results out)
│   ├── detector.py      YOLO11-seg
│   └── ocr.py           MangaOCR
├── pipeline/            steps over pages (run in the background by the GUI)
│   ├── detection.py
│   ├── ocr.py           crops + batches across pages
│   └── order.py
└── gui/                 PySide6
    ├── window.py        main window and panels
    ├── canvas.py        page canvas: zoom, pan, overlays, hover, box editing
    ├── edits.py         undoable edits
    └── worker.py        background thread for the steps
```
