# KomaPress

Local, CPU-first manga text detection, OCR and translation, Japanese to
English only.

Current scope: detect **panels, speech bubbles, text boxes and sfx** on every
page of a chapter (YOLO11 segmentation), correct the text boxes by hand, read
them with **MangaOCR**, sort them in reading order, translate them with
**Sugoi v4** (a first draft) or import your own translations, remove them
from the page images, and save everything as JSON. Texts in other languages are not supported: OCR and
translation of them give garbage.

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
├── yolo11s-seg.onnx              detection
├── manga-ocr-onnx/               OCR (MangaOCR, ONNX export)
│   ├── encoder_model.onnx
│   ├── decoder_model.onnx
│   └── vocab.txt
├── sugoi-v4-ja-en-ctranslate2/   translation (Sugoi v4, CTranslate2)
│   ├── model.bin
│   ├── config.json
│   ├── source_vocabulary.json
│   ├── target_vocabulary.json
│   ├── spm.ja.nopretok.model
│   └── spm.en.nopretok.model
└── LaMa-Large-ONNX-FP32.onnx     cleaning (LaMa, manga weights)
```

- Detection: YOLOv11 segmentation model from
  [huggingface.co/chiqui7/yolo11-manga-seg](https://huggingface.co/chiqui7/yolo11-manga-seg)
- OCR: MangaOCR files from [https://huggingface.co/mayocream/manga-ocr-onnx](https://huggingface.co/mayocream/manga-ocr-onnx)
- Translation: Sugoi v4 files from [https://huggingface.co/entai2965/sugoi-v4-ja-en-ctranslate2](https://huggingface.co/entai2965/sugoi-v4-ja-en-ctranslate2)
  (all files side by side in one folder)
- Cleaning: `LaMa-Large-ONNX-FP32.onnx` from [https://huggingface.co/neavo/LaMa-Large-ONNX-FP32](https://huggingface.co/neavo/LaMa-Large-ONNX-FP32)

## Usage

```bash
python main.py
```

- **Left**: open a chapter (its folder of images, or its saved JSON), run
  detection, OCR, ordering, translation or cleaning on all pages or the current page,
  save, export / import the texts as `.csv`, edit tools, page list.
- **Middle**: the page with its regions. Mouse wheel zooms, `F` fits the
  page. The bar below the page changes page (first / previous / next / last,
  or `Home` / `Left` / `Right` / `End`), shows / hides each kind of region and
  switches to the cleaned page (`cleaned`). Hovering a region highlights it and shows its confidence.
- **Right**: texts of the current page, each with its translation below it
  (click one to select its box, double-click it to edit its text), logs, and
  progress with `Cancel`.

Detection, OCR, ordering, translation and cleaning run in the background (pages can be browsed meanwhile,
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
| Delete | `Delete` or *Delete* |
| Select several | `Shift` + click other text boxes (again: take one out) |
| Merge | `M` or *Merge texts*, with several texts selected |
| Paint the mask | *Brush* (`B`), then drag on the selected text (see below) |
| Reorder | drag a row of the text list |
| Edit / confirm text | double-click a text in the text list |
| Edit translation | double-click a translation (the line below its text) |
| Undo / redo | `Ctrl+Z` / `Ctrl+Y` |
| Pan | middle button drag, or `Space` + drag |
| Save | `Ctrl+S` (*Save \** in red means unsaved edits) |

*Merge texts* makes one text of the selected ones, e.g. the columns of one
sentence detected apart, so that it is translated (and typeset) as a whole:
it keeps every mask part, its box is fitted around them all, it takes the
reading-order place of the first one, and their OCR texts are joined in
reading order (its translation is cleared).

The *Brush* paints the mask of the selected text (what *Clean* removes)
without touching its box, text or translation: drag adds to the mask, right
drag (or `Alt` + drag) erases from it, `[` / `]` or the size box next to the
button change its diameter (page pixels), `Ctrl` + click selects another
text. Use it for what the detection left out (a glyph cut off, furigana)
or took in too much; then run *Clean* again. Moving, resizing or rotating the
box afterwards drops the painted mask, like a detected one.

Running detection again on a page replaces all its regions, hand-made ones
included (undo the run to get them back).

### Translation

*Translate* gives each text read and holding Japanese an English translation
with Sugoi v4, replacing its previous one. Each text is translated on its
own, without the rest of the page: take it as a first draft. A text that
changes (OCR, edit, box moved) loses its translation; confirming a text
unchanged keeps it. Double-click a translation in the text list to edit it
(emptied: no translation).

To translate outside the app, *Export CSV…* writes the texts of the whole
chapter in reading order with their current translations (unsaved edits
included; texts not read yet or empty are left out). It opens in any
spreadsheet program:

- two columns, `text` and `translation`, after a header row;
- per page: a row with the image file name, then one row per text, and a
  blank row between pages.

Fill in the `translation` column, keep the rest as it is, save it as CSV
(UTF-8; commas, semicolons or tabs) and load it with *Import CSV…*. Its pages
are matched by file name and their rows to the texts by position. A page
whose file name is not in the chapter, or whose number of text rows differs
from its number of texts, is skipped with a warning; a row whose text was
edited since the export is imported with a warning. An empty translation
leaves the text untranslated. The import is a single undo step.

### Cleaning

*Clean* removes the texts from the page images (texts read or not; sfx are
kept). Each text is masked by its polygons grown by 2 pixels: the detected
polygon already holds the glyphs and their outline.

- On a uniform background (white, black or a smooth gradient, fitted around
  the text: most bubbles, caption boxes, page margins) the mask is filled with
  that background. Inside a bubble, only the part of the mask off the bubble
  outline.
- Everything else (texts over art or screentone, a patterned bubble, the
  part of a text crossing the bubble outline or leaving the bubble) is
  redrawn by LaMa, by windows around groups of close texts.

Tick `cleaned` below the page to see the result. Only the replaced pixels are
kept, as a transparent image of the page size (a patch) to lay over the
original page. Patches are saved with the chapter as
`cleaned/<image file name>.png` in its folder (`01.jpg` gives `01.jpg.png`)
and loaded back when it is opened. A patch is not updated when the texts of
its page change: run *Clean* again.

### Saved regions (JSON)

`Save` (`Ctrl+S`) writes the chapter to `<folder name>.json` inside the
chapter folder, next to the images. Opening the folder loads it too.
*Open JSON…* (`Ctrl+Shift+O`) opens a saved chapter directly: its images are
the ones of the folder it is in, matched by file name, and it is saved back
to the same file. Moving or renaming the folder with its JSON keeps the work.

Each page stores its `layout` (panels, bubbles and sfx, only used to order
the texts) and its `texts`, in reading order (the list order is the order).
No link between regions is saved. `cleaned` is the path of the page's patch
(see *Cleaning*), relative to the chapter folder, or `null` if the page is not
cleaned.

- `layout`: `kind`, `conf` and the mask `polygons` of each region (one
  polygon per part: a mask may be in pieces, e.g. the distant glyphs of an
  sfx; files with a single `polygon` still load).
- `texts`: `conf`, `polygons`, a `box` (`center`, `size`, `angle` in degrees,
  clockwise), the OCR `text` (`null` until read), its `text_conf` (mean
  token probability, 1.0 once edited or confirmed, `null` when not read), its
  `translation` (`null` until translated) and a `source`.
  - `"model"`: detected; `polygons` is the segmentation mask (possibly
    painted with the brush), and the box is fitted to the detected mask (rotated when the text is clearly tilted: 5° to 45°,
    elongated, tighter than a straight box).
  - `"user"`: drawn or edited; the mask is dropped, `polygons` is the 4
    corners of the box and `conf` is 1.0.

The page shows every region's `polygons`; selecting a text shows its box
(thin outline + handles), which is what you edit and what OCR reads.

## Layout

```
main.py                  opens the app
komapress/
├── config.py            paths and model options
├── core/
│   ├── box.py           rotated text box + its fit to a detected mask
│   ├── brush.py         brush strokes into a mask's polygons
│   ├── clean.py         text removal: bubble fill or LaMa
│   ├── chapter.py       Region / TextRegion / Page / Chapter + JSON save / load
│   ├── texts_csv.py     chapter texts to / translations from .csv
│   └── order.py         reading order of the texts (X-Y cut)
├── ai/                  model wrappers (arrays in, plain results out)
│   ├── detector.py      YOLO11-seg
│   ├── ocr.py           MangaOCR
│   ├── translator.py    Sugoi v4 (JA -> EN)
│   └── inpainter.py     LaMa
├── pipeline/            steps over pages (run in the background by the GUI)
│   ├── clean.py
│   ├── detection.py
│   ├── ocr.py           crops + batches across pages
│   ├── order.py
│   └── translate.py     Japanese texts only, one model call per page
└── gui/                 PySide6
    ├── window.py        main window and panels
    ├── canvas.py        page canvas: zoom, pan, overlays, hover, box editing
    ├── edits.py         undoable edits
    └── worker.py        background thread for the steps
```
