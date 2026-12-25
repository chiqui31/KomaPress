# KomaPress

Local, CPU-first manga translation tool, **Japanese to English only**: text
detection, OCR, translation, cleaning and typesetting, with a GUI to check and
correct every step.

Current scope:
- detect **panels, speech bubbles, texts and sfx** on every page of a chapter
- correct the texts by hand: add missing ones, delete unwanted ones, refine
  their masks
- read the texts (OCR), rotated ones included, and flag doubtful results
- sort the texts in reading order, using the detected layout
- translate them from Japanese to English with a fast local model, or import
  your own translations (CSV)
- remove the texts from the images (plain fill or inpainting)
- set the translations in the bubbles and export the pages as layered PSD files
- save the progress as JSON and the cleaned pages as PNG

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
├── hayai-ocr/                    OCR (Hayai OCR v2.7 supernova, ONNX export)
│   ├── hayai_prefill_int4.onnx
│   ├── hayai_decode_int8.onnx
│   ├── pos_embedding.npy
│   └── tokenizer.json
├── sugoi-v4-ja-en-ctranslate2/   translation (Sugoi v4, CTranslate2)
│   ├── model.bin
│   ├── config.json
│   ├── source_vocabulary.json
│   ├── target_vocabulary.json
│   ├── spm.ja.nopretok.model
│   └── spm.en.nopretok.model
└── LGLaMa.onnx                   cleaning (LaMa, manga weights)
```

- Detection: YOLOv11 segmentation model from
  [huggingface.co/chiqui7/yolo11-manga-seg](https://huggingface.co/chiqui7/yolo11-manga-seg)
- OCR: Hayai OCR files from [https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova-onnx](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova-onnx) (int4 `prefill` and int8 `decode`; take the four files from the same version)
- Translation: Sugoi v4 files from [https://huggingface.co/entai2965/sugoi-v4-ja-en-ctranslate2](https://huggingface.co/entai2965/sugoi-v4-ja-en-ctranslate2) (all files side by side in one folder)
- Cleaning: LGLaMa from [https://huggingface.co/neavo/LGLaMa-ONNX](https://huggingface.co/neavo/LGLaMa-ONNX)
  (download `model.onnx` and rename it `LGLaMa.onnx`)

Typesetting also needs at least one comic font (`.otf` or `.ttf`), not provided
because most of them can't be redistributed. Create `komapress/config_local.py`,
which stays out of the repository, with yours (the first one is the default):

```python
from pathlib import Path

FONTS = {
    "dialogue": Path(r"C:\path\to\font.otf"),
    "shout": Path(r"C:\path\to\other.otf"),
}
FONT_SIZES = (18, 21, 24)  # optional: smallest, reference, largest
```

Sizes are in pixels, as in the PSD files. Without `FONT_SIZES`, each page gets
sizes suited to its resolution (18, 21, 24 when it is 1365 pixels high).

## Usage

```bash
python main.py
```

The window has three parts:

- **Left**: open a chapter (a folder of images, or its saved JSON), run the
  steps, save, export / import texts, edit tools, page list
- **Middle**: the page and its detected regions; the bar below changes page,
  shows / hides each kind of region and switches to the cleaned or typeset page
- **Right**: the texts of the page with their translations, logs, progress

### Steps

Each step runs on the current page or on the whole chapter, in the background.
A run is a single undo step, and nothing is saved until you press `Ctrl+S`.

1. **Detect** finds the panels, bubbles, texts and sfx. Running it again
   replaces every region of the page, hand-made ones included.
2. **OCR** reads each text box. A row in red may be wrong: double-click it to
   correct or confirm the text.
3. **Order** sorts the texts in reading order. Drag a row to move a text.
4. **Translate** gives a first draft: each text is translated on its own,
   without the context of the page. Double-click a translation to edit it.
5. **Clean** removes the texts from the image (sfx are kept): plain
   backgrounds are filled, the rest is inpainted. Tick `cleaned` below the page
   to see the result, and run it again after changing texts or masks.
6. **Export PSD** writes one Photoshop file per page: the original, the cleaned
   parts and one editable layer per translation. Tick `typeset` below the page
   to see the result first; it always follows the current translations. Texts
   that do not fit their bubble are listed in the logs.

The size of a text is automatic: near the reference one, and towards the
smallest or the largest when its bubble calls for it. To give a text another
font or an exact size, double-click its translation.

### Editing

Only the texts can be edited; panels, bubbles and sfx are hidden by default.
Untick `text` below the page to read the typeset result without the boxes: the
text chosen in the list is then only marked by four corners.

| Action | How |
|---|---|
| New text box | drag on the page |
| Select | click (`Shift` + click: several) |
| Move / resize / rotate | drag the box / a handle / the round handle (`Shift`: 15° steps) |
| Delete | `Delete` |
| Merge selected texts | `M` |
| Reorder | drag a row of the text list |
| Edit text or translation | double-click it in the text list (or `Enter`), the Japanese or the English line |
| Read a dense text again | right-click, *Read as vertical columns* / *horizontal lines* |
| Grow / shrink the mask | right-click, *Grow mask by 1 px* / *Shrink mask by 1 px* |
| Paint the mask | `B`, then drag (right drag or `Alt` + drag: erase, `[` / `]`: brush size) |
| Undo / redo | `Ctrl+Z` / `Ctrl+Y` |
| Zoom / pan / fit | mouse wheel / middle button drag or `Space` + drag / `F` |
| Change page | `Left` / `Right`, `Home` / `End` |
| Save | `Ctrl+S` |

- The **box** is what OCR reads, the **mask** (plus 2 px all
  around) is what *Clean* removes. Painting
  outside the box makes it grow, so OCR reads the added part too.
- Moving, resizing or rotating a box clears its text and its painted mask.
- OCR can skip or repeat lines in long texts (about 10 lines or more): that is
  what the right-click reading is for.

### Translating outside the app

*Export CSV…* writes the texts of the chapter in reading order. Fill in the
`translation` column, leave the rest as it is, save as CSV (UTF-8) and load it
with *Import CSV…*. Pages whose file name or number of texts no longer match
are skipped with a warning.

### Saved files

Everything is saved in the chapter folder, so it can be moved or renamed:

- `<folder name>.json`: regions, texts, translations and reading order
- `cleaned/<image file name>.png`: the replaced pixels only, as a transparent
  image to lay over the original page
- `typeset/<image name>.psd`: written by *Export PSD* only

## Layout

```
main.py                  opens the app
komapress/
├── config.py            paths and model options
├── core/
│   ├── box.py           rotated text box + its fit to a detected mask
│   ├── brush.py         mask edits: brush strokes, grow / shrink
│   ├── clean.py         text removal: bubble fill or LaMa
│   ├── chapter.py       Region / TextRegion / Page / Chapter + JSON save / load
│   ├── lines.py         cuts a dense text between its lines
│   ├── typeset.py       layout of the translations: place, size, line breaks
│   ├── texts_csv.py     chapter texts to / translations from .csv
│   └── order.py         reading order of the texts (X-Y cut)
├── ai/                  model wrappers (arrays in, plain results out)
│   ├── detector.py      YOLO11-seg
│   ├── ocr.py           Hayai OCR
│   ├── translator.py    Sugoi v4 (JA -> EN)
│   └── inpainter.py     LaMa
├── pipeline/            steps over pages (run in the background by the GUI)
│   ├── clean.py
│   ├── detection.py
│   ├── ocr.py           crops + batches across pages, reading of one text
│   ├── order.py
│   ├── translate.py     one model call per page, texts without Japanese kept
│   └── typeset.py       typeset view and PSD export (sazba)
└── gui/                 PySide6
    ├── window.py        main window and panels
    ├── canvas.py        page canvas: zoom, pan, overlays, hover, box editing
    ├── text_list.py     texts of the page and their translations
    ├── text_dialog.py   dialogs to edit them, with the font and size
    ├── edits.py         undoable edits
    └── worker.py        background thread for the steps
```

## License

The code is under the MIT license. The models and fonts are not included and have
their own licenses.
