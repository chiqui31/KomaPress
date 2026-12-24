"""KomaPress main window: chapter controls on the left, the page in the middle,
texts and logs on the right.

[Layout]
    left     Open chapter (folder) or Open JSON / scope (all pages or current page) + Detect, OCR,
             Order, Translate, Clean, Export PSD (one column) / Save / Export CSV, Import CSV (core/texts_csv.py) / Edit (undo / redo,
             delete), page list, current page info
    middle   page canvas (`canvas.PageCanvas`), below it: first / previous
             page, kind checkboxes, cleaned / typeset page view + fit page, next / last page
    right    texts of the current page in reading order, each with its
             translation below it (`text_list.TextList`; click: select the box;
             double-click: edit the text or the translation; drag: reorder), log console
             (records of the "komapress" logger), progress + Cancel (only
             while a step runs)

[Steps: detection, OCR, order, translation, cleaning]
Run in a background thread (`worker.PageWorker`), one page at a time, so the
window stays responsive: pages can be browsed meanwhile and Cancel stops
before the next page (OCR: the next batch). Editing is disabled meanwhile.
Each model is loaded on its first run (ordering and cleaning need none). The text list
lists the texts in reading order: detection order until Order runs. The
order then belongs to the user: rows can be dragged (undoable), a new box is
read last, other edits never reorder; running Order again resorts them all. A run is one undo step (`StepRun`,
also when canceled: it holds the finished pages) and is not saved by itself.

[Editing]
Text boxes only (EDIT_KIND): other kinds are shown, never edited. Every edit
is an undoable command (`QUndoStack`): add, delete, move, resize, rotate. Undo / redo
may switch to the page the edit belongs to. An edited region becomes a "user"
region. Unsaved edits are signalled on the Save button and in the title (*),
and offered to be saved before opening another chapter or closing.
Moving, resizing or rotating a box clears its OCR text and drops its mask.
Shift + click selects several texts: Merge (M) makes one text of them (e.g.
the columns of one sentence detected apart), so it is translated and
typeset as a whole.
The Brush (B) paints the selected text's mask instead (what Clean removes, plus 2 px,
e.g. a glyph or furigana YOLO cut off): drag adds, right drag / Alt + drag
erases, [ and ] change its size. Its box grows to hold what is added, so OCR
reads it too (it never shrinks); its text and translation stay. Read it again
(right click) or run Clean again to see the result.
Right click on a text (its box or its row) opens its menu:
- Read as vertical columns / horizontal lines: OCR of this text only, a few
  lines at a time, already read or not (for a dense text OCR gets lost in).
  Runs in the background like a step, and is one undo step.
- Grow / Shrink mask by 1 px: the outline of its mask, all around. The menu
  stays open to repeat it; each click is an undo step.
Editing a text (double-click it in the list; confirming it unchanged counts) marks
it checked. A doubtful text (read below OCR_FLAG_CONF, not checked yet) has a
red row and a filled box.

[Hidden boxes]
Unticking "text" hides the boxes until the user ticks it again: choosing or
editing a text in the list only marks its place with four corners (around the
translation on the typeset page, else around the box), so the page stays
readable. Only what needs the boxes shows them again:
drawing one, the brush, growing / shrinking a mask.

[Translations]
Filled by the Translate step or imported from a .csv file (Export CSV, edit
it outside, Import CSV); an import is one undo step, like a run.
Double-clicking the translation in a row edits it, with its font and size
(undoable; emptied: no translation). A text that
changes loses its translation (see core/chapter.py).

[Cleaned pages]
The Clean step removes the texts from the page images (core/clean.py); the
"cleaned" checkbox below the page shows the cleaned version where there is
one, keeping the zoom. Saved with the chapter (see core/chapter.py).

[Typeset pages]
The "typeset" checkbox shows the translations set on the cleaned page
(pipeline/typeset.py). It is drawn again whenever the page changes, so it
always matches the current texts: there is no step to run, nothing to save.
Export PSD writes the same pages as layered files, on the chosen scope; PSDs
already there may have been retouched by hand: the user is asked first.
The fonts and sizes come from the config; a text can have its own (see
[Translations]).
sazba, which draws them, is only imported when one of the two is used.
"""

from __future__ import annotations

import html
import logging
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QModelIndex, QObject, QPoint, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QKeySequence, QShortcut, QUndoStack
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QListWidget,
    QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSplitter, QStyle,
    QSpinBox, QToolButton, QVBoxLayout, QWidget, QWidgetAction,
)

from komapress import config
from komapress.core import brush
from komapress.core.box import Box
from komapress.core.chapter import Chapter, Page, Region, TextRegion
from komapress.core.texts_csv import export_csv, import_csv
from komapress.core.typeset import Sizes
from komapress.gui.canvas import KINDS, PageCanvas, to_pixmap
from komapress.gui.edits import (
    AddText, Change, ChangeMask, ChangeRegion, DeleteText, EditCommand, EditText, EditTranslation, MergeTexts,
    MoveText, StepRun,
)
from komapress.gui.text_dialog import ask_text, ask_translation
from komapress.gui.text_list import TRANSLATION, TextList
from komapress.gui.worker import Job, PageWorker
from komapress.pipeline.clean import clean_pages, load_inpainter
from komapress.pipeline.detection import detect_pages, load_detector
from komapress.pipeline.ocr import load_ocr, ocr_pages, read_text
from komapress.pipeline.order import order_pages
from komapress.pipeline.translate import load_translator, translate_pages

log = logging.getLogger("komapress")

MIN_WINDOW_SIZE = (1024, 640)  # logical pixels
LEFT_MIN_WIDTH = 180           # panels never narrower than this
RIGHT_MIN_WIDTH = 220
NAV_ICON_SIZE = 28             # page arrows below the image, pixels
PROGRESS_HEIGHT = 30           # progress bar below the logs, pixels
# Full-height band: the native Windows 11 style draws a thin line whatever the height
PROGRESS_STYLE = """
QProgressBar { border: 1px solid #9a9a9a; border-radius: 4px; background: #e8e8e8;
               text-align: center; font-weight: bold; }
QProgressBar::chunk { background: #3d8ee6; border-radius: 3px; }
"""
LOG_COLORS = {logging.WARNING: "#b36b00", logging.ERROR: "#c62828"}
EDIT_KIND = "text"           # the only kind that can be drawn / edited (boxes only:
                             # meaningless for bubbles and sfx, rarely rectangular)
VISIBLE_KINDS = {"text"}     # kinds shown when the app opens
# Mouse actions listed under the edit buttons: with the brush off / on
BOX_HELP = (("New box", "drag"), ("Select", "click"), ("Select several", "Shift + click"),
            ("Move", "drag the box"), ("Resize, rotate", "drag a handle"),
            ("Read again, mask", "right-click"), ("Pan", "Space + drag"))
BRUSH_HELP = (("Add to the mask", "drag"), ("Erase", "right drag"), ("Brush size", "[ and ]"),
              ("Select another text", "Ctrl + click"), ("Pan", "Space + drag"))
BRUSH_SIZES = (2, 400, 24)  # brush diameter, page pixels: min, max, default
BRUSH_STEP = 1.25           # [ and ] scale the brush by this
SAVE_DIRTY_STYLE = "QPushButton { font-weight: bold; color: #c62828; }"
MENU_BUTTON_STYLE = ("QPushButton { text-align: left; border: none; padding: 5px 24px; }"
                     "QPushButton:hover { background: palette(highlight); color: palette(highlighted-text); }")


# ------------------------------------------------------------------------------
# Logs -> console panel
# ------------------------------------------------------------------------------

class _LogBridge(QObject):
    message = Signal(int, str)  # (level, formatted line)


class QtLogHandler(logging.Handler):
    """Forwards log records to the GUI. Records may come from the detection
    thread: the signal delivers them in the GUI thread (queued connection)."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.bridge = _LogBridge()
        self.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        self.bridge.message.emit(record.levelno, self.format(record))


# ------------------------------------------------------------------------------
# Main window
# ------------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.chapter: Chapter | None = None
        self.models: dict[str, Any] = {}  # step name -> model, loaded on its first run
        self.worker: PageWorker | None = None
        self.n_done = 0
        self.before_run: list[tuple[Page, object, str, Any]] = []  # values a run may change
        self.text_rows: list[TextRegion] = []  # text list row -> text region
        self.reading: TextRegion | None = None  # text being read alone (right click)
        self.typesetter: Any = None  # of the typeset view, loaded on its first use
        self.drawn_sizes: dict[TextRegion, int] = {}  # type size of each text of that view
        self.shown_warnings: tuple[Page, list[str]] | None = None  # last ones of that view

        self.undo_stack = QUndoStack(self)
        # Bound methods, not lambdas: Qt drops these connections when the window
        # is destroyed (a lambda would still run while the stack is being deleted)
        self.undo_stack.cleanChanged.connect(self.update_title)
        self.undo_stack.canUndoChanged.connect(self.update_buttons)
        self.undo_stack.canRedoChanged.connect(self.update_buttons)

        self.view = PageCanvas(editable_kinds={EDIT_KIND})
        self.view.selection_changed.connect(self.on_selection_changed)
        self.view.box_drawn.connect(self.on_box_drawn)
        self.view.region_moved.connect(self.on_region_moved)
        self.view.region_resized.connect(self.on_region_resized)
        self.view.region_rotated.connect(self.on_region_rotated)
        self.view.mask_painted.connect(self.on_mask_painted)
        self.view.menu_requested.connect(self.show_text_menu)

        self.splitter = QSplitter()
        self.splitter.addWidget(self._build_left_panel())
        self.splitter.addWidget(self._build_middle_panel())
        self.splitter.addWidget(self._build_right_panel())
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([260, 1000, 380])
        self.splitter.splitterMoved.connect(self.limit_splitter)
        self.setCentralWidget(self.splitter)

        for key, slot in (
            (Qt.Key.Key_Right, lambda: self.step(1)), (Qt.Key.Key_PageDown, lambda: self.step(1)),
            (Qt.Key.Key_Left, lambda: self.step(-1)), (Qt.Key.Key_PageUp, lambda: self.step(-1)),
            (Qt.Key.Key_Home, lambda: self.go_to(0)), (Qt.Key.Key_End, lambda: self.go_to(-1)),
            (Qt.Key.Key_F, self.view.fit),
            (Qt.Key.Key_Delete, self.delete_selected),
            (Qt.Key.Key_M, self.merge_selected),
            (Qt.Key.Key_B, lambda: self.brush_button.isEnabled() and self.brush_button.toggle()),
            (Qt.Key.Key_BracketLeft, lambda: self.scale_brush(1 / BRUSH_STEP)),
            (Qt.Key.Key_BracketRight, lambda: self.scale_brush(BRUSH_STEP)),
            (QKeySequence.StandardKey.Undo, self.undo),
            ("Ctrl+Y", self.redo), ("Ctrl+Shift+Z", self.redo),
            ("Ctrl+Q", self.close),  # StandardKey.Quit is empty on Windows
            (QKeySequence.StandardKey.Open, self.choose_chapter),
            ("Ctrl+Shift+O", self.choose_json),
            (QKeySequence.StandardKey.Save, self.save_chapter),
        ):
            QShortcut(QKeySequence(key), self, slot)

        self.log_handler = QtLogHandler()
        self.log_handler.bridge.message.connect(self.append_log)
        log.addHandler(self.log_handler)
        log.setLevel(logging.INFO)  # default is WARNING: INFO lines would never reach the console
        self.set_chapter(None)

    # Panels -------------------------------------------------------------------

    def _build_left_panel(self) -> QWidget:
        self.open_button = QPushButton("Open chapter…")
        self.open_button.setToolTip("Folder of page images (Ctrl+O)")
        self.open_button.clicked.connect(self.choose_chapter)
        self.open_json_button = QPushButton("Open JSON…")
        self.open_json_button.setToolTip("Saved chapter: its images are the ones of its folder (Ctrl+Shift+O)")
        self.open_json_button.clicked.connect(self.choose_json)
        open_row = QHBoxLayout()
        open_row.addWidget(self.open_button)
        open_row.addWidget(self.open_json_button)

        self.scope_box = QComboBox()
        self.scope_box.addItems(["All pages", "Current page"])  # first item = default
        self.detect_button = QPushButton("Detect")
        self.detect_button.setToolTip("Detect panels, bubbles, texts and sfx "
                                      "(replaces the page's previous regions)")
        self.detect_button.clicked.connect(self.start_detection)
        self.ocr_button = QPushButton("OCR")
        self.ocr_button.setToolTip("Read the text boxes (replaces their previous text)")
        self.ocr_button.clicked.connect(self.start_ocr)
        self.order_button = QPushButton("Order")
        self.order_button.setToolTip("Sort the texts in reading order from the panels and bubbles "
                                     "(replaces the previous order, manual moves included)")
        self.order_button.clicked.connect(self.start_order)
        self.translate_button = QPushButton("Translate")
        self.translate_button.setToolTip("Translate the read Japanese texts to English "
                                         "(replaces their previous translation)")
        self.translate_button.clicked.connect(self.start_translation)
        self.clean_button = QPushButton("Clean")
        self.clean_button.setToolTip("Remove the texts from the page images "
                                     "(replaces the previous cleaned pages)")
        self.clean_button.clicked.connect(self.start_clean)
        self.psd_button = QPushButton("Export PSD")
        self.psd_button.setToolTip("Write the typeset pages as layered Photoshop files, in the \"typeset\" "
                                   "folder of the chapter (unsaved edits included)")
        self.psd_button.clicked.connect(self.start_psd_export)

        self.save_button = QPushButton("Save")
        self.save_button.setToolTip("Write the chapter's JSON and its cleaned pages, in its folder (Ctrl+S)")
        self.save_button.clicked.connect(self.save_chapter)
        self.export_button = QPushButton("Export CSV…")
        self.export_button.setToolTip("Write the texts in reading order and their translations to a "
                                      ".csv file, to translate outside the app (unsaved edits included)")
        self.export_button.clicked.connect(self.export_chapter_csv)
        self.import_button = QPushButton("Import CSV…")
        self.import_button.setToolTip("Read the translations of an exported .csv file "
                                      "(replaces the previous translations of its pages)")
        self.import_button.clicked.connect(self.import_chapter_csv)
        csv_row = QHBoxLayout()
        csv_row.addWidget(self.export_button)
        csv_row.addWidget(self.import_button)

        # Edit (text boxes): undo / redo, delete
        self.undo_button = QPushButton("Undo")
        self.undo_button.setToolTip("Undo the last edit (Ctrl+Z)")
        self.undo_button.clicked.connect(self.undo)
        self.redo_button = QPushButton("Redo")
        self.redo_button.setToolTip("Redo (Ctrl+Y)")
        self.redo_button.clicked.connect(self.redo)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setToolTip("Delete the selected text box (Delete)")
        self.delete_button.clicked.connect(self.delete_selected)
        self.merge_button = QPushButton("Merge texts")
        self.merge_button.setToolTip("Make one text of the selected ones (Shift + click to select several) (M)")
        self.merge_button.clicked.connect(self.merge_selected)
        self.brush_button = QPushButton("Brush")
        self.brush_button.setCheckable(True)
        self.brush_button.setToolTip("Paint the selected text's mask: drag adds, right drag erases (B)")
        self.brush_button.toggled.connect(self.on_brush_toggled)
        self.brush_size = QSpinBox()
        self.brush_size.setRange(*BRUSH_SIZES[:2])
        self.brush_size.setValue(BRUSH_SIZES[2])
        self.brush_size.setSuffix(" px")
        self.brush_size.setToolTip("Brush diameter, page pixels ([ and ])")
        self.brush_size.valueChanged.connect(lambda size: self.view.set_brush_radius(size / 2))
        self.view.set_brush_radius(BRUSH_SIZES[2] / 2)
        brush_row = QHBoxLayout()
        brush_row.addWidget(self.brush_button)
        brush_row.addWidget(self.brush_size)
        self.help = QLabel()
        self.help.setWordWrap(True)
        self.help.setStyleSheet("color: #707070;")
        self.update_help()

        undo_row = QHBoxLayout()
        undo_row.addWidget(self.undo_button)
        undo_row.addWidget(self.redo_button)

        self.page_list = QListWidget()
        self.page_info = QLabel()  # current page: number, file name, size
        self.page_info.setWordWrap(True)
        self.page_list.currentRowChanged.connect(self.show_page)
        self.page_list.currentRowChanged.connect(lambda _row: self.update_nav_buttons())

        panel = QWidget()
        panel.setMinimumWidth(LEFT_MIN_WIDTH)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addLayout(open_row)
        layout.addSpacing(8)
        layout.addWidget(self.scope_box)
        for button in (self.detect_button, self.ocr_button, self.order_button, self.translate_button,
                       self.clean_button, self.psd_button):
            layout.addWidget(button)  # one column, in pipeline order
        layout.addSpacing(8)
        layout.addWidget(self.save_button)
        layout.addLayout(csv_row)
        layout.addSpacing(12)
        layout.addWidget(QLabel("Edit text boxes"))
        layout.addLayout(undo_row)
        delete_row = QHBoxLayout()
        delete_row.addWidget(self.delete_button)
        delete_row.addWidget(self.merge_button)
        layout.addLayout(delete_row)
        layout.addLayout(brush_row)
        layout.addWidget(self.help)
        layout.addSpacing(12)
        layout.addWidget(QLabel("Pages"))
        layout.addWidget(self.page_list, stretch=1)
        layout.addWidget(self.page_info)
        return panel

    def _build_right_panel(self) -> QWidget:
        self.text_list = TextList()
        self.text_list.currentRowChanged.connect(self.on_text_row_chosen)
        self.text_list.edit_requested.connect(self.on_text_edit)
        self.text_list.setToolTip("Double-click a text or its translation (with its font and size) to edit it (Enter, F2)\n"
                                  "Drag a row to change the reading order\n"
                                  "Right-click to read the text again or change its mask")
        self.text_list.model().rowsMoved.connect(self.on_text_rows_moved)
        self.text_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.text_list.customContextMenuRequested.connect(self.on_text_list_menu)
        texts = QWidget()
        texts_layout = QVBoxLayout(texts)
        texts_layout.setContentsMargins(0, 0, 0, 0)
        texts_layout.addWidget(QLabel("Texts"))
        texts_layout.addWidget(self.text_list)

        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(5000)  # oldest lines dropped
        self.console.setFont(QFont("Consolas", 9))

        self.progress = QProgressBar()
        self.progress.setFixedHeight(PROGRESS_HEIGHT)
        self.progress.setStyleSheet(PROGRESS_STYLE)
        self.progress.setFormat("%v / %m pages")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setFixedHeight(PROGRESS_HEIGHT)
        self.cancel_button.clicked.connect(self.cancel_task)
        self.progress_row = QWidget()  # shown only while a step runs
        row = QHBoxLayout(self.progress_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.progress, stretch=1)  # takes the panel width, never more
        row.addWidget(self.cancel_button)
        self.progress_row.hide()

        panel = QWidget()
        panel.setMinimumWidth(RIGHT_MIN_WIDTH)
        logs = QWidget()
        logs_layout = QVBoxLayout(logs)
        logs_layout.setContentsMargins(0, 0, 0, 0)
        logs_layout.addWidget(QLabel("Logs"))
        logs_layout.addWidget(self.console)

        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(texts)
        split.addWidget(logs)
        split.setChildrenCollapsible(False)
        split.setSizes([600, 300])

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(split, stretch=1)
        layout.addWidget(self.progress_row)
        return panel

    def _build_middle_panel(self) -> QWidget:
        """Page canvas with its controls below it:
        |<  <   [x] panel [x] bubble [x] sfx [x] text   [x] cleaned [x] typeset   Fit page   >  >|"""
        icons = QStyle.StandardPixmap
        self.nav_buttons: dict[str, QToolButton] = {}
        for name, icon, tip, slot in (
            ("first", icons.SP_MediaSkipBackward, "First page (Home)", lambda: self.go_to(0)),
            ("previous", icons.SP_ArrowLeft, "Previous page (Left)", lambda: self.step(-1)),
            ("next", icons.SP_ArrowRight, "Next page (Right)", lambda: self.step(1)),
            ("last", icons.SP_MediaSkipForward, "Last page (End)", lambda: self.go_to(-1)),
        ):
            button = QToolButton()
            button.setIcon(self.style().standardIcon(icon))
            button.setIconSize(QSize(NAV_ICON_SIZE, NAV_ICON_SIZE))
            button.setMinimumSize(NAV_ICON_SIZE + 16, NAV_ICON_SIZE + 12)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            self.nav_buttons[name] = button

        self.kind_boxes: dict[str, QCheckBox] = {}
        for kind in KINDS:
            box = QCheckBox(kind)
            box.setChecked(kind in VISIBLE_KINDS)
            box.toggled.connect(self.update_visibility)
            self.kind_boxes[kind] = box
        self.cleaned_box = QCheckBox("cleaned")
        self.cleaned_box.setToolTip("Show the page without its texts (Clean step), where it was cleaned")
        self.cleaned_box.toggled.connect(lambda _on: self.refresh_image())
        self.typeset_box = QCheckBox("typeset")
        self.typeset_box.setToolTip("Show the translations set on the cleaned page, as Export PSD writes them "
                                    "(untick \"text\" to hide the boxes)")
        self.typeset_box.toggled.connect(lambda _on: self.refresh_image())
        fit = QPushButton("Fit page")
        fit.setToolTip("Reset the zoom so the whole page fits the panel (F)")
        fit.clicked.connect(self.view.fit)

        controls = QHBoxLayout()
        controls.setContentsMargins(6, 4, 6, 4)
        controls.addWidget(self.nav_buttons["first"])
        controls.addWidget(self.nav_buttons["previous"])
        controls.addStretch(1)
        for box in self.kind_boxes.values():
            controls.addWidget(box)
        controls.addSpacing(12)
        controls.addWidget(self.cleaned_box)
        controls.addWidget(self.typeset_box)
        controls.addSpacing(12)
        controls.addWidget(fit)
        controls.addStretch(1)
        controls.addWidget(self.nav_buttons["next"])
        controls.addWidget(self.nav_buttons["last"])

        # No margin around the canvas: the panel width IS the canvas width,
        # which `limit_splitter` relies on
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.view, stretch=1)
        layout.addLayout(controls)
        return panel

    # Chapter ------------------------------------------------------------------

    def choose_chapter(self) -> None:
        if self.busy or not self.maybe_save():
            return
        start = str(self.chapter.folder.parent) if self.chapter else str(config.ROOT_DIR)
        folder = QFileDialog.getExistingDirectory(self, "Open chapter folder", start)
        if folder:
            self.open_chapter(Path(folder))

    def choose_json(self) -> None:
        if self.busy or not self.maybe_save():
            return
        start = str(self.chapter.folder) if self.chapter else str(config.ROOT_DIR)
        path, _ = QFileDialog.getOpenFileName(self, "Open saved chapter", start, "Chapter (*.json)")
        if path:
            self.open_chapter(Path(path))

    def open_chapter(self, path: Path) -> None:
        """Load a chapter: a folder of images, with the regions of its JSON
        (`<folder name>.json` inside it) if there is one, or a JSON file."""
        try:
            if path.is_dir():
                chapter = Chapter(path)
                if chapter.json_path.is_file():
                    chapter = Chapter.load_json(chapter.json_path)
            else:
                chapter = Chapter.load_json(path)
            if chapter.json_path.is_file():
                log.info("Loaded regions from %s", chapter.json_path)
                cleaned = sum(p.cleaned is not None for p in chapter.pages)
                if cleaned:
                    log.info("Loaded %d cleaned page(s): tick \"cleaned\" below the page to show them", cleaned)
        except Exception as exc:
            log.error("Could not open %s: %s", path, exc)
            return
        log.info("%s: %d page(s)", chapter.name, len(chapter.pages))
        self.set_chapter(chapter)

    def set_chapter(self, chapter: Chapter | None) -> None:
        self.chapter = chapter
        self.undo_stack.clear()
        self.page_list.blockSignals(True)
        self.page_list.clear()
        for page in chapter.pages if chapter else []:
            self.page_list.addItem(page.filename)
        self.page_list.blockSignals(False)
        self.update_title()
        self.update_buttons()
        self.update_nav_buttons()
        if chapter and chapter.pages:
            self.page_list.setCurrentRow(0)
            self.show_page(0)
        else:
            self.view.clear_page()
            self.update_counts(None)
            self.update_text_list(None)
            self.page_info.setText("No page in this folder." if chapter else
                                   "Open a chapter folder to start (Ctrl+O).")

    def save_chapter(self) -> bool:
        if self.chapter is None or self.busy:
            return False
        path = self.chapter.json_path
        try:
            self.chapter.save()
        except OSError as exc:
            log.error("Could not save %s: %s", path, exc)
            return False
        self.undo_stack.setClean()
        log.info("Saved %s", path)
        return True

    def export_chapter_csv(self) -> None:
        if self.chapter is None or self.busy:
            return
        start = str(self.chapter.folder / f"{self.chapter.name}.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", start, "CSV spreadsheet (*.csv)")
        if not path:
            return
        path = Path(path)
        if path.suffix.lower() != ".csv":  # no extension typed
            path = path.with_name(path.name + ".csv")
        try:
            export_csv(self.chapter, path)
        except OSError as exc:
            log.error("Could not export %s: %s", path, exc)
            return
        log.info("Exported the texts to %s", path)

    def import_chapter_csv(self) -> None:
        if self.chapter is None or self.busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Import CSV", str(self.chapter.folder),
                                              "CSV spreadsheet (*.csv)")
        if not path:
            return
        try:
            rows = import_csv(self.chapter, path)
        except (OSError, ValueError) as exc:
            log.error("Could not import %s: %s", path, exc)
            return
        changes: list[Change] = [(page, t, "translation", t.translation, translation)
                                 for page, t, translation in rows if translation != t.translation]
        if not changes:
            log.info("Imported %s: no translation changed", path)
            return
        for _page, t, _attr, _old, new in changes:
            t.translation = new
        n_pages = len({page for page, *_ in changes})
        self.undo_stack.push(StepRun(self.pages_changed, f"import translations ({n_pages} page(s))", changes))
        self.pages_changed([page for page, *_ in changes])
        log.info("Imported %s: %d translation(s) changed on %d page(s), not saved yet", path,
                 len(changes), n_pages)

    def maybe_save(self) -> bool:
        """Offer to save unsaved edits. False if the user cancels."""
        if self.chapter is None or self.undo_stack.isClean():
            return True
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self, "Unsaved edits", f"Save the edits of {self.chapter.name}?",
            buttons.Save | buttons.Discard | buttons.Cancel, buttons.Save,
        )
        if answer == buttons.Save:
            return self.save_chapter()
        return answer == buttons.Discard

    def update_title(self, *_: object) -> None:
        """Unsaved edits: "*" in the title ([*] placeholder, shown by Qt when
        the window is modified) and a highlighted "Save *" button."""
        dirty = self.chapter is not None and not self.undo_stack.isClean()
        self.setWindowTitle(f"KomaPress - {self.chapter.name}[*]" if self.chapter else "KomaPress")
        self.setWindowModified(dirty)
        self.save_button.setText("Save *" if dirty else "Save")
        self.save_button.setStyleSheet(SAVE_DIRTY_STYLE if dirty else "")

    # Pages --------------------------------------------------------------------

    @property
    def current_page(self) -> Page | None:
        row = self.page_list.currentRow()
        if self.chapter is None or not 0 <= row < len(self.chapter.pages):
            return None
        return self.chapter.pages[row]

    def show_page(self, index: int) -> None:
        if self.chapter is None or not 0 <= index < len(self.chapter.pages):
            return
        page = self.chapter.pages[index]
        try:
            rgb = self.page_image(page)
        except (OSError, ValueError) as exc:
            self.view.clear_page()
            self.update_counts(None)
            self.update_text_list(None)
            self.page_info.setText(f"{page.filename}: {exc}")
            return
        self.view.show_page(to_pixmap(rgb), page.regions)
        self.update_counts(page)
        self.update_visibility()
        self.update_text_list(page)
        self.limit_splitter()  # the new page may have another aspect ratio
        self.page_info.setText(f"Page {index + 1} / {len(self.chapter.pages)}\n"
                               f"{page.filename}  ({page.width}x{page.height})")

    def page_image(self, page: Page):
        """Pixels to show: the typeset or the cleaned page when asked for and
        there is one, else the original (always decoded: it gives the page
        size). The corners marking a hidden text follow (`PageCanvas.marks`)."""
        rgb = page.load_image()
        self.view.marks = {}
        if self.typeset_box.isChecked():
            typeset = self.typeset_image(page)
            if typeset is not None:
                return typeset
        cleaned = page.load_cleaned(rgb) if self.cleaned_box.isChecked() else None
        return cleaned if cleaned is not None else rgb

    def typeset_image(self, page: Page) -> np.ndarray | None:
        """The page with its translations, None if it can't be drawn (logged)."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            from komapress.pipeline.typeset import load_typesetter, preview  # see [Typeset pages]
            if self.typesetter is None:
                self.typesetter = load_typesetter()
            pixels, boxes, self.drawn_sizes, warnings = preview(self.typesetter, page)
        except Exception as exc:  # no sazba, no font, ...
            log.error("%s: could not be typeset -- %s", page.filename, exc)
            return None
        finally:
            QApplication.restoreOverrideCursor()
        if (page, warnings) != self.shown_warnings:  # not again after each edit
            self.shown_warnings = (page, warnings)
            for warning in warnings:
                log.warning("%s: %s", page.filename, warning)
        self.view.marks = {region: QRectF(QPointF(x1, y1), QPointF(x2, y2))
                           for region, (x1, y1, x2, y2) in boxes.items()}
        return pixels

    def refresh_image(self) -> None:
        """Show the current page's typeset / cleaned / original image, keeping
        the zoom."""
        page = self.current_page
        if page is not None:
            try:
                self.view.set_image(to_pixmap(self.page_image(page)))
            except (OSError, ValueError) as exc:
                log.error("%s: %s", page.filename, exc)

    def step(self, delta: int) -> None:
        row = self.page_list.currentRow() + delta
        if 0 <= row < self.page_list.count():
            self.page_list.setCurrentRow(row)

    def go_to(self, row: int) -> None:
        """Page `row`; negative counts from the end (-1 = last page)."""
        count = self.page_list.count()
        if count:
            self.page_list.setCurrentRow(row % count)

    def update_nav_buttons(self) -> None:
        row, count = self.page_list.currentRow(), self.page_list.count()
        for name in ("first", "previous"):
            self.nav_buttons[name].setEnabled(row > 0)
        for name in ("next", "last"):
            self.nav_buttons[name].setEnabled(0 <= row < count - 1)

    def update_visibility(self) -> None:
        if not self.kind_boxes[EDIT_KIND].isChecked():
            self.brush_button.setChecked(False)  # it paints the masks: not while they are hidden
        self.view.set_visible({kind: box.isChecked() for kind, box in self.kind_boxes.items()})

    def update_counts(self, page: Page | None) -> None:
        """Counts of the displayed page in the kind checkboxes."""
        for kind, box in self.kind_boxes.items():
            box.setText(f"{kind} ({len(page.of_kind(kind))})" if page else kind)

    # Editing ------------------------------------------------------------------

    def page_edited(self, page: Page, select: Region | None) -> None:
        """Redraw `page` after an edit (called by the undo commands)."""
        if self.chapter is None:
            return
        index = self.chapter.pages.index(page)
        if index != self.page_list.currentRow():
            self.page_list.setCurrentRow(index)  # undo / redo of an edit on another page
        elif self.typeset_box.isChecked():
            self.refresh_image()
        self.view.set_regions(page.regions, select=select)
        self.update_counts(page)
        self.update_visibility()
        self.update_text_list(page)

    def _push(self, command: EditCommand) -> None:
        if not self.busy:
            self.undo_stack.push(command)  # runs command.redo()

    def on_box_drawn(self, box: QRectF) -> None:
        page = self.current_page
        if page is None:
            return
        self.kind_boxes[EDIT_KIND].setChecked(True)  # a new box must not be hidden
        region = TextRegion.drawn(Box.from_rect(box.left(), box.top(), box.right(), box.bottom()))
        self._push(AddText(self.page_edited, page, region))

    def _change_box(self, region: TextRegion, action: str, box: Box) -> None:
        self._push(ChangeRegion(self.page_edited, self.current_page, region, f"{action} {region.kind}", box))

    def on_region_moved(self, region: TextRegion, dx: float, dy: float) -> None:
        self._change_box(region, "move", region.box.translated(dx, dy))

    def on_region_resized(self, region: TextRegion, rect: QRectF) -> None:
        box = Box.from_rect(rect.left(), rect.top(), rect.right(), rect.bottom(), region.box.angle)
        self._change_box(region, "resize", box)

    def on_region_rotated(self, region: TextRegion, angle: float) -> None:
        self._change_box(region, "rotate", region.box.rotated(angle))

    def on_mask_painted(self, region: TextRegion, polygons: list, erased: bool) -> None:
        page = self.current_page
        if not polygons:  # nothing left: keep the mask (deleting is another edit)
            log.warning("The brush cannot erase a whole mask: delete the text box instead")
            self.page_edited(page, region)
            return
        self._change_mask(region, "erase mask" if erased else "paint mask", polygons, added=not erased)

    def _change_mask(self, region: TextRegion, action: str, polygons: list, added: bool) -> None:
        """New mask; when something was added to it, the box grows to hold it."""
        box = region.box.extended(np.concatenate(polygons)) if added else region.box
        self._push(ChangeMask(self.page_edited, self.current_page, region, action, polygons, box))

    def on_brush_toggled(self, on: bool) -> None:
        if on:
            self.kind_boxes[EDIT_KIND].setChecked(True)  # see update_visibility
        self.view.set_brush(on)
        self.update_help()

    def update_help(self) -> None:
        """Mouse actions of the current tool (boxes or brush), one per line."""
        rows = BRUSH_HELP if self.brush_button.isChecked() else BOX_HELP
        self.help.setText("<table cellspacing=0 cellpadding=1>" + "".join(
            f"<tr><td><b>{html.escape(action)}</b></td><td style='padding-left:8px'>{html.escape(how)}</td></tr>"
            for action, how in rows) + "</table>")

    def scale_brush(self, factor: float) -> None:
        if not self.brush_size.isEnabled():  # a step is running
            return
        size = self.brush_size.value()
        new = round(size * factor)
        self.brush_size.setValue(new if new != size else size + (1 if factor > 1 else -1))

    def on_selection_changed(self, region: Region | None) -> None:
        self.update_buttons()
        row = self.text_rows.index(region) if region in self.text_rows else -1
        self.text_list.blockSignals(True)  # not a click: don't select back
        self.text_list.setCurrentRow(row)
        self.text_list.blockSignals(False)

    # Texts --------------------------------------------------------------------

    def update_text_list(self, page: Page | None) -> None:
        """One row per text box of the page (see text_list.py)."""
        self.text_rows = list(page.texts) if page else []
        self.text_list.blockSignals(True)
        self.text_list.set_texts(self.text_rows)
        selected = self.view.selected
        self.text_list.setCurrentRow(self.text_rows.index(selected) if selected in self.text_rows else -1)
        self.text_list.blockSignals(False)

    def on_text_rows_moved(self, _parent: QModelIndex, start: int, _end: int,
                           _destination: QModelIndex, row: int) -> None:
        """A row was dropped before `row` (indices before the move)."""
        page = self.current_page
        index = row if row < start else row - 1
        if page is None or self.busy or index == start:
            return
        command = MoveText(self.page_edited, page, self.text_rows[start], index)
        QTimer.singleShot(0, lambda: self._push(command))  # not during Qt's drop: rebuilds the list

    def on_text_row_chosen(self, row: int) -> None:
        if 0 <= row < len(self.text_rows):
            self.view.select(self.text_rows[row])

    def on_text_list_menu(self, pos: QPoint) -> None:
        item = self.text_list.itemAt(pos)
        if item is not None and not self.busy:
            region = self.text_rows[self.text_list.row(item)]
            self.view.select(region)
            self.show_text_menu(region, self.text_list.viewport().mapToGlobal(pos))

    def show_text_menu(self, region: TextRegion, pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.addAction("Read as vertical columns", lambda: self.start_reading(region, vertical=True))
        menu.addAction("Read as horizontal lines", lambda: self.start_reading(region, vertical=False))
        menu.addSeparator()
        for label, pixels in (("Grow mask by 1 px", 1), ("Shrink mask by 1 px", -1)):
            # A button, not an action: clicking it leaves the menu open, to repeat it
            action = QWidgetAction(menu)
            button = QPushButton(label)
            button.setFlat(True)
            button.setStyleSheet(MENU_BUTTON_STYLE)
            button.clicked.connect(lambda _checked, px=pixels: self.grow_mask(region, px))
            action.setDefaultWidget(button)
            menu.addAction(action)
        menu.popup(pos)

    def grow_mask(self, region: TextRegion, pixels: int) -> None:
        """Move the outline of a text's mask outwards (inwards: negative)."""
        page = self.current_page
        if self.busy or page is None or region not in page.texts:
            return
        polygons = brush.grow(region.polygons, pixels, (page.height, page.width))
        if not polygons:
            log.warning("The mask is too thin to shrink further")
            return
        self.kind_boxes[EDIT_KIND].setChecked(True)  # to see what it does
        self._change_mask(region, "grow mask" if pixels > 0 else "shrink mask", polygons, added=pixels > 0)

    def automatic_size(self, page: Page, region: TextRegion) -> int:
        """Where to start from to choose the size of a text: the one it has on
        the typeset page, else the reference size."""
        if self.typeset_box.isChecked() and region in self.drawn_sizes:
            return self.drawn_sizes[region]
        try:
            return Sizes.on(page).reference
        except ValueError:  # wrong FONT_SIZES: said when typesetting
            return Sizes.recommended(page).reference

    def on_text_edit(self, row: int, part: str) -> None:
        """Edit a text, or its translation, from its row."""
        page = self.current_page
        if page is None or self.busy or not 0 <= row < len(self.text_rows):
            return
        region = self.text_rows[row]
        if part == TRANSLATION:
            answer = ask_translation(self, "Edit translation", f"Translation {row + 1}:", region.translation or "",
                                     region.font, region.size, list(config.FONTS), self.automatic_size(page, region))
            if answer is not None:
                translation, font, size = answer
                new = (translation or None, font, size)
                if new != (region.translation, region.font, region.size):
                    self._push(EditTranslation(self.page_edited, page, region, *new))
            return
        text = ask_text(self, "Edit text", f"Text {row + 1}:", region.text or "")
        if text is not None:
            self._push(EditText(self.page_edited, page, region, text))

    def delete_selected(self) -> None:
        region = self.view.selected
        if region is not None:
            self._push(DeleteText(self.page_edited, self.current_page, region))

    def merge_selected(self) -> None:
        regions = self.view.selection
        if len(regions) >= 2:
            self._push(MergeTexts(self.page_edited, self.current_page, regions))

    def undo(self) -> None:
        if not self.busy:
            self.undo_stack.undo()

    def redo(self) -> None:
        if not self.busy:
            self.undo_stack.redo()

    # Steps (detection, OCR, order, translation) ----------------------------------------------------

    @property
    def busy(self) -> bool:
        return self.worker is not None

    def update_buttons(self, *_: object) -> None:
        has_pages = bool(self.chapter and self.chapter.pages)
        idle = not self.busy
        self.open_button.setEnabled(idle)
        self.open_json_button.setEnabled(idle)
        self.detect_button.setEnabled(has_pages and idle)
        self.ocr_button.setEnabled(has_pages and idle)
        self.order_button.setEnabled(has_pages and idle)
        self.translate_button.setEnabled(has_pages and idle)
        self.clean_button.setEnabled(has_pages and idle)
        self.psd_button.setEnabled(has_pages and idle)
        self.scope_box.setEnabled(has_pages and idle)
        self.save_button.setEnabled(self.chapter is not None and idle)
        self.export_button.setEnabled(self.chapter is not None and idle)
        self.import_button.setEnabled(self.chapter is not None and idle)
        self.undo_button.setEnabled(idle and self.undo_stack.canUndo())
        self.redo_button.setEnabled(idle and self.undo_stack.canRedo())
        self.delete_button.setEnabled(idle and self.view.selected is not None)
        self.merge_button.setEnabled(idle and len(self.view.selection) >= 2)
        self.brush_button.setEnabled(idle)
        self.brush_size.setEnabled(idle)
        self.text_list.setDragEnabled(idle)
        self.view.set_editable(idle)

    def _model_loader(self, name: str, load: Callable[[], Any]) -> Callable[[], Any]:
        """Called in the worker thread: loads the step's model once."""
        def get() -> Any:
            if name not in self.models:
                log.info("Loading the %s model...", name)
                self.models[name] = load()
            return self.models[name]
        return get

    def _targets(self) -> list[tuple[int, Page]]:
        pages = self.chapter.pages if self.chapter else []
        if self.scope_box.currentText() == "Current page":
            row = self.page_list.currentRow()
            return [(row, pages[row])] if 0 <= row < len(pages) else []
        return list(enumerate(pages))

    def start_detection(self) -> None:
        # A detection run replaces the region list of each page
        snapshot = lambda pages: [(p, p, attr, getattr(p, attr)) for p in pages for attr in ("layout", "texts")]
        self._start_step("detection", load_detector, detect_pages, snapshot)

    def start_ocr(self) -> None:
        # An OCR run replaces the text (its confidence, its translation) of each text box
        snapshot = lambda pages: [(p, e, attr, getattr(e, attr)) for p in pages for e in p.texts
                                  for attr in ("text", "text_conf", "translation")]
        self._start_step("OCR", load_ocr, ocr_pages, snapshot)

    def start_reading(self, region: TextRegion, vertical: bool) -> None:
        """Read one text alone by groups of lines, with the OCR step's model."""
        page = self.current_page
        if self.busy or page is None or region not in page.texts:
            return

        def job(ocr: Any, pages: Any, on_page_done: Callable[[int], None], _should_stop: Any) -> None:
            try:
                read_text(ocr, page, region, vertical)
            except Exception as exc:  # unreadable image, model failure
                log.error("Could not read the text: %s", exc)
            on_page_done(0)

        snapshot = lambda _pages: [(page, region, attr, getattr(region, attr))
                                   for attr in ("text", "text_conf", "translation")]
        self.reading = region
        self._start_step("reading", load_ocr, job, snapshot, model="OCR",
                         targets=[(self.page_list.currentRow(), page)])

    def start_order(self) -> None:
        # An order run replaces the text list of each page
        snapshot = lambda pages: [(p, p, "texts", p.texts) for p in pages]
        self._start_step("order", None, order_pages, snapshot)

    def start_translation(self) -> None:
        # A translation run replaces the translation of each text
        snapshot = lambda pages: [(p, e, "translation", e.translation) for p in pages for e in p.texts]
        self._start_step("translation", load_translator, translate_pages, snapshot)

    def start_clean(self) -> None:
        # A cleaning run replaces the cleaned image of each page
        snapshot = lambda pages: [(p, p, "cleaned", p.cleaned) for p in pages]
        self._start_step("cleaning", load_inpainter, clean_pages, snapshot)

    def start_psd_export(self) -> None:
        targets = self._targets()
        existing = [page for _, page in targets if page.psd_path.exists()]
        if existing:
            answer = self.ask_replace(existing)
            if answer is None:
                return
            if not answer:
                targets = [(i, page) for i, page in targets if page not in existing]
                if not targets:
                    log.info("Nothing to export: every page already has its PSD")
                    return

        def load() -> Any:
            from komapress.pipeline.typeset import load_typesetter  # see [Typeset pages]
            return load_typesetter()

        def job(*args: Any) -> None:
            from komapress.pipeline.typeset import typeset_pages
            typeset_pages(*args)

        self._start_step("PSD export", load, job, lambda _pages: [], targets=targets)

    def ask_replace(self, pages: list[Page]) -> bool | None:
        """Whether to replace the PSDs of `pages` (False: leave them out of the
        export, None: cancel)."""
        box = QMessageBox(QMessageBox.Icon.Warning, "Export PSD",
                          f"{len(pages)} page(s) already have a PSD in {pages[0].psd_path.parent}.\n"
                          "Replacing them loses any change made to them in Photoshop.", parent=self)
        replace = box.addButton("Replace", QMessageBox.ButtonRole.DestructiveRole)
        keep = box.addButton("Keep them", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(keep)
        box.exec()
        return {replace: True, keep: False}.get(box.clickedButton())

    def _start_step(
        self,
        name: str,
        load: Callable[[], Any] | None,
        job: Job,
        snapshot: Callable[[list[Page]], list[tuple[Page, object, str, Any]]],
        model: str | None = None,
        targets: list[tuple[int, Page]] | None = None,
    ) -> None:
        """Run `job` on the targeted pages in the background (`load`: its
        model, None if it needs none). `snapshot` lists the values the run may
        change, so that the run can be undone. `model`: the step whose model
        it shares; `targets`: other pages than the chosen scope."""
        if targets is None:
            targets = self._targets()
        if self.busy or not targets:
            return
        self.before_run = snapshot([page for _, page in targets])
        self.n_done = 0
        self.progress.setRange(0, len(targets))
        self.progress.setValue(0)
        self.cancel_button.setEnabled(True)
        self.progress_row.show()

        loader = self._model_loader(model or name, load) if load is not None else lambda: None
        self.worker = PageWorker(name, loader, job, targets)
        self.worker.page_done.connect(self.on_page_done)
        self.worker.finished.connect(self.on_step_finished)
        self.update_buttons()
        log.info("%s: %d page(s)...", name[0].upper() + name[1:], len(targets))  # "OCR", "Detection", "Order", "Translation", "Cleaning"
        self.worker.start()

    def on_page_done(self, index: int) -> None:
        self.n_done += 1
        self.progress.setValue(self.n_done)
        if self.reading is not None:
            self.pages_changed([self.chapter.pages[index]])  # keeps the zoom
        elif index == self.page_list.currentRow():
            self.show_page(index)  # redraw with the new regions / texts

    def cancel_task(self) -> None:
        if self.worker is not None:
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            log.info("Canceling after the current page...")

    def on_step_finished(self) -> None:
        if self.worker is None:  # already handled by closeEvent
            return
        name = self.worker.name
        self.worker.deleteLater()
        self.worker = None
        self.progress_row.hide()
        self.update_buttons()
        # Record what the run changed (finished pages only) as one undo step.
        # Not saved: the chapter is marked unsaved like after an edit.
        changes: list[Change] = [
            (page, obj, attr, old, getattr(obj, attr))
            for page, obj, attr, old in self.before_run
            if getattr(obj, attr) != old  # lists of regions compare by identity
        ]
        self.before_run = []
        if changes:
            n_pages = len({page for page, *_ in changes})
            self.undo_stack.push(StepRun(self.pages_changed, f"{name} ({n_pages} page(s))", changes))
            log.info("%s changed %d page(s): not saved yet, Ctrl+Z undoes the whole run",
                     name[0].upper() + name[1:], n_pages)
        region, self.reading = self.reading, None
        if region is not None and self.current_page is not None and region in self.current_page.texts:
            self.view.select(region)  # deselected while it ran

    def pages_changed(self, pages: list[Page]) -> None:
        """Redraw after undo / redo of a run (stays on the current page)."""
        page = self.current_page
        if page in pages:
            self.view.set_regions(page.regions)
            self.update_counts(page)
            self.update_visibility()
            self.update_text_list(page)
            if self.cleaned_box.isChecked() or self.typeset_box.isChecked():
                self.refresh_image()  # e.g. a cleaning run undone / redone

    # Logs ---------------------------------------------------------------------

    def append_log(self, level: int, line: str) -> None:
        color = LOG_COLORS.get(level)
        if color:
            self.console.appendHtml(  # pre: keep spaces as typed, like plain lines
                f'<span style="color:{color}; white-space:pre-wrap">{html.escape(line)}</span>')
        else:
            self.console.appendPlainText(line)

    # Layout -------------------------------------------------------------------

    def limit_splitter(self, _pos: int = 0, handle: int = 0) -> None:
        """Keep the canvas at least as wide as the fitted page at full height
        (`PageCanvas.width_for_full_height`). The side panels give way, down
        to their minimum width: the one next to the dragged separator first
        (handle 1 = left, 2 = right), the console first otherwise.
        Only the separators are limited, never the window size."""
        needed = self.view.width_for_full_height()
        if needed is None:
            return
        left, middle, right = self.splitter.sizes()
        deficit = needed - middle
        if deficit <= 0:
            return
        sizes = {"left": left, "right": right}
        minimum = {"left": LEFT_MIN_WIDTH, "right": RIGHT_MIN_WIDTH}
        for side in (("left", "right") if handle == 1 else ("right", "left")):
            give = max(0, min(deficit, sizes[side] - minimum[side]))
            sizes[side] -= give
            middle += give
            deficit -= give
        if (sizes["left"], sizes["right"]) != (left, right):
            self.splitter.setSizes([sizes["left"], middle, sizes["right"]])

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.limit_splitter()  # a taller window needs a wider page view

    def closeEvent(self, event) -> None:
        if self.worker is not None:  # stop after the current page / batch
            self.worker.requestInterruption()
            self.worker.wait()
            self.on_step_finished()  # records what it did: offered to save below
        if not self.maybe_save():
            event.ignore()
            return
        log.removeHandler(self.log_handler)
        super().closeEvent(event)


def run_gui() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    # Minimum size when un-maximized / resized, capped to the screen (high
    # display scaling can leave less than MIN_WINDOW_SIZE logical pixels)
    screen = app.primaryScreen().availableGeometry()
    window.setMinimumSize(min(MIN_WINDOW_SIZE[0], screen.width()), min(MIN_WINDOW_SIZE[1], screen.height()))
    window.showMaximized()  # fills the screen's available area (taskbar excluded)
    return app.exec()
