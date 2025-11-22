"""KomaPress main window: chapter controls on the left, the page in the middle,
logs on the right.

[Layout]
    left     Open chapter / Detect (current page or all pages) / Save, page list,
             current page info
    middle   page view (`viewer.PageView`), below it: first / previous page,
             kind checkboxes + fit page, next / last page
    right    log console (records of the "komapress" logger), detection
             progress + Cancel (only while detecting)

[Detection]
Runs in a background thread (`DetectionWorker`), one page at a time, so the
window stays responsive: pages can be browsed while it runs and Cancel stops
before the next page. The model is loaded on the first detection. Results
are saved to output/<chapter>.json when the run ends (also when cancelled).
"""

from __future__ import annotations

import argparse
import html
import logging
import sys
from pathlib import Path
from typing import Callable, Sequence

from PySide6.QtCore import QObject, QSize, Qt, QThread, Signal
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QListWidget,
    QMainWindow, QPlainTextEdit, QProgressBar, QPushButton, QSplitter, QStyle,
    QToolButton, QVBoxLayout, QWidget,
)

from komapress import config
from komapress.chapter import Chapter, Page
from komapress.detection import detect_pages, load_detector
from komapress.detector import YoloSeg
from komapress.viewer import KINDS, PageView, to_pixmap

log = logging.getLogger("komapress")

MIN_WINDOW_SIZE = (1024, 640)  # logical pixels
LEFT_MIN_WIDTH = 180           # panels never narrower than this
RIGHT_MIN_WIDTH = 220
NAV_ICON_SIZE = 28             # page arrows below the image, pixels
PROGRESS_HEIGHT = 30           # detection progress bar below the logs, pixels
# Full-height band: the native Windows 11 style draws a thin line whatever the height
PROGRESS_STYLE = """
QProgressBar { border: 1px solid #9a9a9a; border-radius: 4px; background: #e8e8e8;
               text-align: center; font-weight: bold; }
QProgressBar::chunk { background: #3d8ee6; border-radius: 3px; }
"""
LOG_COLORS = {logging.WARNING: "#b36b00", logging.ERROR: "#c62828"}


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
# Background detection
# ------------------------------------------------------------------------------

class DetectionWorker(QThread):
    page_done = Signal(int)  # index of the page in the chapter

    def __init__(
        self,
        get_detector: Callable[[], YoloSeg],
        targets: Sequence[tuple[int, Page]],  # (index in chapter, page)
    ) -> None:
        super().__init__()
        self.get_detector = get_detector
        self.targets = list(targets)

    def run(self) -> None:
        try:
            detector = self.get_detector()
        except Exception as exc:  # missing / broken model file
            log.error("Could not load the model: %s", exc)
            return
        detect_pages(
            detector,
            [page for _, page in self.targets],
            on_page_done=lambda i: self.page_done.emit(self.targets[i][0]),
            should_stop=self.isInterruptionRequested,
        )


# ------------------------------------------------------------------------------
# Main window
# ------------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.chapter: Chapter | None = None
        self.detector: YoloSeg | None = None  # loaded on the first detection
        self.worker: DetectionWorker | None = None
        self.n_done = 0

        self.view = PageView()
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
            ("Ctrl+Q", self.close),  # StandardKey.Quit is empty on Windows
            (QKeySequence.StandardKey.Open, self.choose_chapter),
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

        self.scope_box = QComboBox()
        self.scope_box.addItems(["All pages", "Current page"])  # first item = default
        self.detect_button = QPushButton("Detect")
        self.detect_button.setToolTip("Detect panels, bubbles, texts and sfx "
                                      "(replaces the page's previous detections)")
        self.detect_button.clicked.connect(self.start_detection)

        self.save_button = QPushButton("Save")
        self.save_button.setToolTip("Write output/<chapter>.json (Ctrl+S)")
        self.save_button.clicked.connect(self.save_chapter)

        self.page_list = QListWidget()
        self.page_info = QLabel()  # current page: number, file name, size
        self.page_info.setWordWrap(True)
        self.page_list.currentRowChanged.connect(self.show_page)
        self.page_list.currentRowChanged.connect(lambda _row: self.update_nav_buttons())

        panel = QWidget()
        panel.setMinimumWidth(LEFT_MIN_WIDTH)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.open_button)
        layout.addSpacing(8)
        layout.addWidget(self.scope_box)
        layout.addWidget(self.detect_button)
        layout.addSpacing(8)
        layout.addWidget(self.save_button)
        layout.addSpacing(8)
        layout.addWidget(QLabel("Pages"))
        layout.addWidget(self.page_list, stretch=1)
        layout.addWidget(self.page_info)
        return panel

    def _build_right_panel(self) -> QWidget:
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
        self.cancel_button.clicked.connect(self.cancel_detection)
        self.progress_row = QWidget()  # shown only while detecting
        row = QHBoxLayout(self.progress_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.progress, stretch=1)  # takes the panel width, never more
        row.addWidget(self.cancel_button)
        self.progress_row.hide()

        panel = QWidget()
        panel.setMinimumWidth(RIGHT_MIN_WIDTH)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(QLabel("Logs"))
        layout.addWidget(self.console)
        layout.addWidget(self.progress_row)
        return panel

    def _build_middle_panel(self) -> QWidget:
        """Page view with its controls below it:
        |<  <   [x] panel [x] bubble [x] sfx [x] text   Fit page   >  >|"""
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
            box.setChecked(True)
            box.toggled.connect(self.update_visibility)
            self.kind_boxes[kind] = box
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
        controls.addWidget(fit)
        controls.addStretch(1)
        controls.addWidget(self.nav_buttons["next"])
        controls.addWidget(self.nav_buttons["last"])

        # No margin around the view: the panel width IS the view width, which
        # `limit_splitter` relies on
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.view, stretch=1)
        layout.addLayout(controls)
        return panel

    # Chapter ------------------------------------------------------------------

    def choose_chapter(self) -> None:
        if self.busy:
            return
        start = str(self.chapter.folder.parent) if self.chapter else str(config.ROOT_DIR)
        folder = QFileDialog.getExistingDirectory(self, "Open chapter folder", start)
        if folder:
            self.open_chapter(Path(folder))

    def open_chapter(self, folder: Path) -> None:
        """Load the images of `folder`, with the detections of its saved JSON
        if there is one."""
        try:
            chapter = Chapter(folder)
            json_path = self.json_path(chapter)
            if json_path.is_file():
                saved = Chapter.load_json(json_path)
                if saved.folder == chapter.folder:  # same name, other folder: ignore it
                    chapter = saved
                    log.info("Loaded detections from %s", json_path)
        except Exception as exc:
            log.error("Could not open %s: %s", folder, exc)
            return
        log.info("%s: %d page(s)", chapter.name, len(chapter.pages))
        self.set_chapter(chapter)

    def set_chapter(self, chapter: Chapter | None) -> None:
        self.chapter = chapter
        self.page_list.blockSignals(True)
        self.page_list.clear()
        for page in chapter.pages if chapter else []:
            self.page_list.addItem(page.filename)
        self.page_list.blockSignals(False)
        self.setWindowTitle(f"KomaPress - {chapter.name}" if chapter else "KomaPress")
        self.update_buttons()
        self.update_nav_buttons()
        if chapter and chapter.pages:
            self.page_list.setCurrentRow(0)
            self.show_page(0)
        else:
            self.view.clear_page()
            self.update_counts(None)
            self.page_info.setText("No page in this folder." if chapter else
                                   "Open a chapter folder to start (Ctrl+O).")

    @staticmethod
    def json_path(chapter: Chapter) -> Path:
        return config.OUTPUT_DIR / f"{chapter.name}.json"

    def save_chapter(self) -> None:
        if self.chapter is None or self.busy:
            return
        path = self.json_path(self.chapter)
        try:
            self.chapter.save_json(path)
        except OSError as exc:
            log.error("Could not save %s: %s", path, exc)
        else:
            log.info("Saved %s", path)

    # Pages --------------------------------------------------------------------

    def show_page(self, index: int) -> None:
        if self.chapter is None or not 0 <= index < len(self.chapter.pages):
            return
        page = self.chapter.pages[index]
        try:
            rgb = page.load_image()
        except (OSError, ValueError) as exc:
            self.view.clear_page()
            self.update_counts(None)
            self.page_info.setText(f"{page.filename}: {exc}")
            return
        self.view.show_page(to_pixmap(rgb), page.elements)
        self.update_counts(page)
        self.update_visibility()
        self.limit_splitter()  # the new page may have another aspect ratio
        self.page_info.setText(f"Page {index + 1} / {len(self.chapter.pages)}\n"
                               f"{page.filename}  ({page.width}x{page.height})")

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
        self.view.set_visible({kind: box.isChecked() for kind, box in self.kind_boxes.items()})

    def update_counts(self, page: Page | None) -> None:
        """Counts of the displayed page in the kind checkboxes."""
        for kind, box in self.kind_boxes.items():
            box.setText(f"{kind} ({len(page.of_kind(kind))})" if page else kind)

    # Detection ----------------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self.worker is not None

    def update_buttons(self) -> None:
        has_pages = bool(self.chapter and self.chapter.pages)
        self.open_button.setEnabled(not self.busy)
        self.detect_button.setEnabled(has_pages and not self.busy)
        self.scope_box.setEnabled(has_pages and not self.busy)
        self.save_button.setEnabled(self.chapter is not None and not self.busy)

    def _get_detector(self) -> YoloSeg:
        """Called in the worker thread: loads the model once."""
        if self.detector is None:
            log.info("Loading the detection model...")
            self.detector = load_detector()
        return self.detector

    def start_detection(self) -> None:
        if self.chapter is None or self.busy:
            return
        pages = self.chapter.pages
        if self.scope_box.currentText() == "Current page":
            row = self.page_list.currentRow()
            targets = [(row, pages[row])] if 0 <= row < len(pages) else []
        else:
            targets = list(enumerate(pages))
        if not targets:
            return

        self.n_done = 0
        self.progress.setRange(0, len(targets))
        self.progress.setValue(0)
        self.cancel_button.setEnabled(True)
        self.progress_row.show()

        self.worker = DetectionWorker(self._get_detector, targets)
        self.worker.page_done.connect(self.on_page_done)
        self.worker.finished.connect(self.on_detection_finished)
        self.update_buttons()
        log.info("Detecting %d page(s)...", len(targets))
        self.worker.start()

    def on_page_done(self, index: int) -> None:
        self.n_done += 1
        self.progress.setValue(self.n_done)
        if index == self.page_list.currentRow():
            self.show_page(index)  # redraw with the new detections

    def cancel_detection(self) -> None:
        if self.worker is not None:
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            log.info("Cancelling after the current page...")

    def on_detection_finished(self) -> None:
        self.worker.deleteLater()
        self.worker = None
        self.progress_row.hide()
        self.update_buttons()
        if self.n_done:
            self.save_chapter()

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
        """Keep the page view at least as wide as the fitted page at full
        height (`PageView.width_for_full_height`). The side panels give way,
        down to their minimum width: the one next to the dragged separator
        first (handle 1 = left, 2 = right), the console first otherwise.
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
        if self.worker is not None:  # finish the current page, then quit
            self.worker.requestInterruption()
            self.worker.wait()
        log.removeHandler(self.log_handler)
        super().closeEvent(event)


def run_gui(chapter: Chapter | None = None, folder: Path | None = None) -> int:
    """Open the window on an already loaded `chapter`, or on `folder`, or empty."""
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    if chapter is not None:
        window.set_chapter(chapter)
    elif folder is not None:
        window.open_chapter(folder)
    # Minimum size when un-maximized / resized, capped to the screen (high
    # display scaling can leave less than MIN_WINDOW_SIZE logical pixels)
    screen = app.primaryScreen().availableGeometry()
    window.setMinimumSize(min(MIN_WINDOW_SIZE[0], screen.width()), min(MIN_WINDOW_SIZE[1], screen.height()))
    window.showMaximized()  # fills the screen's available area (taskbar excluded)
    return app.exec()


def main() -> None:
    parser = argparse.ArgumentParser(description="KomaPress GUI.")
    parser.add_argument("chapter", type=Path, nargs="?", help="chapter folder to open")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")  # terminal copy of the logs
    sys.exit(run_gui(folder=args.chapter))


if __name__ == "__main__":
    main()
