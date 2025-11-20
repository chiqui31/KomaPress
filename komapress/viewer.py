"""Read-only chapter viewer: pages with their detections drawn over them, loaded
from a JSON file (the chapter's one, with annotations from the detection step).

Mouse wheel zooms (around the cursor), drag pans, F fits the page,
Left / Right (or Page Up / Page Down) change page. Hovering a region
highlights it and shows its confidence (the color gives its kind).

[Qt scene]
One QGraphicsScene in image pixels (= JSON coordinates): the page pixmap at
the bottom, one polygon item per element above it, one hover label on top.
Items are grouped by kind so that a checkbox shows / hides a whole kind in
one call.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor, QFont, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QShortcut,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QGraphicsItem, QGraphicsPixmapItem, QGraphicsPolygonItem,
    QGraphicsScene, QGraphicsView, QListWidget, QMainWindow, QSplitter,
)

from komapress.chapter import Chapter, Element

KINDS = ("panel", "bubble", "sfx", "text")  # drawing order: smallest on top
COLORS = {
    "panel": QColor(40, 120, 255),
    "bubble": QColor(0, 190, 120),
    "sfx": QColor(230, 150, 0),
    "text": QColor(235, 50, 50),
}
FILL_ALPHA = 40          # 0-255, polygon fill opacity
LINE_WIDTH = 2           # outline width in screen pixels
HOVER_LINE_WIDTH = 4     # outline width of the region under the mouse
HOVER_FONT_SIZE = 10     # points, confidence label of the hovered region
ZOOM_STEP = 1.25
MIN_ZOOM, MAX_ZOOM = 0.05, 20.0
MIN_WINDOW_SIZE = (1024, 640)  # logical pixels
FIT_MARGIN = 16                # screen pixels around a fitted page
LIST_MIN_WIDTH = 120           # page list never narrower than this


def to_pixmap(rgb: np.ndarray) -> QPixmap:
    """(H, W, 3) RGB uint8 -> QPixmap (`fromImage` copies the pixels, so the
    array can be dropped right after)."""
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image)


# ------------------------------------------------------------------------------
# Hover label
# ------------------------------------------------------------------------------

class OutlinedText(QGraphicsItem):
    """Bold text with a white outline, readable on any background. Constant
    size on screen; drawn just above its position (baseline at y = 0)."""

    def __init__(self) -> None:
        super().__init__()
        self.path = QPainterPath()
        self.color = QColor(0, 0, 0)
        self.font = QFont()
        self.font.setPointSize(HOVER_FONT_SIZE)
        self.font.setBold(True)
        self.outline = QPen(QColor(255, 255, 255), 4)
        self.outline.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.setZValue(1)  # above every polygon

    def set_text(self, text: str, color: QColor) -> None:
        self.prepareGeometryChange()
        self.path = QPainterPath()
        self.path.addText(0, -4, self.font, text)
        self.color = color

    def boundingRect(self) -> QRectF:
        return self.path.boundingRect().adjusted(-3, -3, 3, 3)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.strokePath(self.path, self.outline)  # outline first, text on top
        painter.fillPath(self.path, self.color)


# ------------------------------------------------------------------------------
# Page view (zoom / pan / overlay)
# ------------------------------------------------------------------------------

class PageView(QGraphicsView):
    def __init__(self) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor(45, 45, 48))
        self.layers: dict[str, list[QGraphicsPolygonItem]] = {}
        self.elements: dict[QGraphicsPolygonItem, Element] = {}
        self.hovered: QGraphicsPolygonItem | None = None
        self.hover_label = OutlinedText()
        self.fitted = True  # follow window resizes until the user zooms

    def show_page(self, pixmap: QPixmap, elements: list[Element]) -> None:
        scene = self.scene()
        self.hovered = None
        if self.hover_label.scene() is scene:
            scene.removeItem(self.hover_label)  # kept across pages (clear() would delete it)
        scene.clear()
        page = QGraphicsPixmapItem(pixmap)
        page.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        scene.addItem(page)
        scene.setSceneRect(page.boundingRect())

        self.layers = {kind: [] for kind in KINDS}
        self.elements = {}
        for kind in KINDS:
            for e in elements:
                if e.kind == kind:
                    self.layers[kind].append(self._add_element(e))
        self.hover_label.hide()
        scene.addItem(self.hover_label)
        self.fit()

    def _add_element(self, e: Element) -> QGraphicsPolygonItem:
        color = COLORS.get(e.kind, QColor(200, 200, 200))
        item = QGraphicsPolygonItem(QPolygonF([QPointF(float(x), float(y)) for x, y in e.polygon]))
        item.setPen(self._pen(color, LINE_WIDTH))
        fill = QColor(color)
        fill.setAlpha(FILL_ALPHA)
        item.setBrush(fill)
        self.scene().addItem(item)
        self.elements[item] = e
        return item

    @staticmethod
    def _pen(color: QColor, width: float) -> QPen:
        pen = QPen(color, width)
        pen.setCosmetic(True)  # width in screen pixels, whatever the zoom
        return pen

    def set_visible(self, kinds: dict[str, bool]) -> None:
        for kind, items in self.layers.items():
            for item in items:
                item.setVisible(kinds.get(kind, True))
        if self.hovered is not None and not self.hovered.isVisible():
            self._set_hovered(None)

    # Hover --------------------------------------------------------------------

    def _set_hovered(self, item: QGraphicsPolygonItem | None) -> None:
        """Thicker outline + confidence label on the region under the mouse."""
        if item is self.hovered:
            return
        if self.hovered is not None:
            self.hovered.setPen(self._pen(self.hovered.pen().color(), LINE_WIDTH))
        self.hovered = item
        if item is None:
            self.hover_label.hide()
            return
        e = self.elements[item]
        color = item.pen().color()
        item.setPen(self._pen(color, HOVER_LINE_WIDTH))
        self.hover_label.set_text(f"{e.conf:.2f}", color)
        self.hover_label.setPos(e.bbox[0], e.bbox[1])
        self.hover_label.show()

    def mouseMoveEvent(self, event) -> None:
        super().mouseMoveEvent(event)
        if event.buttons():
            return  # panning
        pos = self.mapToScene(event.position().toPoint())
        hits = [it for it in self.scene().items(pos) if it in self.elements and it.isVisible()]
        # Smallest region wins (a text inside a bubble inside a panel -> the text)
        area = lambda it: it.boundingRect().width() * it.boundingRect().height()
        self._set_hovered(min(hits, key=area, default=None))

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._set_hovered(None)

    # Zoom ---------------------------------------------------------------------

    def fit(self) -> None:
        """Whole page in the view, FIT_MARGIN pixels of padding around it."""
        rect = self.scene().sceneRect()
        if rect.isEmpty():
            return
        vp = self.viewport()
        s = min((vp.width() - 2 * FIT_MARGIN) / rect.width(),
                (vp.height() - 2 * FIT_MARGIN) / rect.height())
        if s > 0:
            self.resetTransform()
            self.scale(s, s)
            self.centerOn(rect.center())
        self.fitted = True

    def width_for_full_height(self) -> int | None:
        """Widget width at which the fitted page uses the full height (page
        aspect ratio + padding). Zoom and scroll bars are ignored, so zooming
        never changes it. None when no page is shown."""
        rect = self.scene().sceneRect()
        if rect.isEmpty():
            return None
        frame = 2 * self.frameWidth()
        page_h = self.height() - frame - 2 * FIT_MARGIN
        return math.ceil(rect.width() * page_h / rect.height()) + 2 * FIT_MARGIN + frame

    def wheelEvent(self, event) -> None:
        factor = ZOOM_STEP if event.angleDelta().y() > 0 else 1 / ZOOM_STEP
        zoom = self.transform().m11() * factor
        if MIN_ZOOM <= zoom <= MAX_ZOOM:
            self.scale(factor, factor)
            self.fitted = False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.fitted:
            self.fit()

    @property
    def zoom(self) -> float:
        return self.transform().m11()


# ------------------------------------------------------------------------------
# Main window
# ------------------------------------------------------------------------------

class Viewer(QMainWindow):
    def __init__(self, chapter: Chapter) -> None:
        super().__init__()
        self.chapter = chapter
        self.setWindowTitle(f"KomaPress - {chapter.name}")

        self.view = PageView()
        self.page_list = QListWidget()
        for page in chapter.pages:
            self.page_list.addItem(f"{page.filename}  ({len(page.elements)})")
        self.page_list.currentRowChanged.connect(self.show_page)

        # Separator limits: see `limit_splitter`
        self.page_list.setMinimumWidth(LIST_MIN_WIDTH)
        self.splitter = QSplitter()
        self.splitter.addWidget(self.page_list)
        self.splitter.addWidget(self.view)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([220, 1100])
        self.splitter.splitterMoved.connect(self.limit_splitter)
        self.setCentralWidget(self.splitter)

        # Toolbar: one checkbox per kind (with chapter totals), fit
        toolbar = self.addToolBar("View")
        toolbar.setMovable(False)
        self.kind_boxes: dict[str, QCheckBox] = {}
        for kind in KINDS:
            total = sum(len(p.of_kind(kind)) for p in chapter.pages)
            box = QCheckBox(f"{kind} ({total})")
            box.setChecked(True)
            box.toggled.connect(self.update_visibility)
            toolbar.addWidget(box)
            self.kind_boxes[kind] = box
        toolbar.addSeparator()
        fit = toolbar.addAction("Fit page (F)", self.view.fit)
        fit.setToolTip("Reset the zoom so the whole page fits the window")

        for key, slot in (
            (Qt.Key.Key_Right, lambda: self.step(1)), (Qt.Key.Key_PageDown, lambda: self.step(1)),
            (Qt.Key.Key_Left, lambda: self.step(-1)), (Qt.Key.Key_PageUp, lambda: self.step(-1)),
            (Qt.Key.Key_F, self.view.fit),
        ):
            QShortcut(QKeySequence(key), self, slot)

        if chapter.pages:
            self.page_list.setCurrentRow(0)
        else:
            self.statusBar().showMessage("No page in this chapter.")

    def show_page(self, index: int) -> None:
        if not 0 <= index < len(self.chapter.pages):
            return
        page = self.chapter.pages[index]
        try:
            rgb = page.load_image()
        except (OSError, ValueError) as exc:
            self.view.scene().clear()
            self.statusBar().showMessage(f"{page.filename}: {exc}")
            return
        self.view.show_page(to_pixmap(rgb), page.elements)
        self.update_visibility()
        self.limit_splitter()  # the new page may have another aspect ratio
        counts = ", ".join(f"{len(page.of_kind(k))} {k}" for k in KINDS)
        self.statusBar().showMessage(
            f"{index + 1}/{len(self.chapter.pages)}   {page.filename}   "
            f"{page.width}x{page.height}   {counts}"
        )

    def step(self, delta: int) -> None:
        row = self.page_list.currentRow() + delta
        if 0 <= row < self.page_list.count():
            self.page_list.setCurrentRow(row)

    def limit_splitter(self, *_: object) -> None:
        """Keep the page view at least as wide as the fitted page at full
        height (`PageView.width_for_full_height`): the list gives way, down to
        LIST_MIN_WIDTH. Only the separator is limited, never the window size,
        so a narrow window still works (the page is then fitted smaller)."""
        needed = self.view.width_for_full_height()
        if needed is None:
            return
        list_w, view_w = self.splitter.sizes()
        if view_w >= needed:
            return
        total = list_w + view_w
        new_list = max(LIST_MIN_WIDTH, total - needed)
        if new_list != list_w:
            self.splitter.setSizes([new_list, total - new_list])

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.limit_splitter()  # a taller window needs a wider page view

    def update_visibility(self) -> None:
        self.view.set_visible({kind: box.isChecked() for kind, box in self.kind_boxes.items()})


def run_viewer(chapter: Chapter) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = Viewer(chapter)
    # Minimum size when un-maximized / resized, capped to the screen (high
    # display scaling can leave less than MIN_WINDOW_SIZE logical pixels)
    screen = app.primaryScreen().availableGeometry()
    window.setMinimumSize(min(MIN_WINDOW_SIZE[0], screen.width()), min(MIN_WINDOW_SIZE[1], screen.height()))
    window.showMaximized()  # fills the screen's available area (taskbar excluded)
    return app.exec()


def main() -> None:
    parser = argparse.ArgumentParser(description="View a chapter's detections.")
    parser.add_argument("json", type=Path, help="chapter JSON written by main.py")
    args = parser.parse_args()
    sys.exit(run_viewer(Chapter.load_json(args.json)))


if __name__ == "__main__":
    main()
