"""Page viewer widget: one page with its detections drawn over it (used by the
GUI's middle panel).

Mouse wheel zooms (around the cursor), drag pans. Hovering a region highlights
it and shows its confidence (the color gives its kind).

[Qt scene]
One QGraphicsScene in image pixels (= JSON coordinates): the page pixmap at
the bottom, one polygon item per element above it, one hover label on top.
Items are grouped by kind so that a checkbox shows / hides a whole kind in
one call.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsItem, QGraphicsPixmapItem, QGraphicsPolygonItem, QGraphicsScene, QGraphicsView,
)

from komapress.chapter import Element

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
FIT_MARGIN = 16          # screen pixels around a fitted page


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

    def clear_page(self) -> None:
        """Empty view (no chapter, or the page could not be decoded)."""
        scene = self.scene()
        self.hovered = None
        if self.hover_label.scene() is scene:
            scene.removeItem(self.hover_label)  # kept across pages (clear() would delete it)
        scene.clear()
        scene.setSceneRect(QRectF())
        self.layers, self.elements = {}, {}

    def show_page(self, pixmap: QPixmap, elements: list[Element]) -> None:
        self.clear_page()
        scene = self.scene()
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
