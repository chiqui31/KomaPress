"""Page canvas: one page with its regions drawn over it, and box editing
(used by the GUI's middle panel).

[Mouse]
    wheel                         zoom around the cursor
    middle drag / Space + drag    pan
    click                         select the smallest editable region under the
                                  cursor (`editable_kinds`; elsewhere: deselect)
    drag                          draw a new box, over other regions too
                                  (panels cover most of the page)
    drag the selected region      move it
    drag a handle                 resize the selected region, along its own
                                  sides when it is rotated
    drag the round handle         rotate it around its center (+ Shift: 15° steps)
    Shift + click                 add a region to the selection, or take it out
                                  (`selection`: several texts to merge; drags
                                  and handles act on the first one only)
    right click                   select the region and ask for its menu
                                  (`menu_requested`)
    Escape                        deselect
In brush mode (`set_brush`), the selected region's mask is painted instead:
    drag / click                  add to its mask (round brush, `brush_radius`)
    right drag / Alt + drag       erase from it
    click with nothing selected,  select the region under the cursor
    or Ctrl + click
The brush is drawn as a circle under the cursor; the selected box is only
outlined then (it grows with the mask).
While its kind is hidden, the selected region (from the text list) is only
marked by four corners (around its box, or its place in `marks`) and can't be edited with the mouse.
Hovering a region highlights it and shows its confidence (the color gives its
kind), and for a read text its OCR confidence. A doubtful text (see
core/chapter.py) is drawn filled.

[Edits]
The canvas never changes the page data itself: it previews a drag and emits a
signal when the mouse is released (`box_drawn`, `region_moved`,
`region_resized`, `region_rotated`, `mask_painted`: a brush stroke previews
the new mask itself, see core/brush.py). The window applies the edit as an undoable command, then
calls `set_regions` to redraw.

[Qt scene]
One QGraphicsScene in image pixels (= JSON coordinates): the page pixmap at
the bottom, one path item per region above it, one hover label on top.
Every region is drawn as its mask (a subpath per part); a selected text
region also shows its box (thin outline + handles), which is what is edited
and OCR reads.
While a box is dragged, its item previews the box (an edit drops the mask).
Items are grouped by kind so that a checkbox shows / hides a whole kind in
one call. Selection handles are painted over the scene in screen pixels
(`drawForeground`), so they keep their size at any zoom.

[Rotation]
A text box (`TextRegion.box`) is drawn from its rectangle before rotation
(`Box.rect`, here a QRectF called `frame`) and its angle: `_rotation` maps the
frame to the page. Resizing moves the handle's sides in the frame, then puts
the new frame back so that the opposite side stays in place.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QTransform,
)
from PySide6.QtWidgets import (
    QApplication, QGraphicsItem, QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsRectItem,
    QGraphicsScene, QGraphicsView,
)

from komapress.core import brush
from komapress.core.chapter import Region, TextRegion

KINDS = ("panel", "bubble", "sfx", "text")  # drawing order: smallest on top
COLORS = {
    "panel": QColor(40, 120, 255),
    "bubble": QColor(0, 190, 120),
    "sfx": QColor(230, 150, 0),
    "text": QColor(235, 50, 50),
}
FILL_ALPHA = 40          # 0-255, polygon fill opacity
DOUBT_FILL_ALPHA = 120   # 0-255, fill opacity of a doubtful text
LINE_WIDTH = 2           # outline width in screen pixels
HOVER_LINE_WIDTH = 4     # outline width of the region under the mouse / selected
HOVER_FONT_SIZE = 10     # points, confidence label of the hovered region
ZOOM_STEP = 1.25
MIN_ZOOM, MAX_ZOOM = 0.05, 20.0
FIT_MARGIN = 16          # screen pixels around a fitted page
HANDLE_SIZE = 9          # selection handles, screen pixels
MIN_BOX_SIZE = 6         # smallest box that can be drawn / resized, screen pixels
ROTATE_HANDLE_GAP = 24   # rotation handle: distance above the top side, screen pixels
CORNER_SIZE = 12         # corners of a selected hidden box: length and distance
CORNER_GAP = 5           # from the box, screen pixels
ROTATE_SNAP = 15         # degrees, rotation steps with Shift
BRUSH_RADIUS = 12        # default brush radius, page pixels

# Resize handles: name -> (x, y) position on the box, 0 = left / top, 1 = right / bottom
HANDLES = {
    "tl": (0, 0), "t": (0.5, 0), "tr": (1, 0), "r": (1, 0.5),
    "br": (1, 1), "b": (0.5, 1), "bl": (0, 1), "l": (0, 0.5),
}
# Direction of each handle from the box center (degrees, clockwise from "right"),
# turned with the box to pick its cursor
HANDLE_DIRECTIONS = {"r": 0, "br": 45, "b": 90, "bl": 135, "l": 180, "tl": 225, "t": 270, "tr": 315}
RESIZE_CURSORS = (  # per 45° step, modulo 180°
    Qt.CursorShape.SizeHorCursor, Qt.CursorShape.SizeFDiagCursor,
    Qt.CursorShape.SizeVerCursor, Qt.CursorShape.SizeBDiagCursor,
)


def to_pixmap(rgb: np.ndarray) -> QPixmap:
    """(H, W, 3) RGB uint8 -> QPixmap (`fromImage` copies the pixels, so the
    array can be dropped right after)."""
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image)


def to_qpolygon(polygon: np.ndarray) -> QPolygonF:
    return QPolygonF([QPointF(float(x), float(y)) for x, y in polygon])


def to_path(polygons: list[QPolygonF]) -> QPainterPath:
    """Outline of a mask: one closed subpath per part."""
    path = QPainterPath()
    for polygon in polygons:
        path.addPolygon(polygon)
        path.closeSubpath()
    return path


def _frame(region: TextRegion) -> QRectF:
    x1, y1, x2, y2 = region.box.rect
    return QRectF(QPointF(x1, y1), QPointF(x2, y2))


def _rotation(frame: QRectF, angle: float) -> QTransform:
    """Frame -> page: rotation by `angle` degrees around the frame center."""
    c = frame.center()
    return QTransform().translate(c.x(), c.y()).rotate(angle).translate(-c.x(), -c.y())


def _box(frame: QRectF, angle: float) -> QPolygonF:
    """Corners of the rotated box, page pixels."""
    return _rotation(frame, angle).map(QPolygonF(frame))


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
# Canvas
# ------------------------------------------------------------------------------

@dataclass
class _Drag:
    """Mouse drag in progress (left button, or middle button for "pan")."""
    mode: str                         # "pan", "move", "resize", "rotate", "draw" or "paint"
    start: QPointF                    # scene position (view position for "pan")
    region: Region | None = None    # moved / resized / rotated region, or region
                                      # clicked when "draw" ends up being a simple click
    origin: QPainterPath | None = None  # its outline (mask) when the drag started
    handle: str = ""                  # resize handle name
    started: bool = False             # mouse went past the drag distance
    frame: QRectF | None = None       # its frame and angle now (preview; see
    angle: float = 0.0                # [Rotation]), updated while dragging
    stroke: list | None = None        # "paint": brush positions (page pixels)...
    erase: bool = False               # ...erasing them from the mask
    polygons: list | None = None      # ...and the mask they give


class PageCanvas(QGraphicsView):
    selection_changed = Signal(object)        # Region | None
    box_drawn = Signal(QRectF)                # new box, page pixels
    region_moved = Signal(object, float, float)   # region, dx, dy
    region_resized = Signal(object, QRectF)       # region, new frame (angle unchanged)
    region_rotated = Signal(object, float)        # region, new angle
    mask_painted = Signal(object, object, bool)   # region, new polygons, erased
    menu_requested = Signal(object, QPoint)       # region, screen position

    def __init__(self, editable_kinds: set[str] | None = None) -> None:
        super().__init__()
        self.editable_kinds = set(KINDS if editable_kinds is None else editable_kinds)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor(45, 45, 48))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # Space / Escape keys
        self.layers: dict[str, list[QGraphicsPathItem]] = {}
        self.items_by_region: dict[Region, QGraphicsPathItem] = {}
        self.regions: dict[QGraphicsPathItem, Region] = {}
        self.page_item: QGraphicsPixmapItem | None = None
        self.hovered: QGraphicsPathItem | None = None
        self.selected: Region | None = None
        self.marks: dict[Region, QRectF] = {}  # where a hidden region is marked, instead of its box
        self.extra: list[Region] = []  # also selected (Shift + click), see `selection`
        self.hover_label = OutlinedText()
        self.draw_preview = QGraphicsRectItem()
        self.draw_preview.setZValue(2)
        self.drag: _Drag | None = None
        self.editable = True
        self.space_down = False
        self.fitted = True  # follow window resizes until the user zooms
        self.brush = False
        self.brush_radius = float(BRUSH_RADIUS)
        self.cursor: QPointF | None = None  # brush circle center, viewport pixels

    # Page and regions ---------------------------------------------------------

    def clear_page(self) -> None:
        """Empty view (no chapter, or the page could not be decoded)."""
        scene = self.scene()
        self.hovered, self.drag = None, None
        self._set_selected(None)
        for item in (self.hover_label, self.draw_preview):
            if item.scene() is scene:
                scene.removeItem(item)  # kept across pages (clear() would delete them)
        scene.clear()
        scene.setSceneRect(QRectF())
        self.layers, self.items_by_region, self.regions = {}, {}, {}
        self.page_item = None

    def show_page(self, pixmap: QPixmap, regions: list[Region]) -> None:
        self.clear_page()
        scene = self.scene()
        page = QGraphicsPixmapItem(pixmap)
        page.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        page.setZValue(-1)
        scene.addItem(page)
        self.page_item = page
        scene.setSceneRect(page.boundingRect())
        self.hover_label.hide()
        scene.addItem(self.hover_label)
        self.draw_preview.hide()
        scene.addItem(self.draw_preview)
        self.set_regions(regions)
        self.fit()

    def set_image(self, pixmap: QPixmap) -> None:
        """Swap the page image for another one of the same size (cleaned /
        original), keeping the regions and the zoom."""
        if self.page_item is not None:
            self.page_item.setPixmap(pixmap)
            self.viewport().update()  # the marks may have moved

    def set_regions(self, regions: list[Region], select: Region | None = None) -> None:
        """(Re)draw the regions without touching the page image or the zoom.
        `select` becomes the selection; otherwise it is kept if still there."""
        scene = self.scene()
        for item in self.regions:
            scene.removeItem(item)
        self.hovered = None
        self.hover_label.hide()
        self.layers = {kind: [] for kind in KINDS}
        self.items_by_region, self.regions = {}, {}
        for kind in KINDS:
            for e in regions:
                if e.kind == kind:
                    self.layers[kind].append(self._add_region(e))
        previous = self.selected
        keep = select if select is not None else previous
        self.selected = None  # its item is gone: restyle the new one
        self.extra = [e for e in self.extra if e in self.items_by_region and e is not keep]
        for e in self.extra:
            self._restyle(e)
        if keep in self.items_by_region:
            self._set_selected(keep)
        elif previous is not None:
            self.viewport().update()
            self.selection_changed.emit(None)  # the selected region was removed

    def _add_region(self, e: Region) -> QGraphicsPathItem:
        color = COLORS.get(e.kind, QColor(200, 200, 200))
        item = QGraphicsPathItem(to_path([to_qpolygon(p) for p in e.polygons]))
        item.setPen(self._pen(color, LINE_WIDTH))
        fill = QColor(color)
        fill.setAlpha(DOUBT_FILL_ALPHA if isinstance(e, TextRegion) and e.doubtful else FILL_ALPHA)
        item.setBrush(fill)
        self.scene().addItem(item)
        self.items_by_region[e] = item
        self.regions[item] = e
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
        if self._selection_hidden():
            self._set_selected(self.selected)  # alone: the others can't be seen
        self.viewport().update()  # handles or corners

    def set_editable(self, editable: bool) -> None:
        """Read-only while a step rewrites the pages (no brush circle either)."""
        self.editable = editable
        if not editable:
            if self.drag is not None and self.drag.mode == "paint":  # stroke dropped
                self.items_by_region[self.drag.region].setPath(self.drag.origin)
                self.drag = None
            self._set_selected(None)
        self.viewport().update()

    def set_brush(self, on: bool) -> None:
        """Brush mode: drags paint the selected region's mask (see [Mouse])."""
        self.brush = on
        self.viewport().update()

    def set_brush_radius(self, radius: float) -> None:
        self.brush_radius = radius
        self.viewport().update()

    @property
    def page_rect(self) -> QRectF:
        return self.scene().sceneRect()

    # Selection and hover ------------------------------------------------------

    @property
    def selection(self) -> list[Region]:
        """Every selected region: the selected one first, then the Shift + clicked ones."""
        return [self.selected, *self.extra] if self.selected is not None else []

    def _selection_hidden(self) -> bool:
        """Whether there is a selected region whose kind is hidden."""
        return self.selected is not None and not self.items_by_region[self.selected].isVisible()

    def _restyle(self, region: Region) -> None:
        """Thick outline when selected or hovered."""
        item = self.items_by_region[region]
        thick = region is self.selected or region in self.extra or item is self.hovered
        item.setPen(self._pen(item.pen().color(), HOVER_LINE_WIDTH if thick else LINE_WIDTH))

    def _set_selected(self, region: Region | None, keep_extra: bool = False) -> None:
        extra = self.extra
        if region is self.selected and (keep_extra or not extra):
            return
        previous = self.selected
        self.selected = region
        if not keep_extra:
            self.extra = []
        for e in {previous, region, *extra} - {None}:
            if e in self.items_by_region:
                self._restyle(e)
        self.viewport().update()  # handles
        self.selection_changed.emit(region)

    def _toggle_selected(self, region: Region) -> None:
        """Shift + click: add `region` to the selection, or take it out."""
        if self.selected is None:
            return self._set_selected(region)
        if region is self.selected:  # the next one becomes the first
            first, *self.extra = self.extra or [None]
            return self._set_selected(first, keep_extra=True) if first else self._set_selected(None)
        if region in self.extra:
            self.extra.remove(region)
        else:
            self.extra.append(region)
        self._restyle(region)
        self.selection_changed.emit(self.selected)

    def deselect(self) -> None:
        self._set_selected(None)

    def select(self, region: Region) -> None:
        """Select `region` (e.g. from the text list), hidden or not, and scroll
        it into view."""
        item = self.items_by_region.get(region)
        if item is None or not self.editable:
            return
        self._set_selected(region)
        self.ensureVisible(item, 40, 40)

    def _set_hovered(self, item: QGraphicsPathItem | None) -> None:
        """Thicker outline + confidence label on the region under the mouse."""
        if item is self.hovered:
            return
        previous, self.hovered = self.hovered, item
        if previous is not None:
            self._restyle(self.regions[previous])
        if item is None:
            self.hover_label.hide()
            return
        e = self.regions[item]
        color = item.pen().color()
        item.setPen(self._pen(color, HOVER_LINE_WIDTH))
        label = f"{e.conf:.2f}"
        if isinstance(e, TextRegion) and e.text_conf is not None:
            label += f"  OCR {e.text_conf:.2f}"
        self.hover_label.set_text(label, color)
        self.hover_label.setPos(item.path().boundingRect().topLeft())
        self.hover_label.show()

    def _region_at(self, scene_pos: QPointF, editable: bool = False) -> QGraphicsPathItem | None:
        """Smallest visible region under the point (a text inside a bubble
        inside a panel -> the text), among the editable kinds if `editable`."""
        hits = [
            it for it in self.scene().items(scene_pos)
            if it in self.regions and it.isVisible()
            and (not editable or self.regions[it].kind in self.editable_kinds)
        ]
        area = lambda it: it.boundingRect().width() * it.boundingRect().height()
        return min(hits, key=area, default=None)

    def _selected_box(self) -> tuple[QRectF, float]:
        """Frame and angle of the selected region (of its preview while dragging)."""
        drag = self.drag
        if drag is not None and drag.started and drag.region is self.selected and drag.frame is not None:
            return drag.frame, drag.angle
        return _frame(self.selected), self.selected.box.angle

    def _handle_points(self) -> dict[str, QPointF]:
        """Handle centers of the selected region, viewport pixels: the 8 resize
        handles, then "rotate" above the top side."""
        if self.selected is None or self.brush or self._selection_hidden():
            return {}
        frame, angle = self._selected_box()
        to_page = _rotation(frame, angle)
        points = {
            name: QPointF(self.mapFromScene(to_page.map(
                QPointF(frame.left() + fx * frame.width(), frame.top() + fy * frame.height()))))
            for name, (fx, fy) in HANDLES.items()
        }
        a = math.radians(angle)  # the view only scales: "up" on the box = (sin, -cos) on screen
        points["rotate"] = points["t"] + QPointF(math.sin(a), -math.cos(a)) * ROTATE_HANDLE_GAP
        return points

    def _handle_rects(self) -> dict[str, QRectF]:
        half = HANDLE_SIZE / 2
        return {name: QRectF(p.x() - half, p.y() - half, HANDLE_SIZE, HANDLE_SIZE)
                for name, p in self._handle_points().items()}

    def _handle_at(self, view_pos: QPointF) -> str:
        for name, rect in self._handle_rects().items():
            if rect.adjusted(-3, -3, 3, 3).contains(view_pos):  # a little easier to grab
                return name
        return ""

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        """Selected box: thin outline, white square handles with the region's
        color, screen-sized, and a round rotation handle on a stem above the
        top side. Brush mode: the outline alone, and the brush circle under the
        cursor. Hidden region: the corners of its box."""
        if self._selection_hidden():
            return self._draw_corners(painter)
        if self.brush and self.selected is not None:
            box, drag = self.selected.box, self.drag
            if drag is not None and drag.mode == "paint" and drag.polygons and not drag.erase:
                box = box.extended(np.concatenate(drag.polygons))
            painter.save()
            painter.resetTransform()
            painter.setPen(QPen(self.items_by_region[self.selected].pen().color(), 1, Qt.PenStyle.DashLine))
            painter.drawPolygon(QPolygonF([QPointF(self.mapFromScene(QPointF(float(x), float(y))))
                                           for x, y in box.corners()]))
            painter.restore()
        if self.brush and self.cursor is not None and self.editable:
            r = self.brush_radius * self.zoom
            painter.save()
            painter.resetTransform()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for color, width in ((QColor(0, 0, 0), 3), (QColor(255, 255, 255), 1)):
                painter.setPen(QPen(color, width))
                painter.drawEllipse(self.cursor, r, r)
            painter.restore()
        handles = self._handle_rects()
        if not handles:
            return
        color = self.items_by_region[self.selected].pen().color()
        painter.save()
        painter.resetTransform()  # viewport pixels
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(color, 1))
        painter.drawPolygon(QPolygonF([handles[h].center() for h in ("tl", "tr", "br", "bl")]))
        painter.setPen(QPen(color, 1.5))
        painter.setBrush(QColor(255, 255, 255))
        rotate = handles.pop("rotate")
        painter.drawLine(handles["t"].center(), rotate.center())
        for r in handles.values():
            painter.drawRect(r)
        painter.drawEllipse(rotate.adjusted(-1, -1, 1, 1))
        painter.restore()

    def _draw_corners(self, painter: QPainter) -> None:
        """Corners just outside the selected box, or its mark, screen-sized:
        show where the text is without covering it."""
        corners = [QPointF(self.mapFromScene(p)) for p in self._corners_with_margin()]
        path = QPainterPath()
        for i, corner in enumerate(corners):
            ends = []
            for other in (corners[i - 1], corners[(i + 1) % 4]):
                side = other - corner
                length = math.hypot(side.x(), side.y())
                ends.append(corner + side * (min(CORNER_SIZE, length / 3) / max(length, 1e-6)))
            path.moveTo(ends[0])
            path.lineTo(corner)
            path.lineTo(ends[1])
        color = self.items_by_region[self.selected].pen().color()
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for c, width in ((QColor(255, 255, 255), 5), (color, 2.5)):  # visible on any background
            painter.setPen(QPen(c, width))
            painter.drawPath(path)
        painter.restore()

    def _corners_with_margin(self) -> list[QPointF]:
        mark = self.marks.get(self.selected)
        frame, angle = (mark, 0.0) if mark is not None else self._selected_box()
        m = CORNER_GAP / self.zoom
        polygon = _rotation(frame, angle).map(QPolygonF(frame.adjusted(-m, -m, m, m)))
        return [polygon.at(i) for i in range(4)]

    # Mouse --------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        self.setFocus()
        pos = event.position()
        scene_pos = self.mapToScene(pos.toPoint())
        if event.button() == Qt.MouseButton.MiddleButton or (
                event.button() == Qt.MouseButton.LeftButton and self.space_down):
            self.drag = _Drag("pan", pos)
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self.brush and self.editable and not self.page_rect.isEmpty() and event.button() in (
                Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            return self._brush_press(event, scene_pos)
        if event.button() != Qt.MouseButton.LeftButton or self.page_rect.isEmpty() or not self.editable:
            return super().mousePressEvent(event)

        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            item = self._region_at(scene_pos, editable=True)
            if item is not None:
                self._toggle_selected(self.regions[item])
            return
        handle = self._handle_at(pos)
        if handle:
            item = self.items_by_region[self.selected]
            frame, angle = self._selected_box()
            mode = "rotate" if handle == "rotate" else "resize"
            self.drag = _Drag(mode, scene_pos, self.selected, item.path(), handle,
                              frame=frame, angle=angle)
            return
        item = self._region_at(scene_pos, editable=True)
        clicked = self.regions[item] if item is not None else None
        if clicked is not None and clicked is self.selected:
            frame, angle = self._selected_box()
            self.drag = _Drag("move", scene_pos, clicked, item.path(), frame=frame, angle=angle)
        elif self.page_rect.contains(scene_pos):
            self.drag = _Drag("draw", scene_pos, clicked)  # click = select `clicked`
        else:
            self._set_selected(None)

    def contextMenuEvent(self, event) -> None:
        """Right click on an editable region (brush mode: it erases instead)."""
        if self.brush or not self.editable or self.drag is not None:
            return
        item = self._region_at(self.mapToScene(event.pos()), editable=True)
        if item is not None:
            region = self.regions[item]
            self._set_selected(region)
            self.menu_requested.emit(region, event.globalPos())

    def _brush_press(self, event, scene_pos: QPointF) -> None:
        """Brush mode: start a stroke on the selected region, or select one."""
        if self.selected is None or event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            item = self._region_at(scene_pos, editable=True)
            self._set_selected(self.regions[item] if item is not None else None)
            return
        erase = (event.button() == Qt.MouseButton.RightButton
                 or bool(event.modifiers() & Qt.KeyboardModifier.AltModifier))
        item = self.items_by_region[self.selected]
        self.drag = _Drag("paint", scene_pos, self.selected, item.path(), started=True,
                          stroke=[], erase=erase)
        self._set_hovered(None)
        self._paint_to(scene_pos)

    def _paint_to(self, scene_pos: QPointF) -> None:
        """Add a brush position to the stroke and preview the new mask."""
        drag = self.drag
        p = self._clamped(scene_pos)
        drag.stroke.append((p.x(), p.y()))
        drag.polygons = brush.paint(drag.region.polygons, drag.stroke, self.brush_radius, drag.erase)
        self.items_by_region[drag.region].setPath(to_path([to_qpolygon(q) for q in drag.polygons]))

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        scene_pos = self.mapToScene(pos.toPoint())
        if self.brush:
            self.cursor = pos
            self.viewport().update()
        drag = self.drag
        if drag is None:
            self._update_hover(pos, scene_pos)
            return super().mouseMoveEvent(event)

        if drag.mode == "pan":
            delta = pos - drag.start
            drag.start = pos
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - round(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - round(delta.y()))
            return
        if not drag.started:  # ignore tiny moves: a click is not a drag
            moved = self.mapFromScene(scene_pos) - self.mapFromScene(drag.start)
            if moved.manhattanLength() < QApplication.startDragDistance():
                return
            drag.started = True
            self._set_hovered(None)

        if drag.mode == "paint":
            self._paint_to(scene_pos)
        elif drag.mode == "move":
            item = self.items_by_region[drag.region]
            start = _frame(drag.region)
            dx, dy = self._clamped_move(_box(start, drag.angle).boundingRect(), scene_pos - drag.start)
            drag.frame = start.translated(dx, dy)
            item.setPath(to_path([_box(drag.frame, drag.angle)]))
        elif drag.mode == "resize":
            item = self.items_by_region[drag.region]
            drag.frame = self._resized(_frame(drag.region), drag.angle, drag.handle, scene_pos)
            item.setPath(to_path([_box(drag.frame, drag.angle)]))
        elif drag.mode == "rotate":
            item = self.items_by_region[drag.region]
            c = drag.frame.center()
            turned = math.degrees(math.atan2(scene_pos.y() - c.y(), scene_pos.x() - c.x())
                                  - math.atan2(drag.start.y() - c.y(), drag.start.x() - c.x()))
            angle = drag.region.box.angle + turned
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                angle = round(angle / ROTATE_SNAP) * ROTATE_SNAP
            drag.angle = (angle + 180) % 360 - 180  # -180 <= angle < 180
            item.setPath(to_path([_box(drag.frame, drag.angle)]))
        elif drag.mode == "draw":
            self.draw_preview.setPen(self._pen(QColor(255, 255, 255), LINE_WIDTH))
            self.draw_preview.setRect(QRectF(drag.start, self._clamped(scene_pos)).normalized())
            self.draw_preview.show()
        self.viewport().update()

    def mouseReleaseEvent(self, event) -> None:
        drag, self.drag = self.drag, None
        if drag is None:
            return super().mouseReleaseEvent(event)
        if drag.mode == "pan":
            self._update_cursor(event.position(), self.mapToScene(event.position().toPoint()))
            return
        if not drag.started:  # simple click
            if drag.mode == "draw":
                self._set_selected(drag.region)
            return

        if drag.mode == "paint":
            self.mask_painted.emit(drag.region, drag.polygons, drag.erase)
            self.viewport().update()
            return
        min_size = MIN_BOX_SIZE / self.zoom
        if drag.mode in ("move", "resize", "rotate"):
            frame, box = drag.frame, _frame(drag.region)
            moved = frame.center() - box.center()
            if drag.mode == "move" and moved.manhattanLength() > 0:
                self.region_moved.emit(drag.region, moved.x(), moved.y())
            elif (drag.mode == "resize" and frame.width() >= min_size and frame.height() >= min_size
                    and frame != box):
                self.region_resized.emit(drag.region, frame)
            elif drag.mode == "rotate" and drag.angle != drag.region.box.angle:
                self.region_rotated.emit(drag.region, drag.angle)
            else:  # no change, or too small: back to the mask
                self.items_by_region[drag.region].setPath(drag.origin)
        elif drag.mode == "draw":
            box = self.draw_preview.rect()
            self.draw_preview.hide()
            if box.width() >= min_size and box.height() >= min_size:
                self.box_drawn.emit(box)
        self.viewport().update()

    def _update_hover(self, pos: QPointF, scene_pos: QPointF) -> None:
        item = self._region_at(scene_pos) if not self.page_rect.isEmpty() else None
        self._set_hovered(item)
        self._update_cursor(pos, scene_pos, item)

    def _update_cursor(self, pos: QPointF, scene_pos: QPointF, item=None) -> None:
        if self.space_down:
            shape = Qt.CursorShape.OpenHandCursor
        elif not self.editable or self.page_rect.isEmpty():
            shape = Qt.CursorShape.ArrowCursor
        elif self.brush:
            shape = Qt.CursorShape.CrossCursor  # + the brush circle
        elif handle := self._handle_at(pos):
            shape = self._handle_cursor(handle)
        elif item is not None and self.regions[item] is self.selected:
            shape = Qt.CursorShape.SizeAllCursor  # drag moves it
        elif self.page_rect.contains(scene_pos):
            shape = Qt.CursorShape.CrossCursor  # drag draws a box
        else:
            shape = Qt.CursorShape.ArrowCursor
        self.viewport().setCursor(shape)

    def _handle_cursor(self, handle: str) -> Qt.CursorShape:
        if handle == "rotate":
            return Qt.CursorShape.PointingHandCursor  # Qt has no rotation cursor
        _frame, angle = self._selected_box()
        step = round((HANDLE_DIRECTIONS[handle] + angle) / 45)
        return RESIZE_CURSORS[step % 4]

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        if self.drag is None:
            self._set_hovered(None)
        self.cursor = None
        self.viewport().update()

    # Geometry helpers (page pixels) -------------------------------------------

    def _clamped(self, p: QPointF) -> QPointF:
        r = self.page_rect
        return QPointF(min(max(p.x(), r.left()), r.right()), min(max(p.y(), r.top()), r.bottom()))

    def _clamped_move(self, box: QRectF, delta: QPointF) -> tuple[float, float]:
        """Move `box` by `delta`, without leaving the page."""
        r = self.page_rect
        dx = min(max(delta.x(), r.left() - box.left()), r.right() - box.right())
        dy = min(max(delta.y(), r.top() - box.top()), r.bottom() - box.bottom())
        return dx, dy

    def _resized(self, frame: QRectF, angle: float, handle: str, p: QPointF) -> QRectF:
        """`frame` with the sides of `handle` moved to `p` (inside the page),
        along the box's own sides when it is rotated (see [Rotation])."""
        to_page = _rotation(frame, angle)
        p = to_page.inverted()[0].map(self._clamped(p))  # in the frame
        x1, y1, x2, y2 = frame.left(), frame.top(), frame.right(), frame.bottom()
        if handle in ("tl", "l", "bl"):
            x1 = p.x()
        if handle in ("tr", "r", "br"):
            x2 = p.x()
        if handle in ("tl", "t", "tr"):
            y1 = p.y()
        if handle in ("bl", "b", "br"):
            y2 = p.y()
        box = QRectF(QPointF(x1, y1), QPointF(x2, y2)).normalized()
        box.moveCenter(to_page.map(box.center()))  # rotated around the old center
        return box

    # Keys ---------------------------------------------------------------------

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.space_down = True
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
        elif event.key() == Qt.Key.Key_Escape:
            self.deselect()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.space_down = False
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        else:
            super().keyReleaseEvent(event)

    # Zoom ---------------------------------------------------------------------

    def fit(self) -> None:
        """Whole page in the view, FIT_MARGIN pixels of padding around it."""
        rect = self.page_rect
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
        rect = self.page_rect
        if rect.isEmpty():
            return None
        frame = 2 * self.frameWidth()
        page_h = self.height() - frame - 2 * FIT_MARGIN
        return math.ceil(rect.width() * page_h / rect.height()) + 2 * FIT_MARGIN + frame

    def wheelEvent(self, event) -> None:
        factor = ZOOM_STEP if event.angleDelta().y() > 0 else 1 / ZOOM_STEP
        zoom = self.transform().m11() * factor
        if MIN_ZOOM <= zoom <= MAX_ZOOM:
            self.fitted = False  # first: scroll bars appearing resize the view (no refit)
            self.scale(factor, factor)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.fitted:
            self.fit()

    @property
    def zoom(self) -> float:
        return self.transform().m11()
