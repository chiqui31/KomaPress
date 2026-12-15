"""Text list of the current page (right panel): one row per text, in reading
order, with two zones to point at separately.

    12.  Japanese text
         translation (or a gray "(no translation)" once the text is read)

[Zones]
The zone under the mouse is tinted; a click makes it the active one, drawn in
the selection color while the rest of its row is only tinted. Double-click,
Enter or F2 edits the active zone (`edit_requested`). It is kept when moving
to another row with Up / Down, e.g. to go through the translations only.
"""

from __future__ import annotations

from PySide6.QtCore import QModelIndex, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView, QListView, QListWidget, QListWidgetItem, QStyledItemDelegate, QStyleOptionViewItem,
)

from komapress.core.chapter import TextRegion

TEXT, TRANSLATION = "text", "translation"  # zones of a row = attributes of TextRegion
PART_ROLES = {TEXT: Qt.ItemDataRole.UserRole, TRANSLATION: Qt.ItemDataRole.UserRole + 1}  # (string, is a placeholder)
DOUBT_ROLE = Qt.ItemDataRole.UserRole + 2

PLACEHOLDER_COLOR = QColor(150, 150, 150)  # not read yet, no translation
DOUBT_COLOR = QColor(255, 60, 60, 60)      # background of a doubtful text's row
TINT_ALPHA = 45                            # 0-255: selected row, zone under the mouse
PAD_X, PAD_Y = 6, 3                        # pixels around the string of a zone
WRAP = int(Qt.TextFlag.TextWordWrap)


class _RowDelegate(QStyledItemDelegate):
    """Draws the rows of a `TextList` and gives the place of their zones."""

    def zones(self, rect: QRect, index: QModelIndex) -> dict[str, QRect]:
        """Zone -> its place, in a row at `rect`. No translation zone for a
        text that has nothing to translate."""
        metrics = self.parent().fontMetrics()
        left = rect.left() + self._number_width(metrics)
        width = rect.right() + 1 - left
        top, zones = rect.top(), {}
        for part, role in PART_ROLES.items():
            data = index.data(role)
            if data is not None:
                area = QRect(0, 0, max(1, width - 2 * PAD_X), 1 << 20)
                height = metrics.boundingRect(area, WRAP, data[0]).height() + 2 * PAD_Y
                zones[part] = QRect(left, top, width, height)
                top += height
        return zones

    def _number_width(self, metrics: QFontMetrics) -> int:
        return metrics.horizontalAdvance(f"{self.parent().count()}.") + 2 * PAD_X

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        width = self.parent().viewport().width()
        zones = self.zones(QRect(0, 0, width, 0), index)
        return QSize(width, sum(zone.height() for zone in zones.values()) + 1)  # + separator

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        texts, rect, palette = self.parent(), option.rect, option.palette
        highlight = palette.color(QPalette.ColorRole.Highlight)
        tint = QColor(highlight)
        tint.setAlpha(TINT_ALPHA)
        current = index.row() == texts.currentRow()
        painter.save()
        painter.setFont(texts.font())
        if index.data(DOUBT_ROLE):
            painter.fillRect(rect, DOUBT_COLOR)
        if current:
            painter.fillRect(rect, tint)
        zones = self.zones(rect, index)
        active = texts.active_part if texts.active_part in zones else TEXT
        for part, zone in zones.items():
            string, placeholder = index.data(PART_ROLES[part])
            color = PLACEHOLDER_COLOR if placeholder else palette.color(QPalette.ColorRole.Text)
            if current and part == active:
                painter.fillRect(zone, highlight)
                color = palette.color(QPalette.ColorRole.HighlightedText)
            elif texts.hovered == (index.row(), part):
                painter.fillRect(zone, tint)
            painter.setPen(color)
            painter.drawText(zone.adjusted(PAD_X, PAD_Y, -PAD_X, -PAD_Y), WRAP, string)
        painter.setPen(PLACEHOLDER_COLOR)
        number = QRect(rect.left(), rect.top() + PAD_Y, zones[TEXT].left() - rect.left(), rect.height())
        painter.drawText(number, int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop), f"{index.row() + 1}.")
        painter.setPen(palette.color(QPalette.ColorRole.Midlight))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        painter.restore()


class TextList(QListWidget):
    edit_requested = Signal(int, str)  # row, zone

    def __init__(self) -> None:
        super().__init__()
        self.active_part = TEXT
        self.hovered: tuple[int, str] | None = None  # (row, zone) under the mouse
        self.setItemDelegate(_RowDelegate(self))
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setResizeMode(QListView.ResizeMode.Adjust)  # wrap again when the panel is resized
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)  # rows can be tall
        self.setMouseTracking(True)

    def set_texts(self, regions: list[TextRegion]) -> None:
        self.clear()
        self.hovered = None
        for region in regions:
            item = QListWidgetItem()
            item.setData(PART_ROLES[TEXT], (region.text or ("(empty)" if region.text == "" else "(not read)"),
                                            not region.text))
            if region.text or region.translation:
                item.setData(PART_ROLES[TRANSLATION], (region.translation or "(no translation)",
                                                       not region.translation))
            item.setData(DOUBT_ROLE, region.doubtful)
            self.addItem(item)

    def part_at(self, pos: QPoint) -> tuple[int, str] | None:
        """(row, zone) at `pos` (viewport), None below the rows. Beside the
        zones (number): the one at that height."""
        index = self.indexAt(pos)
        if not index.isValid():
            return None
        zones = self.itemDelegate().zones(self.visualRect(index), index)
        below = TRANSLATION in zones and pos.y() >= zones[TRANSLATION].top()
        return index.row(), TRANSLATION if below else TEXT

    def _edit(self, row: int) -> None:
        if row >= 0:
            has_part = self.item(row).data(PART_ROLES[self.active_part]) is not None
            self.edit_requested.emit(row, self.active_part if has_part else TEXT)

    # Events -------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        hit = self.part_at(event.position().toPoint())
        if hit is not None:
            self.active_part = hit[1]
            self.viewport().update()  # the row may already be the current one
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        hit = self.part_at(event.position().toPoint())
        if hit is not None and event.button() == Qt.MouseButton.LeftButton:
            self.active_part = hit[1]
            self._edit(hit[0])

    def mouseMoveEvent(self, event) -> None:
        self._set_hovered(self.part_at(event.position().toPoint()))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._set_hovered(None)
        super().leaveEvent(event)

    def _set_hovered(self, hit: tuple[int, str] | None) -> None:
        if hit != self.hovered:
            self.hovered = hit
            self.viewport().update()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F2):
            self._edit(self.currentRow())
        else:
            super().keyPressEvent(event)
