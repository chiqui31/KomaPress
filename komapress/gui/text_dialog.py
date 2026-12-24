"""Dialogs to type a text or a translation: a wrapping field, large enough to
see the whole of it. The one of a translation also has its font and size."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPlainTextEdit, QSpinBox, QVBoxLayout,
    QWidget,
)

SIZE = QSize(620, 260)  # when first opened, logical pixels
MAX_FONT_SIZE = 500


class TextDialog(QDialog):
    """Enter confirms, Escape cancels. The text is a single paragraph: a pasted
    line break becomes a space. Reopens at the size the user gave it."""

    last_size = SIZE

    def __init__(self, parent: QWidget | None, title: str, label: str, text: str) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.initial = text
        self.field = QPlainTextEdit(text)
        self.field.setTabChangesFocus(True)
        self.field.moveCursor(QTextCursor.MoveOperation.End)
        self.field.installEventFilter(self)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.rows = layout = QVBoxLayout(self)
        layout.addWidget(QLabel(label))
        layout.addWidget(self.field, stretch=1)
        layout.addWidget(buttons)
        self.setSizeGripEnabled(True)
        self.resize(TextDialog.last_size)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if (obj is self.field and event.type() == QEvent.Type.KeyPress
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)):
            self.accept()
            return True
        return super().eventFilter(obj, event)

    def done(self, result: int) -> None:
        TextDialog.last_size = self.size()
        super().done(result)

    def text(self) -> str:
        text = self.field.toPlainText()
        return text if text == self.initial else " ".join(text.splitlines()).strip()


class TranslationDialog(TextDialog):
    """`fonts`: names to choose from, the default one first. `size`: None when
    automatic; `auto_size`: the size it gives, or about."""

    def __init__(self, parent: QWidget | None, title: str, label: str, text: str, font: str | None,
                 size: int | None, fonts: list[str], auto_size: int) -> None:
        super().__init__(parent, title, label, text)
        self.fonts = QComboBox()
        self.fonts.addItem(f"Default ({fonts[0]})" if fonts else "Default (none set)", None)
        for name in fonts[1:]:
            self.fonts.addItem(name, name)
        if font is not None and self.fonts.findData(font) < 0:  # default one, or gone from the config
            self.fonts.addItem(font if font in fonts else f"{font} (not in the config)", font)
        self.fonts.setCurrentIndex(self.fonts.findData(font))
        self.automatic = QCheckBox("Automatic size")
        self.automatic.setToolTip("From the room in the bubble, between the smallest and largest sizes")
        self.automatic.setChecked(size is None)
        self.size_box = QSpinBox()
        self.size_box.setRange(1, MAX_FONT_SIZE)
        self.size_box.setSuffix(" px")
        self.size_box.setValue(size or auto_size)
        self.size_box.setToolTip("Exact size, as in the PSD")
        self.size_box.setEnabled(size is not None)
        self.automatic.toggled.connect(self.size_box.setDisabled)
        row = QHBoxLayout()
        row.addWidget(QLabel("Font"))
        row.addWidget(self.fonts)
        row.addSpacing(16)
        row.addWidget(self.automatic)
        row.addWidget(self.size_box)
        row.addStretch(1)
        self.rows.insertLayout(2, row)  # below the field

    def values(self) -> tuple[str, str | None, int | None]:
        """Text, font, size."""
        return (self.text(), self.fonts.currentData(),
                None if self.automatic.isChecked() else self.size_box.value())


def ask_translation(parent: QWidget | None, title: str, label: str, text: str, font: str | None,
                    size: int | None, fonts: list[str], auto_size: int) -> tuple[str, str | None, int | None] | None:
    """What the user chose (`TranslationDialog.values`), None if canceled."""
    dialog = TranslationDialog(parent, title, label, text, font, size, fonts, auto_size)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    dialog.deleteLater()
    return dialog.values() if accepted else None


def ask_text(parent: QWidget | None, title: str, label: str, text: str) -> str | None:
    """The text typed by the user, None if canceled."""
    dialog = TextDialog(parent, title, label, text)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    dialog.deleteLater()
    return dialog.text() if accepted else None
