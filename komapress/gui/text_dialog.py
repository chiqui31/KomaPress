"""Dialog to type a text or a translation: a wrapping field, large enough to
see the whole of it."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QVBoxLayout, QWidget

SIZE = QSize(620, 260)  # when first opened, logical pixels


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
        layout = QVBoxLayout(self)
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


def ask_text(parent: QWidget | None, title: str, label: str, text: str) -> str | None:
    """The text typed by the user, None if canceled."""
    dialog = TextDialog(parent, title, label, text)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    dialog.deleteLater()
    return dialog.text() if accepted else None
