"""Undoable edits (pushed on the window's QUndoStack).

Box edits change one page, then call `on_done(page, select)` so the window
redraws that page (switching to it if another page is displayed) and selects
the given region. `StepRun` records a whole detection / OCR run.
"""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtGui import QUndoCommand

from komapress.core.chapter import Element, Page

OnDone = Callable[[Page, Element | None], None]


class EditCommand(QUndoCommand):
    def __init__(self, on_done: OnDone, page: Page, text: str) -> None:
        super().__init__(text)
        self.on_done = on_done
        self.page = page


class AddRegion(EditCommand):
    def __init__(self, on_done: OnDone, page: Page, element: Element) -> None:
        super().__init__(on_done, page, f"add {element.kind}")
        self.element = element

    def redo(self) -> None:
        self.page.elements.append(self.element)
        self.on_done(self.page, self.element)

    def undo(self) -> None:
        self.page.elements.remove(self.element)
        self.on_done(self.page, None)


class DeleteRegion(EditCommand):
    def __init__(self, on_done: OnDone, page: Page, element: Element) -> None:
        super().__init__(on_done, page, f"delete {element.kind}")
        self.element = element
        self.index = page.elements.index(element)  # undo puts it back in place

    def redo(self) -> None:
        self.page.elements.remove(self.element)
        self.on_done(self.page, None)

    def undo(self) -> None:
        self.page.elements.insert(self.index, self.element)
        self.on_done(self.page, self.element)


class ChangeRegion(EditCommand):
    """New geometry for a region: it becomes a "user" region and loses its OCR
    text, which no longer matches the box (undo brings both back)."""
    FIELDS = ("bbox", "polygon", "angle", "source", "text")

    def __init__(self, on_done: OnDone, page: Page, element: Element, text: str, **new) -> None:
        super().__init__(on_done, page, text)
        self.element = element
        self.old = {f: getattr(element, f) for f in self.FIELDS}
        self.new = {**self.old, **new, "source": "user", "text": None}

    def _apply(self, values: dict) -> None:
        for name, value in values.items():
            setattr(self.element, name, value)
        self.on_done(self.page, self.element)

    def redo(self) -> None:
        self._apply(self.new)

    def undo(self) -> None:
        self._apply(self.old)


# ------------------------------------------------------------------------------
# Pipeline runs (detection, OCR)
# ------------------------------------------------------------------------------

# (page, object, attribute, old value, new value): `page.elements` for a
# detection run, `element.text` for an OCR run
Change = tuple[Page, object, str, Any, Any]


class StepRun(QUndoCommand):
    """A detection or OCR run over several pages, undone / redone as a whole.

    The run already changed the pages (in the background thread): the first
    redo, called by `QUndoStack.push`, only records it. Later redo / undo set
    the new / old values back and call `on_pages_changed(pages)`."""

    def __init__(self, on_pages_changed: Callable[[list[Page]], None], text: str,
                 changes: list[Change]) -> None:
        super().__init__(text)
        self.on_pages_changed = on_pages_changed
        self.changes = changes
        self.pages = list(dict.fromkeys(page for page, *_ in changes))  # unique, in order
        self.recorded = False

    def _apply(self, new: bool) -> None:
        for _page, obj, attr, old_value, new_value in self.changes:
            setattr(obj, attr, new_value if new else old_value)
        self.on_pages_changed(self.pages)

    def redo(self) -> None:
        if not self.recorded:
            self.recorded = True  # push(): already applied by the run
            return
        self._apply(new=True)

    def undo(self) -> None:
        self._apply(new=False)
