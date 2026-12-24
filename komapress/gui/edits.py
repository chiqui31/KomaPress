"""Undoable edits (pushed on the window's QUndoStack).

Box edits change one page, then call `on_done(page, select)` so the window
redraws that page (switching to it if another page is displayed) and selects
the given region. `StepRun` records a whole detection / OCR / order run.

Only texts are edited: a new one is read last, a deleted one comes back at
its place in the reading order, `MoveText` changes its place, `ChangeMask`
its mask (brush), `MergeTexts` makes one text of several, `EditText` its text (typed or confirmed: checked by the
user). A changed text loses its translation. `EditTranslation` sets the
translation (typed by the user), its font and its size.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from PySide6.QtGui import QUndoCommand

from komapress.core.box import Box
from komapress.core.chapter import Page, Region, TextRegion

OnDone = Callable[[Page, Region | None], None]


class EditCommand(QUndoCommand):
    def __init__(self, on_done: OnDone, page: Page, text: str) -> None:
        super().__init__(text)
        self.on_done = on_done
        self.page = page


class AddText(EditCommand):
    def __init__(self, on_done: OnDone, page: Page, region: TextRegion) -> None:
        super().__init__(on_done, page, "add text")
        self.region = region

    def redo(self) -> None:
        self.page.texts.append(self.region)
        self.on_done(self.page, self.region)

    def undo(self) -> None:
        self.page.texts.remove(self.region)
        self.on_done(self.page, None)


class DeleteText(EditCommand):
    def __init__(self, on_done: OnDone, page: Page, region: TextRegion) -> None:
        super().__init__(on_done, page, "delete text")
        self.region = region
        self.index = page.texts.index(region)  # undo puts it back in place

    def redo(self) -> None:
        self.page.texts.remove(self.region)
        self.on_done(self.page, None)

    def undo(self) -> None:
        self.page.texts.insert(self.index, self.region)
        self.on_done(self.page, self.region)


class MoveText(EditCommand):
    """New place of a text in the reading order (`index` in `page.texts`)."""

    def __init__(self, on_done: OnDone, page: Page, region: TextRegion, index: int) -> None:
        super().__init__(on_done, page, "reorder text")
        self.region = region
        self.old, self.new = page.texts.index(region), index

    def _move(self, index: int) -> None:
        self.page.texts.remove(self.region)
        self.page.texts.insert(index, self.region)
        self.on_done(self.page, self.region)

    def redo(self) -> None:
        self._move(self.new)

    def undo(self) -> None:
        self._move(self.old)


class ChangeRegion(EditCommand):
    """New box for a text region: it becomes a "user" region (its mask is
    dropped: its only polygon = box corners, confidence 1.0) and loses its OCR
    text and translation, which no longer match the box (undo brings all of them
    back)."""
    FIELDS = ("box", "polygons", "conf", "source", "text", "text_conf", "translation")

    def __init__(self, on_done: OnDone, page: Page, region: TextRegion, text: str, box: Box) -> None:
        super().__init__(on_done, page, text)
        self.region = region
        self.old = {f: getattr(region, f) for f in self.FIELDS}
        self.new = {"box": box, "polygons": [box.corners()], "conf": 1.0, "source": "user",
                    "text": None, "text_conf": None, "translation": None}

    def _apply(self, values: dict) -> None:
        for name, value in values.items():
            setattr(self.region, name, value)
        self.on_done(self.page, self.region)

    def redo(self) -> None:
        self._apply(self.new)

    def undo(self) -> None:
        self._apply(self.old)


class ChangeMask(EditCommand):
    """New mask (polygons) for a text region, painted with the brush or grown /
    shrunk. `box`: its box, grown to hold what was added to the mask, so that
    OCR reads it too. The text and its translation stay until it is read again."""

    def __init__(self, on_done: OnDone, page: Page, region: TextRegion, text: str,
                 polygons: list, box: Box) -> None:
        super().__init__(on_done, page, text)
        self.region = region
        self.old, self.new = (region.polygons, region.box), (polygons, box)

    def _apply(self, shape: tuple[list, Box]) -> None:
        self.region.polygons, self.region.box = shape
        self.on_done(self.page, self.region)

    def redo(self) -> None:
        self._apply(self.new)

    def undo(self) -> None:
        self._apply(self.old)


class MergeTexts(EditCommand):
    """One text made of several (e.g. the columns of one sentence, detected
    apart): every mask part, a box fitted around them all, the place of the
    first one in the reading order, their OCR texts joined in that order (None
    if one is not read), no translation (undo brings them all back).
    "model" if all were detected, else "user"; confidence: the lowest."""

    def __init__(self, on_done: OnDone, page: Page, regions: list[TextRegion]) -> None:
        super().__init__(on_done, page, f"merge {len(regions)} texts")
        self.old = list(page.texts)
        parts = [r for r in self.old if r in regions]  # reading order
        polygons = sorted((p for r in parts for p in r.polygons), key=_area, reverse=True)
        read = all(r.text is not None for r in parts)
        self.merged = TextRegion(
            "text", min(r.conf for r in parts), polygons, Box.fit(np.concatenate(polygons)),
            "model" if all(r.source == "model" for r in parts) else "user",
            "".join(r.text for r in parts) if read else None,
            min(r.text_conf if r.text_conf is not None else 0.0 for r in parts) if read else None,
        )
        index = self.old.index(parts[0])
        self.new = [r for r in self.old if r not in parts]
        self.new.insert(index, self.merged)

    def redo(self) -> None:
        self.page.texts[:] = self.new
        self.on_done(self.page, self.merged)

    def undo(self) -> None:
        self.page.texts[:] = self.old
        self.on_done(self.page, None)


def _area(polygon: np.ndarray) -> float:
    x, y = polygon[:, 0], polygon[:, 1]
    return abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2


class EditText(EditCommand):
    """New text for a text region, typed or confirmed by the user: its text
    confidence becomes 1.0 (checked). A confirmed text keeps its translation,
    a changed one loses it."""

    def __init__(self, on_done: OnDone, page: Page, region: TextRegion, text: str) -> None:
        super().__init__(on_done, page, "edit text")
        self.region = region
        self.old = (region.text, region.text_conf, region.translation)
        self.new = (text, 1.0, region.translation if text == region.text else None)

    def _apply(self, values: tuple[str | None, float | None, str | None]) -> None:
        self.region.text, self.region.text_conf, self.region.translation = values
        self.on_done(self.page, self.region)

    def redo(self) -> None:
        self._apply(self.new)

    def undo(self) -> None:
        self._apply(self.old)


class EditTranslation(EditCommand):
    """New translation for a text region, typed by the user (None: none), with
    its font and size (None: default, automatic)."""

    def __init__(self, on_done: OnDone, page: Page, region: TextRegion, translation: str | None,
                 font: str | None, size: int | None) -> None:
        super().__init__(on_done, page, "edit translation")
        self.region = region
        self.old = (region.translation, region.font, region.size)
        self.new = (translation, font, size)

    def _apply(self, values: tuple[str | None, str | None, int | None]) -> None:
        self.region.translation, self.region.font, self.region.size = values
        self.on_done(self.page, self.region)

    def redo(self) -> None:
        self._apply(self.new)

    def undo(self) -> None:
        self._apply(self.old)


# ------------------------------------------------------------------------------
# Pipeline runs (detection, OCR, order, translation, cleaning)
# ------------------------------------------------------------------------------

# (page, object, attribute, old value, new value): `page.layout` and
# `page.texts` for a detection run, `region.text`, `region.text_conf` and
# `region.translation` for an OCR run, `page.texts` for an order run,
# `region.translation` for a translation run or a translation import,
# `page.cleaned` for a cleaning run
Change = tuple[Page, object, str, Any, Any]


class StepRun(QUndoCommand):
    """A run over several pages (or a translation import), undone / redone
    as a whole.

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
