"""Background thread running one pipeline step (detection, OCR, order,
translation, cleaning) over pages.

The step is a function `job(model, pages, on_page_done, should_stop)` from
`komapress.pipeline` (`detect_pages`, `ocr_pages`, `order_pages`,
`translate_pages`, `clean_pages`). The model is obtained in
the thread with `load_model`, so loading it the first time does not freeze
the window either.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Sequence

from PySide6.QtCore import QThread, Signal

from komapress.core.chapter import Page

log = logging.getLogger("komapress")

# job(model, pages, on_page_done, should_stop)
Job = Callable[[Any, Sequence[Page], Callable[[int], None], Callable[[], bool]], Any]


class PageWorker(QThread):
    page_done = Signal(int)  # index of the page in the chapter

    def __init__(
        self,
        name: str,
        load_model: Callable[[], Any],
        job: Job,
        targets: Sequence[tuple[int, Page]],  # (index in chapter, page)
    ) -> None:
        super().__init__()
        self.name = name
        self.load_model = load_model
        self.job = job
        self.targets = list(targets)

    def run(self) -> None:
        try:
            model = self.load_model()
        except Exception as exc:  # missing / broken model file
            log.error("%s: could not load the model -- %s", self.name, exc)
            return
        self.job(
            model,
            [page for _, page in self.targets],
            lambda i: self.page_done.emit(self.targets[i][0]),
            self.isInterruptionRequested,
        )
