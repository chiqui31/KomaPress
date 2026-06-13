"""Text removal over pages (run by the GUI in a background thread, like the
other steps; it needs no model).

Each page gets a transparent patch covering its texts (see core/clean.py),
kept as PNG bytes in `Page.cleaned` (assigned once the page is done: a failed
page keeps its previous one). A page without texts gets an empty patch, so
that every page of the chapter has its cleaned version.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Sequence

import cv2

from komapress.core.chapter import Page
from komapress.core.clean import clean_page

log = logging.getLogger("komapress")


def clean_pages(
    _model: None,
    pages: Sequence[Page],
    on_page_done: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[Page]:
    """Clean `pages` one by one (same signature as `detect_pages`: `_model`
    is unused). A failing page is logged and skipped. Returns the pages that
    failed."""
    failed: list[Page] = []
    started = time.perf_counter()
    for i, page in enumerate(pages):
        if should_stop is not None and should_stop():
            log.warning("Canceled after %d/%d page(s)", i, len(pages))
            break
        try:
            patch = clean_page(page.load_image(), page)
            ok, png = cv2.imencode(".png", cv2.cvtColor(patch, cv2.COLOR_RGBA2BGRA))
            if not ok:
                raise ValueError("PNG encoding failed")
            page.cleaned = png.tobytes()
        except Exception as exc:
            log.error("[%d/%d] %s: failed -- %s", i + 1, len(pages), page.filename, exc)
            failed.append(page)
        else:
            log.info("[%d/%d] %s: %d text(s) removed", i + 1, len(pages), page.filename, len(page.texts))
        if on_page_done is not None:
            on_page_done(i)
    log.info("Done in %.1fs", time.perf_counter() - started)
    return failed
