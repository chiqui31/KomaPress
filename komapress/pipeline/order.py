"""Reading order over pages (run by the GUI in a background thread, like the
other steps, though it needs no model and takes milliseconds per page).

Sorts the texts of each page (`Page.texts`), see core/order.py.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Sequence

from komapress.core.chapter import Page
from komapress.core.order import order_page

log = logging.getLogger("komapress")


def order_pages(
    _model: None,
    pages: Sequence[Page],
    on_page_done: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[Page]:
    """Order `pages` one by one (same signature as `detect_pages`: `_model`
    is unused). A failing page is logged and skipped. Returns the pages that
    failed."""
    failed: list[Page] = []
    started = time.perf_counter()
    for i, page in enumerate(pages):
        if should_stop is not None and should_stop():
            log.warning("Cancelled after %d/%d page(s)", i, len(pages))
            break
        try:
            order_page(page)
        except Exception as exc:
            log.error("[%d/%d] %s: failed -- %s", i + 1, len(pages), page.filename, exc)
            failed.append(page)
        else:
            log.info("[%d/%d] %s: %d text(s) ordered", i + 1, len(pages), page.filename, len(page.texts))
        if on_page_done is not None:
            on_page_done(i)
    log.info("Done in %.2fs", time.perf_counter() - started)
    return failed
