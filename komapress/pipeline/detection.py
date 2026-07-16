"""Detection loop over pages (run by the GUI in a background thread).

Progress goes to the "komapress" logger: the terminal prints it, the GUI
shows it in its console panel.

Text regions keep their mask polygons and get a box fitted to all of them
(rotated when the text is clearly tilted, see `Box.fit` in core/box.py).
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Sequence

import numpy as np

from komapress import config
from komapress.core.box import Box
from komapress.core.chapter import Page, Region, TextRegion
from komapress.ai.detector import Detection, YoloSeg

log = logging.getLogger("komapress")


def load_detector() -> YoloSeg:
    started = time.perf_counter()
    detector = YoloSeg(config.YOLO_SEG_PATH, config.CONF_THRESHOLD, config.IOU_THRESHOLD)
    log.info("Detection model loaded in %.1fs", time.perf_counter() - started)
    return detector


def detect_page(detector: YoloSeg, page: Page) -> None:
    """Replace the regions of `page` with fresh detections (assigned once,
    at the end: a failed page keeps its previous regions)."""
    regions = [_to_region(d) for d in detector.inference(page.load_image())]
    page.layout = [r for r in regions if not isinstance(r, TextRegion)]
    page.texts = [r for r in regions if isinstance(r, TextRegion)]  # detection order


def _to_region(d: Detection) -> Region:
    if d.label == "text":
        return TextRegion(d.label, d.conf, d.polygons, Box.fit(np.concatenate(d.polygons)))
    return Region(d.label, d.conf, d.polygons)


def detect_pages(
    detector: YoloSeg,
    pages: Sequence[Page],
    on_page_done: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[Page]:
    """Detect `pages` one by one. A failing page is logged and skipped.
    `on_page_done(i)` is called after page i (index in `pages`), `should_stop()`
    is checked before each page. Returns the pages that failed."""
    failed: list[Page] = []
    started = time.perf_counter()
    for i, page in enumerate(pages):
        if should_stop is not None and should_stop():
            log.warning("Canceled after %d/%d page(s)", i, len(pages))
            break
        t0 = time.perf_counter()
        try:
            detect_page(detector, page)
        except Exception as exc:
            log.error("[%d/%d] %s: failed -- %s", i + 1, len(pages), page.filename, exc)
            failed.append(page)
        else:
            counts = ", ".join(f"{len(page.of_kind(k))} {k}" for k in YoloSeg.CLASSES)
            log.info("[%d/%d] %s: %s (%.2fs)", i + 1, len(pages), page.filename, counts,
                     time.perf_counter() - t0)
        if on_page_done is not None:
            on_page_done(i)
    log.info("Done in %.1fs", time.perf_counter() - started)
    return failed
