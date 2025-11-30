"""OCR of the text boxes of pages (run by the GUI in a background thread).

[Crops]
Axis-aligned box of each text region, CROP_MARGIN pixels wider on each side,
cut from the page decoded at true resolution in grayscale. A rotated box is
straightened instead (`warpAffine` of its frame, pixels outside the page
repeat the border). A box too small to be read (MIN_CROP_LONG /
MIN_CROP_SHORT) gets an empty text.

[Batching]
Crops of several pages share a batch (OCR_BATCH_SIZE boxes per model call), so
pages with only a few boxes do not waste calls. A page gets its texts only
when all its boxes are read (all-or-nothing, like detection): a cancelled or
failed page keeps its previous texts. Cancellation is checked between batches.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import cv2
import numpy as np

from komapress import config
from komapress.ai.ocr import MangaOCR
from komapress.core.chapter import Element, Page

log = logging.getLogger("komapress")

CROP_MARGIN = 2      # pixels added around every box
MIN_CROP_LONG = 10   # longest side of a readable box, pixels
MIN_CROP_SHORT = 3   # shortest side of a readable box, pixels


def load_ocr() -> MangaOCR:
    started = time.perf_counter()
    ocr = MangaOCR(config.OCR_DIR)
    log.info("OCR model loaded in %.1fs", time.perf_counter() - started)
    return ocr


def crop_texts(page: Page) -> list[tuple[Element, np.ndarray | None]]:
    """(text region, grayscale crop) for every text region of `page`; None
    for a box too small to be read."""
    gray = page.load_image(gray=True)
    h, w = gray.shape
    crops: list[tuple[Element, np.ndarray | None]] = []
    for e in page.of_kind("text"):
        if e.angle:
            crops.append((e, _straightened(gray, e)))
            continue
        x1, y1 = math.floor(e.bbox[0]), math.floor(e.bbox[1])
        x2, y2 = math.ceil(e.bbox[2]), math.ceil(e.bbox[3])
        bw, bh = x2 - x1, y2 - y1
        if max(bw, bh) < MIN_CROP_LONG or min(bw, bh) < MIN_CROP_SHORT:
            crops.append((e, None))
            continue
        x1, y1 = max(x1 - CROP_MARGIN, 0), max(y1 - CROP_MARGIN, 0)
        x2, y2 = min(x2 + CROP_MARGIN, w), min(y2 + CROP_MARGIN, h)
        crops.append((e, gray[y1:y2, x1:x2].copy()))  # copy: the page is dropped after
    return crops


def _straightened(gray: np.ndarray, e: Element) -> np.ndarray | None:
    """Rotated box `e` cut out upright (None if too small to be read)."""
    x1, y1, x2, y2 = e.frame
    bw, bh = x2 - x1, y2 - y1
    if max(bw, bh) < MIN_CROP_LONG or min(bw, bh) < MIN_CROP_SHORT:
        return None
    w, h = math.ceil(bw) + 2 * CROP_MARGIN, math.ceil(bh) + 2 * CROP_MARGIN
    a = math.radians(e.angle)
    cos, sin = math.cos(a), math.sin(a)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    # crop pixel (u, v) -> page: rotate (u - w/2, v - h/2) by the angle, around the box center
    to_page = np.array([
        [cos, -sin, cx - cos * w / 2 + sin * h / 2],
        [sin, cos, cy - sin * w / 2 - cos * h / 2],
    ])
    return cv2.warpAffine(gray, to_page, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


@dataclass(eq=False)
class _PageJob:
    """A page waiting for all its boxes to be read."""
    index: int                                   # in `pages`
    page: Page
    texts: dict[Element, str] = field(default_factory=dict)
    remaining: int = 0                           # boxes still in the queue
    failed: bool = False


def ocr_pages(
    ocr: MangaOCR,
    pages: Sequence[Page],
    on_page_done: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    batch_size: int = config.OCR_BATCH_SIZE,
) -> list[Page]:
    """Read the text boxes of `pages`. `on_page_done(i)` is called once page i
    (index in `pages`) is finished or failed, `should_stop()` is checked
    between pages and batches. Returns the pages that failed."""
    failed: list[Page] = []
    queue: list[tuple[_PageJob, Element, np.ndarray]] = []
    n_finished = n_boxes = n_batches = 0
    started = time.perf_counter()

    def finish(job: _PageJob) -> None:
        nonlocal n_finished
        for e, text in job.texts.items():
            e.text = text  # all at once, at the end
        n_finished += 1
        log.info("[%d/%d] %s: %d text box(es)", job.index + 1, len(pages), job.page.filename,
                 len(job.texts))
        if on_page_done is not None:
            on_page_done(job.index)

    def fail(job: _PageJob, exc: Exception) -> None:
        if job.failed:
            return
        job.failed = True
        failed.append(job.page)
        log.error("[%d/%d] %s: failed -- %s", job.index + 1, len(pages), job.page.filename, exc)
        if on_page_done is not None:
            on_page_done(job.index)

    def run_batch(chunk: list[tuple[_PageJob, Element, np.ndarray]]) -> None:
        nonlocal n_boxes, n_batches
        chunk = [item for item in chunk if not item[0].failed]
        if not chunk:
            return
        try:
            texts = ocr.inference_batch([crop for _, _, crop in chunk])
        except Exception as exc:
            for job, _, _ in chunk:
                fail(job, exc)
            return
        n_boxes += len(chunk)
        n_batches += 1
        for (job, e, _), text in zip(chunk, texts):
            job.texts[e] = text
            job.remaining -= 1
            if job.remaining == 0 and not job.failed:
                finish(job)

    def stopped() -> bool:
        if should_stop is not None and should_stop():
            log.warning("Cancelled after %d/%d page(s)", n_finished, len(pages))
            return True
        return False

    for i, page in enumerate(pages):
        if stopped():
            return failed
        job = _PageJob(i, page)
        try:
            crops = crop_texts(page)
        except Exception as exc:  # unreadable image
            fail(job, exc)
            continue
        for e, crop in crops:
            if crop is None:
                job.texts[e] = ""  # too small to be read
            else:
                queue.append((job, e, crop))
                job.remaining += 1
        if job.remaining == 0:
            finish(job)  # no text box, or only unreadable ones
        while len(queue) >= batch_size:
            if stopped():
                return failed
            run_batch(queue[:batch_size])
            del queue[:batch_size]
    while queue:
        if stopped():
            return failed
        run_batch(queue[:batch_size])
        del queue[:batch_size]

    log.info("OCR done: %d box(es) in %d batch(es), %.1fs", n_boxes, n_batches,
             time.perf_counter() - started)
    return failed
