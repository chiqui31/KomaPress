"""OCR of the text boxes of pages (run by the GUI in a background thread).

[Crops]
The box of each text region (not its mask), CROP_MARGIN pixels wider on each
side, cut out upright (`warpAffine`: a rotated box is straightened, pixels
outside the page repeat the border) from the page decoded at true resolution
in grayscale. The model then stretches the crop to its input square. A box
too small to be read (MIN_CROP_LONG / MIN_CROP_SHORT) gets an empty text and
no confidence. A text read differently loses its translation.

[Batching]
Crops of several pages share a batch (OCR_BATCH_SIZE boxes per model call), so
pages with only a few boxes do not waste calls. A page gets its texts only
when all its boxes are read (all-or-nothing, like detection): a canceled or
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
from komapress.core.box import Box
from komapress.core.chapter import Page, TextRegion

log = logging.getLogger("komapress")

CROP_MARGIN = 2      # pixels added around every box
MIN_CROP_LONG = 10   # longest side of a readable box, pixels
MIN_CROP_SHORT = 3   # shortest side of a readable box, pixels


def load_ocr() -> MangaOCR:
    started = time.perf_counter()
    ocr = MangaOCR(config.OCR_DIR)
    log.info("OCR model loaded in %.1fs", time.perf_counter() - started)
    return ocr


def crop_texts(page: Page) -> list[tuple[TextRegion, np.ndarray | None]]:
    """(text region, grayscale crop) for every text region of `page`; None
    for a box too small to be read."""
    gray = page.load_image(gray=True)
    return [(r, _crop(gray, r.box)) for r in page.texts]


def _crop(gray: np.ndarray, box: Box) -> np.ndarray | None:
    """`box` cut out upright, CROP_MARGIN pixels wider on each side (None if
    too small to be read)."""
    if max(box.w, box.h) < MIN_CROP_LONG or min(box.w, box.h) < MIN_CROP_SHORT:
        return None
    w, h = math.ceil(box.w) + 2 * CROP_MARGIN, math.ceil(box.h) + 2 * CROP_MARGIN
    a = math.radians(box.angle)
    cos, sin = math.cos(a), math.sin(a)
    # crop pixel (u, v) -> page: (u - w/2, v - h/2) rotated by the angle, around the box center
    to_page = np.array([
        [cos, -sin, box.cx - cos * w / 2 + sin * h / 2],
        [sin, cos, box.cy - sin * w / 2 - cos * h / 2],
    ])
    return cv2.warpAffine(gray, to_page, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


@dataclass(eq=False)
class _PageJob:
    """A page waiting for all its boxes to be read."""
    index: int                                   # in `pages`
    page: Page
    texts: dict[TextRegion, tuple[str, float | None]] = field(default_factory=dict)  # text, conf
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
    queue: list[tuple[_PageJob, TextRegion, np.ndarray]] = []
    n_finished = n_boxes = n_batches = 0
    started = time.perf_counter()

    def finish(job: _PageJob) -> None:
        nonlocal n_finished
        for e, (text, conf) in job.texts.items():
            if text != e.text:
                e.translation = None  # it translated the previous text
            e.text, e.text_conf = text, conf  # all at once, at the end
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

    def run_batch(chunk: list[tuple[_PageJob, TextRegion, np.ndarray]]) -> None:
        nonlocal n_boxes, n_batches
        chunk = [item for item in chunk if not item[0].failed]
        if not chunk:
            return
        try:
            readings = ocr.inference_batch([crop for _, _, crop in chunk])
        except Exception as exc:
            for job, _, _ in chunk:
                fail(job, exc)
            return
        n_boxes += len(chunk)
        n_batches += 1
        for (job, e, _), reading in zip(chunk, readings):
            job.texts[e] = reading
            job.remaining -= 1
            if job.remaining == 0 and not job.failed:
                finish(job)

    def stopped() -> bool:
        if should_stop is not None and should_stop():
            log.warning("Canceled after %d/%d page(s)", n_finished, len(pages))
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
                job.texts[e] = ("", None)  # too small to be read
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
