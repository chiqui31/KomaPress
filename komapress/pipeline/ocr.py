"""OCR of the text boxes of pages (run by the GUI in a background thread).

[Crops]
The box of each text region (not its mask), CROP_MARGIN pixels wider on each
side, cut out upright (`warpAffine`: a rotated box is straightened, pixels
outside the page repeat the border) from the page decoded at true resolution
in grayscale. The model resizes it, aspect ratio kept (see ai/ocr.py).
The other texts of the page reaching into the crop (their polygons grown by
ERASE_GROW, minus this text's own polygons grown as much) are painted over
with the crop's background (median of the rest), so a box overlapping a
neighbouring text does not read it too. This text's own polygons are not
used to cut the crop: a mask cut short would lose glyphs. A box
too small to be read (MIN_CROP_LONG / MIN_CROP_SHORT) gets an empty text and
no confidence. A text read differently loses its translation.

[Batching]
Crops of several pages share a batch (OCR_BATCH_SIZE boxes per model call), so
pages with only a few boxes do not waste calls. A page gets its texts only
when all its boxes are read (all-or-nothing, like detection): a canceled or
failed page keeps its previous texts. Cancellation is checked between batches.

[One text]
`read_text` reads one text, already read or not, by groups of lines
(core/lines.py) in the direction given by the user: for a dense text the model
gets lost in. The confidence is the lowest of the groups.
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
from komapress.ai.ocr import HayaiOCR
from komapress.core.box import Box
from komapress.core.chapter import Page, TextRegion
from komapress.core.lines import split_lines

log = logging.getLogger("komapress")

CROP_MARGIN = 2      # pixels added around every box
MIN_CROP_LONG = 10   # longest side of a readable box, pixels
MIN_CROP_SHORT = 3   # shortest side of a readable box, pixels
ERASE_GROW = 3       # other texts erased from a crop: their polygons grown by (pixels)


def load_ocr() -> HayaiOCR:
    started = time.perf_counter()
    ocr = HayaiOCR(config.OCR_DIR)
    log.info("OCR model loaded in %.1fs", time.perf_counter() - started)
    return ocr


def crop_texts(page: Page) -> list[tuple[TextRegion, np.ndarray | None]]:
    """(text region, grayscale crop) for every text region of `page`; None
    for a box too small to be read."""
    gray = page.load_image(gray=True)
    out: list[tuple[TextRegion, np.ndarray | None]] = []
    for r in page.texts:
        out.append((r, _crop_text(gray, page, r)))
    return out


def _crop_text(gray: np.ndarray, page: Page, region: TextRegion) -> np.ndarray | None:
    """Crop of one text of `page`, the other texts erased from it."""
    crop = _crop(gray, region.box)
    if crop is not None:
        others = [p for t in page.texts if t is not region for p in t.polygons]
        _erase_others(crop, region.box, region.polygons, others)
    return crop


def _to_page(box: Box) -> tuple[np.ndarray, int, int]:
    """Affine map crop pixel (u, v) -> page pixel, and the crop size."""
    w, h = math.ceil(box.w) + 2 * CROP_MARGIN, math.ceil(box.h) + 2 * CROP_MARGIN
    a = math.radians(box.angle)
    cos, sin = math.cos(a), math.sin(a)
    # (u - w/2, v - h/2) rotated by the angle, around the box center
    return np.array([
        [cos, -sin, box.cx - cos * w / 2 + sin * h / 2],
        [sin, cos, box.cy - sin * w / 2 - cos * h / 2],
    ]), w, h


def _crop(gray: np.ndarray, box: Box) -> np.ndarray | None:
    """`box` cut out upright, CROP_MARGIN pixels wider on each side (None if
    too small to be read)."""
    if max(box.w, box.h) < MIN_CROP_LONG or min(box.w, box.h) < MIN_CROP_SHORT:
        return None
    to_page, w, h = _to_page(box)
    return cv2.warpAffine(gray, to_page, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _mask(polygons: list[np.ndarray], box: Box, shape: tuple[int, ...]) -> np.ndarray:
    """255 inside the polygons (page coordinates), in the crop of `box`."""
    to_crop = cv2.invertAffineTransform(_to_page(box)[0])
    m = np.zeros(shape, np.uint8)
    pts = [np.round(cv2.transform(p.reshape(-1, 1, 2).astype(np.float64), to_crop)).astype(np.int32)
           for p in polygons]
    cv2.fillPoly(m, pts, 255)
    return m


def _erase_others(crop: np.ndarray, box: Box, own: list[np.ndarray],
                  others: list[np.ndarray]) -> None:
    """Paint the `others` polygons (page coordinates) reaching into `crop`
    (cut from `box`) with its background, off the `own` ones (see [Crops])."""
    if not others:
        return

    def mask(polygons: list[np.ndarray]) -> np.ndarray:
        m = _mask(polygons, box, crop.shape)
        size = 2 * ERASE_GROW + 1
        return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))

    other = mask(others)
    if not other.any():
        return
    keep = mask(own) if own else np.zeros_like(other)
    erase = (other > 0) & (keep == 0)
    rest = crop[(other == 0) & (keep == 0)]
    if erase.any():
        crop[erase] = np.median(rest) if rest.size else 255


def read_text(ocr: HayaiOCR, page: Page, region: TextRegion, vertical: bool) -> None:
    """Read one text of `page` by groups of lines (see [One text]). A
    text read differently loses its translation."""
    crop = _crop_text(page.load_image(gray=True), page, region)
    if crop is None:
        log.warning("Text box too small to be read")
        return
    parts = split_lines(crop, _mask(region.polygons, region.box, crop.shape), vertical)
    if len(parts) == 1:
        log.info("No separate %s found: read as a whole", "columns" if vertical else "lines")
    readings = ocr.inference_batch(parts)
    text, conf = "".join(r.text for r in readings), min(r.conf for r in readings)
    before = "not read" if region.text_conf is None else f"{region.text_conf:.2f}"
    log.info("Read in %d part(s), confidence %s -> %.2f%s", len(parts), before, conf,
             ", same text" if text == region.text else "")
    if text != region.text:
        region.translation = None  # it translated the previous text
    region.text, region.text_conf = text, conf


@dataclass(eq=False)
class _PageJob:
    """A page waiting for all its boxes to be read."""
    index: int                                   # in `pages`
    page: Page
    texts: dict[TextRegion, tuple[str, float | None]] = field(default_factory=dict)  # text, conf
    remaining: int = 0                           # boxes still in the queue
    failed: bool = False


def ocr_pages(
    ocr: HayaiOCR,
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
