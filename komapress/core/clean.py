"""Text removal from a page image (Clean step): each text region is replaced by
its surrounding background. The result is a patch: an RGBA image of the page
size, opaque on the replaced pixels only and empty (all 0) elsewhere, to lay
over the page (`apply_patch` in core/chapter.py).

[Background]
Sampled in a ring around the text: between its polygon grown by RING_IN and
by RING_OUT. For a text inside a bubble (see `text_bubbles` in
core/order.py), the ring is clipped to the bubble shrunk by BUBBLE_IN, so the
bubble outline is never sampled (unless too few pixels are left:
MIN_RING_PIXELS). The background is a smooth surface fitted to the ring
(second order in x and y, per channel), fitted again without the worst
FIT_DROP of the ring (strokes of nearby art). It is uniform when UNIFORM_SHARE
of the ring lies within UNIFORM_DIST of the surface.

[Fill]
    uniform     the text area (polygon grown by RING_IN) <- the surface
    otherwise   OpenCV Telea inpainting of the glyph pixels: pixels of the
                text area farther than GLYPH_DIST from the surface, grown by
                GLYPH_GROW
Inside a bubble, the fill stays off the bubble outline (BUBBLE_IN on each
side of it), except where the text polygon itself leaves the bubble.
Distances: largest difference over the channels, 0-255. Sizes are pixels at a
page short side of REF_SIDE, scaled with the page.

[Order]
Texts are processed one by one, each in a crop around it, sampling the
original image and writing the patch.
"""

from __future__ import annotations

import cv2
import numpy as np

from komapress.core.chapter import Page, Region, TextRegion
from komapress.core.order import text_bubbles

REF_SIDE = 1400        # page short side the sizes below are given for
RING_IN = 3            # ring inner edge: text polygon grown by
RING_OUT = 12          # ring outer edge: text polygon grown by
BUBBLE_IN = 4          # bubble shrunk by (ring), band kept off its outline (fill)
MIN_RING_PIXELS = 50   # a clipped ring smaller than this is not clipped
FIT_DROP = 0.2         # share of the ring left out of the second fit
UNIFORM_DIST = 24      # ring pixel close to the surface
UNIFORM_SHARE = 0.9    # share of close ring pixels for a uniform background
GLYPH_DIST = 48        # glyph pixel: farther from the surface
GLYPH_GROW = 2         # glyph pixels grown by (anti-aliasing)
TELEA_RADIUS = 3       # Telea neighborhood


def clean_page(image: np.ndarray, page: Page) -> np.ndarray:
    """Patch (H x W x 4, RGBA) removing the texts of `page` from `image` (the
    page, H x W x 3, RGB)."""
    out = image.copy()
    changed = np.zeros(image.shape[:2], np.uint8)  # 255: replaced pixel
    s = min(image.shape[:2]) / REF_SIDE
    bubbles = text_bubbles(page)
    for text in page.texts:
        _clean_text(image, out, changed, text, bubbles[text], s)
    patch = np.dstack([out, changed])
    patch[changed == 0] = 0
    return patch


def _disk(radius: float) -> np.ndarray:
    r = max(1, int(round(radius)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _surface_terms(ys: np.ndarray, xs: np.ndarray, size: float) -> np.ndarray:
    y, x = ys / size - 0.5, xs / size - 0.5
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)


def _clean_text(image: np.ndarray, out: np.ndarray, changed: np.ndarray, text: TextRegion,
                bubble: Region | None, s: float) -> None:
    h, w = image.shape[:2]
    pad = int(np.ceil((RING_OUT + BUBBLE_IN) * s)) + TELEA_RADIUS + 2
    x1, y1 = np.floor(text.polygon.min(axis=0)).astype(int) - pad
    x2, y2 = np.ceil(text.polygon.max(axis=0)).astype(int) + pad
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        return  # outside the page
    crop = (slice(y1, y2), slice(x1, x2))
    src = image[crop].astype(np.float32)
    origin = np.array([x1, y1], np.float32)

    def mask(polygon: np.ndarray) -> np.ndarray:
        m = np.zeros((y2 - y1, x2 - x1), np.uint8)
        cv2.fillPoly(m, [np.round(polygon - origin).astype(np.int32)], 255)
        return m

    area = mask(text.polygon)
    grown = cv2.dilate(area, _disk(RING_IN * s))
    ring = cv2.dilate(area, _disk(RING_OUT * s)) & ~grown
    allowed = np.full_like(area, 255)
    if bubble is not None:
        b = mask(bubble.polygon)
        inner = cv2.erode(b, _disk(BUBBLE_IN * s))
        if np.count_nonzero(ring & inner) >= MIN_RING_PIXELS:
            ring &= inner
        allowed = ~(cv2.dilate(b, _disk(BUBBLE_IN * s)) & ~inner) | (area & ~b)
    if np.count_nonzero(ring) < 6:
        return  # nothing to sample (text covering its whole crop)

    # Background surface, fitted twice (see [Background])
    ys, xs = np.nonzero(ring)
    size = float(max(y2 - y1, x2 - x1))
    terms = _surface_terms(ys.astype(np.float32), xs.astype(np.float32), size)
    samples = src[ys, xs]
    coef = np.linalg.lstsq(terms, samples, rcond=None)[0]
    error = np.abs(samples - terms @ coef).max(axis=1)
    keep = error <= np.quantile(error, 1 - FIT_DROP)
    coef = np.linalg.lstsq(terms[keep], samples[keep], rcond=None)[0]
    error = np.abs(samples - terms @ coef).max(axis=1)
    gy, gx = np.mgrid[0:y2 - y1, 0:x2 - x1].astype(np.float32)
    background = _surface_terms(gy, gx, size) @ coef

    target = out[crop]
    if (error <= UNIFORM_DIST).mean() >= UNIFORM_SHARE:
        replaced = grown & allowed
        fill = replaced > 0
        target[fill] = np.clip(background[fill], 0, 255).astype(np.uint8)
    else:
        far = (np.abs(src - background).max(axis=2) > GLYPH_DIST).astype(np.uint8) * 255
        replaced = cv2.dilate(far & grown, _disk(GLYPH_GROW * s)) & grown & allowed
        target[:] = cv2.inpaint(np.ascontiguousarray(target), replaced, TELEA_RADIUS * s, cv2.INPAINT_TELEA)
    changed[crop] |= replaced
