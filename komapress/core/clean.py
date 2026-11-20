"""Text removal from a page image (Clean step): the pixels under each text are
redrawn from their surroundings. The result is a patch: an RGBA image of the
page size, opaque on the replaced pixels only and empty (all 0) elsewhere, to
lay over the page (`apply_patch` in core/chapter.py).

[Mask]
A text's mask is its polygons (every part) grown by GROW pixels: the detector
is trained on outlines that hold the glyphs and their stroke, the growth
covers the anti-aliased edge. A text drawn by the user is masked by its box.

[Uniform fill]
A text on a uniform background has its mask filled with that background. The
background is sampled in a ring around the text (between its mask grown by
RING_IN and by RING_OUT), off the other texts, and fitted with a smooth
surface (second order in x and y, per channel), fitted again without the
worst FIT_DROP of the ring; uniform when UNIFORM_SHARE of the ring lies within
UNIFORM_DIST of the surface (largest difference over the channels, 0-255).
So white or black bubbles, smooth gradients, caption boxes and page margins
are filled exactly, in no time. Outside a bubble, the rest of the ring is
something else reaching the text (a panel border, a line of the art): the
mask pixels within STRUCTURE_NEAR of it go to LaMa, which can continue it,
instead of being flat-filled (inside, the shrunk bubble already keeps the
fill off the outline).
For a text inside a bubble (see `text_bubbles` in core/order.py), the ring and
the fill are limited to the bubble shrunk by BUBBLE_IN (`inner`). The choice
is made per pixel, not per text: the rest of the mask (on the bubble outline
or outside the bubble) goes to LaMa. The outline is never flat-filled: where
a text crosses it, LaMa redraws it from its surroundings (and from the filled
inside).

[LaMa]
The pixels left (see ai/inpainter.py) are redrawn by windows: the masks
closer than GROUP_GAP form one group, its window adds CONTEXT_RATIO of the
group's long side on each side (at least CONTEXT_MIN pixels). Every pending
mask pixel in the window is hidden from the model (no glyph of a
neighbouring text is copied back), only the group's own pixels are written.
Groups are redrawn one after the other on the page as cleaned so far.
Sizes in pixels are given for a page short side of REF_SIDE and scaled with
the page, except GROW.

[Gray snap]
LaMa may tint what it redraws on black-and-white art. A pixel is colored
when its chroma (largest minus smallest channel) is above COLOR_CHROMA: JPEG
noise on gray pages stays below it (at most 9 for 99.9% of the pixels of
125 gray test pages, a single pixel above 12). A LaMa window with no colored pixel
in what the model sees (COLOR_SHARE at most, for stray ones) gets its
redrawn pixels as gray (Rec. 601 luma). Decided per window, not per page: on
a gray page with color art (a title page), a text near the color keeps
LaMa's colors.
"""

from __future__ import annotations

import cv2
import numpy as np

from komapress.ai.inpainter import Lama
from komapress.core.chapter import Page, Region, TextRegion
from komapress.core.order import text_bubbles

GROW = 2               # text polygons grown by (page pixels, not scaled)
REF_SIDE = 1400        # page short side the sizes below are given for
BUBBLE_IN = 3          # bubble shrunk by: the flat fill stays off its outline
RING_IN = 3            # background ring inner edge: text mask grown by
RING_OUT = 12          # background ring outer edge: text mask grown by
MIN_RING_PIXELS = 50   # fewer ring pixels: no flat fill
FIT_DROP = 0.2         # share of the ring left out of the second fit
UNIFORM_DIST = 24      # ring pixel close to the surface
UNIFORM_SHARE = 0.9    # share of close ring pixels for a uniform background
STRUCTURE_NEAR = 6     # mask pixels this close to a far ring pixel: LaMa
GROUP_GAP = 24         # LaMa: masks closer than this are redrawn together
CONTEXT_RATIO = 0.35   # LaMa: window margin, share of the group's long side
CONTEXT_MIN = 64       # LaMa: smallest window margin
COLOR_CHROMA = 12      # gray snap: a pixel above this chroma is colored (0-255)
COLOR_SHARE = 0.001    # gray snap: share of colored pixels a gray window may hold


def clean_page(image: np.ndarray, page: Page, lama: Lama) -> np.ndarray:
    """Patch (H x W x 4, RGBA) removing the texts of `page` from `image` (the
    page, H x W x 3, RGB)."""
    h, w = image.shape[:2]
    s = min(h, w) / REF_SIDE
    out = image.copy()
    masks = {t: _mask((h, w), t.polygons, GROW) for t in page.texts}
    texts = np.zeros((h, w), np.uint8)
    for m in masks.values():
        texts |= m
    pending = texts.copy()  # pixels left for LaMa

    bubbles = text_bubbles(page)
    for text, mask in masks.items():
        pending &= ~_fill_uniform(image, out, mask, texts, bubbles[text], s)

    _inpaint(out, pending, lama, s)
    patch = np.dstack([out, texts])
    patch[texts == 0] = 0
    return patch


def _mask(shape: tuple[int, int], polygons: list[np.ndarray], grow: float) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32) for p in polygons], 255)
    return cv2.dilate(m, _disk(grow)) if grow > 0 else m


def _disk(radius: float) -> np.ndarray:
    r = max(1, int(round(radius)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _surface_terms(ys: np.ndarray, xs: np.ndarray, size: float) -> np.ndarray:
    y, x = ys / size - 0.5, xs / size - 0.5
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)


def _fill_uniform(image: np.ndarray, out: np.ndarray, mask: np.ndarray, texts: np.ndarray,
                  bubble: Region | None, s: float) -> np.ndarray:
    """Fill `mask` (inside a bubble: its part inside the shrunk bubble) if
    its background is uniform (see [Uniform fill]); returns the filled pixels
    (page size, 255)."""
    h, w = mask.shape
    filled = np.zeros_like(mask)
    pad = int(np.ceil(RING_OUT * s)) + 2
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return filled
    x1, y1 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
    x2, y2 = min(xs.max() + pad + 1, w), min(ys.max() + pad + 1, h)
    crop = (slice(y1, y2), slice(x1, x2))

    area = mask[crop]
    if bubble is None:
        inner = np.full_like(area, 255)
    else:
        inner = cv2.erode(_mask((h, w), bubble.polygons, 0)[crop], _disk(BUBBLE_IN * s))
    ring = cv2.dilate(area, _disk(RING_OUT * s)) & ~cv2.dilate(area, _disk(RING_IN * s))
    ring &= inner & ~cv2.dilate(texts[crop], _disk(RING_IN * s))
    target = area & inner
    if np.count_nonzero(ring) < MIN_RING_PIXELS or not target.any():
        return filled

    # Background surface, fitted twice
    src = image[crop].astype(np.float32)
    ys, xs = np.nonzero(ring)
    size = float(max(y2 - y1, x2 - x1))
    terms = _surface_terms(ys.astype(np.float32), xs.astype(np.float32), size)
    samples = src[ys, xs]
    coef = np.linalg.lstsq(terms, samples, rcond=None)[0]
    error = np.abs(samples - terms @ coef).max(axis=1)
    keep = error <= np.quantile(error, 1 - FIT_DROP)
    coef = np.linalg.lstsq(terms[keep], samples[keep], rcond=None)[0]
    error = np.abs(samples - terms @ coef).max(axis=1)
    close = error <= UNIFORM_DIST
    if close.mean() < UNIFORM_SHARE:
        return filled  # screentone, pattern, art: LaMa
    if bubble is None and not close.all():  # structure reaching the text: kept for LaMa
        far = np.zeros_like(ring)
        far[ys[~close], xs[~close]] = 255
        target &= ~cv2.dilate(far, _disk(STRUCTURE_NEAR * s))

    ty, tx = np.nonzero(target)
    background = _surface_terms(ty.astype(np.float32), tx.astype(np.float32), size) @ coef
    out[crop][ty, tx] = np.clip(background + 0.5, 0, 255).astype(np.uint8)
    filled[crop] = target
    return filled


def _inpaint(out: np.ndarray, pending: np.ndarray, lama: Lama, s: float) -> None:
    """Redraw the `pending` pixels with LaMa, group by group (see [LaMa])."""
    h, w = pending.shape
    pending = pending.copy()
    groups = cv2.dilate(pending, _disk(GROUP_GAP * s / 2))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(groups)
    for j in range(1, n):
        x, y, gw, gh = stats[j][:4]
        margin = max(int(CONTEXT_MIN * s), int(CONTEXT_RATIO * max(gw, gh)))
        window = (slice(max(y - margin, 0), min(y + gh + margin, h)),
                  slice(max(x - margin, 0), min(x + gw + margin, w)))
        own = (labels[window] == j) & (pending[window] > 0)
        if not own.any():
            continue
        redrawn = lama.inpaint(out[window], pending[window])
        if _is_gray(out[window], pending[window]):
            luma = cv2.cvtColor(redrawn, cv2.COLOR_RGB2GRAY)
            redrawn = np.repeat(luma[..., None], 3, axis=2)
        out[window][own] = redrawn[own]
        pending[window][own] = 0


def _is_gray(image: np.ndarray, hidden: np.ndarray) -> bool:
    """True if the pixels of `image` (RGB) not `hidden` are gray (see [Gray snap])."""
    visible = image[hidden == 0]
    if not len(visible):
        return False
    chroma = visible.max(axis=1).astype(np.int16) - visible.min(axis=1)
    return float(np.mean(chroma > COLOR_CHROMA)) <= COLOR_SHARE
