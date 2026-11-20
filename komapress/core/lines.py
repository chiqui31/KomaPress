"""Cut the crop of a dense text into groups of lines, its direction given.

OCR reads a few lines well and gets lost in a long text (from about 10 lines);
read by groups of lines, it comes out right. The direction (vertical columns or
horizontal lines) is given by the user: it cannot be guessed reliably over
artwork, and cuts in the wrong direction go through the glyphs.

[Ink]
Found inside the text's mask, from the tone of the thin ring around it: that
tone is the background, flooded from the ring; what it does not reach is
the text. Text with an outline ("stroked"): the flood stops at the outline
and the glyphs are the enclosed parts of the background's tone.

[Tilt]
A square-ish box is not rotated by `Box.fit`, though its text may be: the
ink is turned by up to MAX_TILT until its lines are the sharpest (largest
variance of the ink summed along them).

[Lines]
Runs of the ink summed along the lines, separated by (almost) empty gaps, or
by clear dips where lines touch. Runs much thinner than the others are
furigana or noise: not counted. The lines are shared out evenly
between groups of at most MAX_LINES, always 2 groups at least, cut at
the emptiest place between two lines.
"""

from __future__ import annotations

import cv2
import numpy as np

MAX_LINES = 5         # lines read at once
RING = 2              # pixels: width of the ring around the mask
MIN_FLOOD = 0.05      # a dark background must cover this share of the mask (else: a frame)
STROKED = 0.2         # stroked text: enclosed share of the ink above this (plain glyph holes: 3-9%)
BIG_PIECE = 4.0       # stroked text: an enclosed part this many times the median one is background
ART_SIZE = 3.0        # art line: this many times the median part both ways...
ART_FILL = 0.15       # ...and filling less than this share of its box
MAX_TILT = 15.0       # degrees
MIN_TILT = 1.0        # degrees: smaller tilts do not matter
TILT_SIDE = 300       # pixels: ink shrunk to this to search the tilt
GAP = 0.15            # ink below this share of its median: between two lines
DIP = 0.5             # touching lines: ink below this share of the peaks on both sides
THIN = 0.5            # a run thinner than this share of the others: furigana


def split_lines(gray: np.ndarray, mask: np.ndarray, vertical: bool) -> list[np.ndarray]:
    """Parts of `gray` (H, W) in reading order, `mask` (same size, non-zero
    inside the text's polygons) telling where the text is. One part, straightened,
    when fewer than two lines are found."""
    ink = _ink(gray, (mask > 0).astype(np.uint8)) * 255
    tilt = _tilt(ink, vertical)
    if abs(tilt) >= MIN_TILT:
        gray = _rotate(gray, tilt, cv2.BORDER_REPLICATE)
        ink = _rotate(ink, tilt, cv2.BORDER_CONSTANT)
    profile = _smooth(ink.sum(axis=0 if vertical else 1) / 255.0)
    cuts = _cuts(profile, _lines(profile))
    bounds = [0, *cuts, len(profile)]
    parts = [gray[:, a:b] if vertical else gray[a:b] for a, b in zip(bounds, bounds[1:])]
    return parts[::-1] if vertical else parts  # columns are read from the right


# Ink --------------------------------------------------------------------------

def _ink(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """1 on the glyphs, 0 elsewhere (see [Ink])."""
    size = 2 * RING + 1
    grown = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
    inside = mask > 0
    ring = grown & ~inside
    if not ring.any():  # the mask fills the crop
        ring = inside & (cv2.erode(mask, np.ones((3, 3), np.uint8), borderValue=0) == 0)
    if not ring.any():
        return np.zeros_like(mask)
    level, _ = cv2.threshold(gray[grown].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = gray <= level

    def flood(tone: np.ndarray) -> np.ndarray:
        """Pixels of that tone connected to the ring."""
        _, labels = cv2.connectedComponents((tone & grown).astype(np.uint8), connectivity=8)
        seeds = np.unique(labels[ring])
        return np.isin(labels, seeds[seeds > 0])

    tone = ~dark
    if dark[ring].mean() >= 0.5 and (flood(dark) & inside).sum() >= MIN_FLOOD * inside.sum():
        tone = dark
    left = grown & ~flood(tone)
    enclosed = left & tone
    if enclosed.sum() > STROKED * left.sum():
        ink = _drop_parts(enclosed, lambda w, h, fill: np.maximum(w, h) > BIG_PIECE)
    else:
        ink = left & ~tone
    return _drop_parts(ink, lambda w, h, fill: (np.minimum(w, h) > ART_SIZE) & (fill < ART_FILL)).astype(np.uint8)


def _drop_parts(ink: np.ndarray, unwanted) -> np.ndarray:
    """`ink` without the parts `unwanted(width, height, fill)` tells: sizes
    relative to the median part, share of its box a part fills."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if n <= 2:
        return ink
    w, h, area = stats[1:, 2], stats[1:, 3], stats[1:, 4]
    drop = np.flatnonzero(unwanted(w / np.median(w), h / np.median(h), area / (w * h))) + 1
    return ink & ~np.isin(labels, drop)


# Tilt -------------------------------------------------------------------------

def _rotate(image: np.ndarray, angle: float, border: int) -> np.ndarray:
    """`image` turned around its center, enlarged to keep it whole."""
    h, w = image.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w, new_h = int(h * sin + w * cos + 1), int(h * cos + w * sin + 1)
    m[:, 2] += (new_w - w) / 2, (new_h - h) / 2
    return cv2.warpAffine(image, m, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=border)


def _tilt(ink: np.ndarray, vertical: bool) -> float:
    """Angle to turn the crop by for upright lines, degrees: every degree up
    to MAX_TILT, then quarters of a degree around the best."""
    scale = min(1.0, TILT_SIDE / max(ink.shape))
    small = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    side = int(np.hypot(h, w)) + 2  # same canvas for every angle
    top, left = (side - h) // 2, (side - w) // 2
    canvas = cv2.copyMakeBorder(small, top, side - h - top, left, side - w - left,
                                cv2.BORDER_CONSTANT, value=0).astype(np.float32)

    def sharpness(angle: float) -> float:
        m = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1.0)
        return float(np.var(cv2.warpAffine(canvas, m, (side, side)).sum(axis=0 if vertical else 1)))

    by_size = lambda angles: sorted(angles, key=abs)  # the smallest of equal tilts
    best = max(by_size(np.arange(-MAX_TILT, MAX_TILT + 1)), key=sharpness)
    return float(max(by_size(np.arange(best - 0.75, best + 1, 0.25)), key=sharpness))


# Lines ------------------------------------------------------------------------

def _smooth(profile: np.ndarray) -> np.ndarray:
    return np.convolve(profile, np.ones(3) / 3, mode="same")


def _spacing(p: np.ndarray) -> int:
    """Distance between lines: first clear peak of the autocorrelation (0: none)."""
    q = p - p.mean()
    ac = np.correlate(q, q, mode="full")[len(q) - 1:]
    if ac[0] <= 0:
        return 0
    for lag in range(6, len(ac) // 2):
        if ac[lag] > 0.2 * ac[0] and ac[lag] >= max(ac[lag - 1], ac[lag + 1]):
            return lag
    return 0


def _lines(p: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of each line along the profile, end excluded (see [Lines])."""
    if not (p > 0).any():
        return []
    on = p > GAP * np.median(p[p > 0])
    spacing = _spacing(p)
    if spacing:
        near = max(3, spacing // 2)
        dips = []
        for i in range(1, len(p) - 1):
            if on[i] and p[i] <= min(p[i - 1], p[i + 1]):
                depth = p[i] / min(p[max(0, i - near):i].max(), p[i + 1:i + 1 + near].max())
                if depth < DIP:
                    dips.append((depth, i))
        taken: list[int] = []
        for _, i in sorted(dips):  # deepest first, one per line
            if all(abs(i - j) >= 0.6 * spacing for j in taken):
                taken.append(i)
        on[taken] = False
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
    runs = edges.reshape(-1, 2)
    widths = runs[:, 1] - runs[:, 0]
    usual = np.median(widths[widths >= np.median(widths)])  # not lowered by furigana
    return [(int(a), int(b)) for a, b in runs[widths >= THIN * usual]]


def _cuts(p: np.ndarray, lines: list[tuple[int, int]]) -> list[int]:
    """Where to cut the profile, for even groups of lines."""
    n = len(lines)
    if n < 2:
        return []
    groups = max(2, -(-n // MAX_LINES))
    cuts = []
    for g in range(1, groups):
        i = round(g * n / groups)
        start, end = lines[i - 1][1], lines[i][0]
        gap = p[start:end]
        empty = np.flatnonzero(np.diff(np.concatenate([[0], (gap <= gap.min()).astype(np.int8), [0]]))).reshape(-1, 2)
        a, b = max(empty, key=lambda e: e[1] - e[0])  # furigana may stand in the gap
        cuts.append(start + int(a + b) // 2)
    return cuts
