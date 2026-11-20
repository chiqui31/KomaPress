"""Edits of a region's mask (its polygons, see core/chapter.py): brush, grow.

paint(polygons, stroke, radius, erase) -> the new polygons: the mask with a
stroke of round dabs of `radius` along `stroke` (page pixels) added to it, or
taken out of it when `erase`.
grow(polygons, pixels, shape) -> the new polygons: the outline of every part
moved outwards by `pixels` (inwards when negative), inside the page.

The mask is drawn in a window around the polygons (and the stroke), edited,
then its outline traced back into polygons, largest part first.
Every part is kept, however small (the user drew it); holes are not (a mask
is outer outlines only): erasing the middle of a part leaves it whole.
Painting far from the mask adds a separate part. Growing joins the parts that
touch, shrinking drops the ones that vanish: one does not exactly undo the
other.
"""

from __future__ import annotations

import cv2
import numpy as np

MIN_PART_PIXELS = 4  # smaller parts: leftovers of an erased edge, dropped


def paint(polygons: list[np.ndarray], stroke: list[tuple[float, float]], radius: float,
          erase: bool) -> list[np.ndarray]:
    """New polygons (float32 (N, 2) each, largest first); [] when everything
    was erased."""
    r = max(1, round(radius))
    points = np.asarray(stroke, np.float32).reshape(-1, 2)
    every = np.concatenate([*polygons, points]) if polygons else points
    x1, y1 = np.floor(every.min(axis=0)).astype(int) - r - 2
    x2, y2 = np.ceil(every.max(axis=0)).astype(int) + r + 2
    origin = np.array([x1, y1], np.float32)

    mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
    if polygons:
        cv2.fillPoly(mask, [np.round(p - origin).astype(np.int32) for p in polygons], 1)
    value = 0 if erase else 1
    dabs = np.round(points - origin).astype(np.int32)
    for a, b in zip(dabs, dabs[1:]):
        cv2.line(mask, tuple(map(int, a)), tuple(map(int, b)), value, 2 * r, cv2.LINE_8)
    for p in dabs:  # round ends (and a single click)
        cv2.circle(mask, tuple(map(int, p)), r, value, -1)

    return _trace(mask, origin, cv2.CHAIN_APPROX_TC89_L1)


def grow(polygons: list[np.ndarray], pixels: int, shape: tuple[int, int]) -> list[np.ndarray]:
    """New polygons, `pixels` larger on every side (negative: smaller), kept
    inside the page (`shape`: height, width); [] when nothing is left."""
    r = abs(pixels)
    every = np.concatenate(polygons)
    x1, y1 = np.floor(every.min(axis=0)).astype(int) - r - 2
    x2, y2 = np.ceil(every.max(axis=0)).astype(int) + r + 3
    origin = np.array([x1, y1], np.float32)

    mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
    cv2.fillPoly(mask, [np.round(p - origin).astype(np.int32) for p in polygons], 1)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    if pixels > 0:
        mask = cv2.dilate(mask, disk)
        h, w = shape
        mask[:max(0, -y1)] = 0
        mask[:, :max(0, -x1)] = 0
        mask[max(0, h - y1):] = 0
        mask[:, max(0, w - x1):] = 0
    else:
        mask = cv2.erode(mask, disk)
    # Exact outline: a simplified one would drift by about a pixel at each step
    return _trace(mask, origin, cv2.CHAIN_APPROX_SIMPLE)


def _trace(mask: np.ndarray, origin: np.ndarray, method: int) -> list[np.ndarray]:
    """Outer outlines of the mask's parts, in page coordinates."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, method)
    parts = sorted((c for c in contours if len(c) >= 3 and cv2.contourArea(c) >= MIN_PART_PIXELS),
                   key=cv2.contourArea, reverse=True)
    return [c.reshape(-1, 2).astype(np.float32) + origin for c in parts]
