"""Rotated box of a text region: center, size and angle, page pixels.

The box is what the user selects and edits, and what OCR reads (straightened
back to upright). The angle is in degrees, clockwise on screen, around the
center; 0 for an axis-aligned box.

[Fit]
`Box.fit(polygon)` boxes a detected text mask: the smallest rectangle around
it (`cv2.minAreaRect`) when the text is clearly tilted, otherwise the
axis-aligned box around it:
    - angle folded into -45..45°: a box turned by 60° is the same rectangle
      as one turned by -30° with its sides swapped, and nothing tells a tilted
      column from a lying one past 45° (the closest to upright is chosen)
    - |angle| >= FIT_MIN_ANGLE: smaller tilts are mask noise, and OCR reads
      them anyway
    - long side >= FIT_MIN_ASPECT x short side: any angle fits a square-ish
      blob about as well
    - rotated box area <= FIT_MAX_AREA x axis-aligned box area: rotating must
      actually fit tighter
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

FIT_MIN_ANGLE = 5.0   # degrees
FIT_MIN_ASPECT = 1.5  # long side / short side
FIT_MAX_AREA = 0.92   # rotated box area / axis-aligned box area


@dataclass(frozen=True)  # immutable: edits replace the box (undo keeps the old one)
class Box:
    cx: float
    cy: float
    w: float
    h: float
    angle: float = 0.0

    @classmethod
    def from_rect(cls, x1: float, y1: float, x2: float, y2: float, angle: float = 0.0) -> Box:
        """Box whose unrotated rectangle is (x1, y1, x2, y2), turned by `angle`."""
        return cls((x1 + x2) / 2, (y1 + y2) / 2, abs(x2 - x1), abs(y2 - y1), angle)

    @classmethod
    def around(cls, polygon: np.ndarray) -> Box:
        """Axis-aligned box around `polygon`."""
        (x1, y1), (x2, y2) = polygon.min(axis=0), polygon.max(axis=0)
        return cls.from_rect(float(x1), float(y1), float(x2), float(y2))

    @classmethod
    def fit(cls, polygon: np.ndarray) -> Box:
        """Box of a detected text mask (see [Fit])."""
        straight = cls.around(polygon)
        if len(polygon) < 3:
            return straight
        (cx, cy), (w, h), angle = cv2.minAreaRect(polygon.astype(np.float32))
        while angle > 45:   # fold into -45..45 (OpenCV versions differ in range)
            angle -= 90
            w, h = h, w
        while angle <= -45:
            angle += 90
            w, h = h, w
        if (abs(angle) < FIT_MIN_ANGLE or max(w, h) < FIT_MIN_ASPECT * min(w, h)
                or w * h > FIT_MAX_AREA * straight.w * straight.h):
            return straight
        return cls(float(cx), float(cy), float(w), float(h), float(angle))

    @property
    def rect(self) -> tuple[float, float, float, float]:
        """x1, y1, x2, y2 of the box before rotation."""
        return self.cx - self.w / 2, self.cy - self.h / 2, self.cx + self.w / 2, self.cy + self.h / 2

    def corners(self) -> np.ndarray:
        """(4, 2) float32 corners, clockwise from top-left (before rotation)."""
        x1, y1, x2, y2 = self.rect
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)
        if self.angle:
            a = math.radians(self.angle)
            rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            corners = (corners - (self.cx, self.cy)) @ rotation.T + (self.cx, self.cy)
        return corners.astype(np.float32)

    def bounds(self) -> tuple[float, float, float, float]:
        """x1, y1, x2, y2 of the axis-aligned box around the (rotated) box."""
        if not self.angle:
            return self.rect
        corners = self.corners()
        (x1, y1), (x2, y2) = corners.min(axis=0), corners.max(axis=0)
        return float(x1), float(y1), float(x2), float(y2)

    def extended(self, points: np.ndarray) -> Box:
        """Box grown, at the same angle, to hold `points` (N, 2); itself when
        it already does (within half a pixel)."""
        a = math.radians(self.angle)
        rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        local = (points.astype(np.float64) - (self.cx, self.cy)) @ rotation  # along the box's sides
        half = np.array([self.w / 2, self.h / 2])
        low, high = local.min(axis=0), local.max(axis=0)
        low = np.where(low < -half - 0.5, low, -half)
        high = np.where(high > half + 0.5, high, half)
        if (low == -half).all() and (high == half).all():
            return self
        cx, cy = rotation @ ((low + high) / 2) + (self.cx, self.cy)
        w, h = high - low
        return Box(float(cx), float(cy), float(w), float(h), self.angle)

    def translated(self, dx: float, dy: float) -> Box:
        return Box(self.cx + dx, self.cy + dy, self.w, self.h, self.angle)

    def rotated(self, angle: float) -> Box:
        return Box(self.cx, self.cy, self.w, self.h, angle)

    def to_dict(self) -> dict:
        return {
            "center": [round(self.cx, 1), round(self.cy, 1)],
            "size": [round(self.w, 1), round(self.h, 1)],
            "angle": round(self.angle, 2),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Box:
        (cx, cy), (w, h) = data["center"], data["size"]
        return cls(cx, cy, w, h, data.get("angle", 0.0))
