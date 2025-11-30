"""Chapter data: `Element` (one detection), `Page` (one image and its
elements) and `Chapter` (ordered pages of a folder), plus JSON save / load.

Coordinates are pixels of the original image file.

[Rotated boxes]
A region rotated by the user has an `angle` (degrees, clockwise on screen,
around its center): its polygon is then the 4 corners of its box, rotated,
and `bbox` stays the axis-aligned bounds of the polygon. `frame` gives the box
before rotation (what resizing and the OCR crop work with).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass(eq=False)  # compared by identity: two equal boxes are still two regions
class Element:
    kind: str                                # "panel", "bubble", "text" or "sfx"
    conf: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    polygon: np.ndarray                      # (N, 2) float32
    source: str = "model"                    # "model" (detected) or "user" (drawn / edited)
    text: str | None = None                  # OCR result (None: not read yet)
    angle: float = 0.0                       # rotation, degrees clockwise (0: not rotated)

    @classmethod
    def from_box(cls, kind: str, x1: float, y1: float, x2: float, y2: float) -> Element:
        """Rectangle drawn by the user (confidence 1.0)."""
        return cls(kind, 1.0, (x1, y1, x2, y2), box_polygon(x1, y1, x2, y2), source="user")

    @property
    def frame(self) -> tuple[float, float, float, float]:
        """x1, y1, x2, y2 of the box before rotation (= `bbox` if not rotated)."""
        if not self.angle:
            return self.bbox
        tl, tr, _br, bl = self.polygon.astype(np.float64)  # corners from `box_polygon`
        w, h = float(np.linalg.norm(tr - tl)), float(np.linalg.norm(bl - tl))
        cx, cy = (float(v) for v in self.polygon.mean(axis=0, dtype=np.float64))
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "conf": round(self.conf, 4),
            "source": self.source,
            "bbox": [round(v, 1) for v in self.bbox],
            "polygon": np.round(self.polygon, 1).tolist(),
            "text": self.text,
            "angle": round(self.angle, 2),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Element:
        return cls(
            kind=data["kind"],
            conf=data["conf"],
            bbox=tuple(data["bbox"]),
            polygon=np.asarray(data["polygon"], np.float32),
            source=data.get("source", "model"),  # files saved before editing existed
            text=data.get("text"),
            angle=data.get("angle", 0.0),
        )


def box_polygon(x1: float, y1: float, x2: float, y2: float, angle: float = 0.0) -> np.ndarray:
    """Corners of a box, clockwise from top-left, rotated by `angle` degrees
    (clockwise on screen) around its center."""
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)
    if angle:
        center = corners.mean(axis=0)
        a = math.radians(angle)
        rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        corners = (corners - center) @ rotation.T + center
    return corners.astype(np.float32)


def polygon_bounds(polygon: np.ndarray) -> tuple[float, float, float, float]:
    """x1, y1, x2, y2 of the axis-aligned box around `polygon`."""
    (x1, y1), (x2, y2) = polygon.min(axis=0), polygon.max(axis=0)
    return float(x1), float(y1), float(x2), float(y2)


class Page:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.width = 0   # set once the image is loaded
        self.height = 0
        self.elements: list[Element] = []

    @property
    def filename(self) -> str:
        return self.path.name

    def of_kind(self, kind: str) -> list[Element]:
        return [e for e in self.elements if e.kind == kind]

    def load_image(self, gray: bool = False) -> np.ndarray:
        """Pixels of the page: RGB, or one channel if `gray` (decoded directly
        as grayscale, cheaper than converting). `fromfile` + `imdecode`
        instead of `imread` so that non-ASCII paths work."""
        data = np.fromfile(str(self.path), dtype=np.uint8)
        flags = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
        image = cv2.imdecode(data, flags) if data.size else None
        if image is None:
            raise ValueError(f"Could not decode image: '{self.path}'")
        self.height, self.width = image.shape[:2]
        return image if gray else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class Chapter:
    """An ordered collection of pages from a folder of images.
    (Only paths to images are stored, not the decoded images themselves)."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder).resolve()
        if not self.folder.is_dir():
            raise FileNotFoundError(f"Chapter folder not found: '{self.folder}'")
        files = [p for p in self.folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        self.pages = [Page(p) for p in sorted(files, key=_natural_sort_key)]

    @property
    def name(self) -> str:
        return self.folder.name

    # --------------------------------------------------------------------------
    # JSON
    # --------------------------------------------------------------------------

    def save_json(self, path: str | Path) -> None:
        data = {
            "folder": str(self.folder),
            "pages": [
                {
                    "file": page.filename,
                    "width": page.width,
                    "height": page.height,
                    "elements": [e.to_dict() for e in page.elements],
                }
                for page in self.pages
            ],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> Chapter:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        chapter = cls(data["folder"])
        by_name = {p.filename: p for p in chapter.pages}
        for entry in data["pages"]:
            page = by_name.get(entry["file"])
            if page is None:
                continue  # image removed from the folder since the run
            page.width, page.height = entry["width"], entry["height"]
            page.elements = [Element.from_dict(e) for e in entry["elements"]]
        return chapter


def _natural_sort_key(path: Path) -> list[int | str]:
    """'page2' before 'page10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.stem)]
