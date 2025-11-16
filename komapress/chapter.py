"""Chapter data: `Element` (one detection), `Page` (one image and its
elements) and `Chapter` (ordered pages of a folder), plus JSON save / load.

Coordinates are pixels of the original image file.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass
class Element:
    kind: str                                # "panel", "bubble", "text" or "sfx"
    conf: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    polygon: np.ndarray                      # (N, 2) float32

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "conf": round(self.conf, 4),
            "bbox": [round(v, 1) for v in self.bbox],
            "polygon": np.round(self.polygon, 1).tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Element:
        return cls(
            kind=data["kind"],
            conf=data["conf"],
            bbox=tuple(data["bbox"]),
            polygon=np.asarray(data["polygon"], np.float32),
        )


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

    def load_image(self) -> np.ndarray:
        """RGB pixels of the page. `fromfile` + `imdecode` instead of `imread`
        so that non-ASCII paths work."""
        data = np.fromfile(str(self.path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            raise ValueError(f"Could not decode image: '{self.path}'")
        self.height, self.width = image.shape[:2]
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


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
