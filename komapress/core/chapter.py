"""Chapter data: `Region` / `TextRegion` (one detection), `Page` (one image
and its regions) and `Chapter` (ordered pages of a folder), plus JSON save /
load.

Coordinates are pixels of the original image file.

[Regions]
    Region       panel, bubble or sfx: a mask polygon, nothing else
    TextRegion   text: its mask polygon + a `Box` (rotated rectangle, see
                 core/box.py) that the user edits and OCR reads, + the text,
                 its confidence and its English translation
A text box drawn or edited by the user has no mask any more: its polygon is
the 4 corners of its box, and its confidence 1.0. Likewise a text typed or
confirmed by the user has the text confidence 1.0; a text read below
OCR_FLAG_CONF is doubtful until then. A translation belongs to its text: it
is cleared whenever the text changes.

[Page]
    layout   panels, bubbles and sfx: shapes only, to help ordering
    texts    text regions, in reading order (the list order IS the order)
The reading order belongs to the user: the Order step (core/order.py) sorts
`texts` from the layout, then the user may reorder them by hand. No link
between regions is kept (texts are edited freely: none could stay right).

[JSON]
A chapter is saved in its own folder, next to the images: `<folder name>.json`
by default, or the file it was loaded from. Pages are matched to the images
by file name; the images are never copied into it. On load:
    saved page, no image    warning; its regions are dropped at the next save
    image, no saved page    info; a new page without regions
    image size changed      warning when the image is first loaded (likely
                            replaced by another one with the same name); the
                            saved regions are kept as they are
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from komapress import config
from komapress.core.box import Box

log = logging.getLogger("komapress")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass(eq=False)  # compared by identity: two equal shapes are still two regions
class Region:
    kind: str           # "panel", "bubble", "sfx" ("text": TextRegion)
    conf: float
    polygon: np.ndarray  # (N, 2) float32

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """x1, y1, x2, y2 of the axis-aligned box around the polygon."""
        (x1, y1), (x2, y2) = self.polygon.min(axis=0), self.polygon.max(axis=0)
        return float(x1), float(y1), float(x2), float(y2)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "conf": round(self.conf, 4),
            "polygon": np.round(self.polygon, 1).tolist(),
        }

    @staticmethod
    def from_dict(data: dict) -> Region:
        return Region(data["kind"], data["conf"], np.asarray(data["polygon"], np.float32))


@dataclass(eq=False)
class TextRegion(Region):
    box: Box
    source: str = "model"    # "model" (detected) or "user" (drawn / edited)
    text: str | None = None  # OCR result (None: not read yet)
    text_conf: float | None = None  # OCR confidence (1.0: checked by the user)
    translation: str | None = None  # English (None: not translated yet)

    @classmethod
    def drawn(cls, box: Box) -> TextRegion:
        """Text box drawn by the user: no mask, confidence 1.0."""
        return cls("text", 1.0, box.corners(), box, source="user")

    @property
    def doubtful(self) -> bool:
        """Read below OCR_FLAG_CONF and not checked by the user yet."""
        return self.text_conf is not None and self.text_conf < config.OCR_FLAG_CONF

    def to_dict(self) -> dict:
        """No "kind": a page's `texts` hold texts only."""
        return {
            "conf": round(self.conf, 4),
            "polygon": np.round(self.polygon, 1).tolist(),
            "source": self.source,
            "box": self.box.to_dict(),
            "text": self.text,
            "text_conf": None if self.text_conf is None else round(self.text_conf, 4),
            "translation": self.translation,
        }

    @staticmethod
    def from_dict(data: dict) -> TextRegion:
        """`text_conf` and `translation` are absent from files saved before
        they existed."""
        return TextRegion("text", data["conf"], np.asarray(data["polygon"], np.float32),
                          Box.from_dict(data["box"]), data["source"], data["text"],
                          data.get("text_conf"), data.get("translation"))


class Page:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.width = 0   # set once the image is loaded
        self.height = 0
        self.layout: list[Region] = []     # see [Page]
        self.texts: list[TextRegion] = []  # reading order

    @property
    def filename(self) -> str:
        return self.path.name

    @property
    def regions(self) -> list[Region]:
        """Layout and texts together (drawing, counts)."""
        return [*self.layout, *self.texts]

    def of_kind(self, kind: str) -> list[Region]:
        return [r for r in self.regions if r.kind == kind]

    def load_image(self, gray: bool = False) -> np.ndarray:
        """Pixels of the page: RGB, or one channel if `gray` (decoded directly
        as grayscale, cheaper than converting). `fromfile` + `imdecode`
        instead of `imread` so that non-ASCII paths work."""
        data = np.fromfile(str(self.path), dtype=np.uint8)
        flags = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
        image = cv2.imdecode(data, flags) if data.size else None
        if image is None:
            raise ValueError(f"Could not decode image: '{self.path}'")
        height, width = image.shape[:2]
        if self.width and (width, height) != (self.width, self.height):
            log.warning("%s: image is %dx%d, saved as %dx%d (replaced?): its regions may not fit",
                        self.filename, width, height, self.width, self.height)
        self.height, self.width = height, width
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
        self.json_path = self.folder / f"{self.name}.json"  # see [JSON]

    @property
    def name(self) -> str:
        return self.folder.name

    # --------------------------------------------------------------------------
    # JSON
    # --------------------------------------------------------------------------

    def save_json(self) -> None:
        data = {
            "pages": [
                {
                    "file": page.filename,
                    "width": page.width,
                    "height": page.height,
                    "layout": [r.to_dict() for r in page.layout],
                    "texts": [t.to_dict() for t in page.texts],
                }
                for page in self.pages
            ],
        }
        self.json_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> Chapter:
        """The chapter of a saved JSON: the images of its folder, with the saved
        regions; it is saved back to the same file."""
        path = Path(path).resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        chapter = cls(path.parent)
        chapter.json_path = path
        by_name = {p.filename: p for p in chapter.pages}
        missing = []
        for entry in data["pages"]:
            page = by_name.pop(entry["file"], None)
            if page is None:
                missing.append(entry["file"])
                continue
            page.width, page.height = entry["width"], entry["height"]
            page.layout = [Region.from_dict(r) for r in entry["layout"]]
            page.texts = [TextRegion.from_dict(t) for t in entry["texts"]]
        if missing:
            log.warning("%d saved page(s) without image (%s): their regions are dropped at the next save",
                        len(missing), _names(missing))
        if by_name:
            log.info("%d image(s) not saved yet (%s): new pages without regions",
                     len(by_name), _names(list(by_name)))
        return chapter


def _names(files: list[str], shown: int = 3) -> str:
    """First file names of a list, for a log line."""
    return ", ".join(files[:shown]) + (", …" if len(files) > shown else "")


def _natural_sort_key(path: Path) -> list[int | str]:
    """'page2' before 'page10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.stem)]
