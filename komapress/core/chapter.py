"""Chapter data: `Region` / `TextRegion` (one detection), `Page` (one image
and its regions) and `Chapter` (ordered pages of a folder), plus JSON save /
load.

Coordinates are pixels of the original image file.

[Regions]
    Region       panel, bubble or sfx: its mask polygons, nothing else
    TextRegion   text: its mask polygons + a `Box` (rotated rectangle, see
                 core/box.py) that the user edits and OCR reads, + the text,
                 its confidence and its English translation
A mask is one polygon per part, largest first: several when the detector
found a region in distant pieces (e.g. the glyphs of one sfx). A text box
drawn or edited by the user has no mask any more: its only polygon is the 4
corners of its box, and its confidence 1.0. Likewise a text typed or
confirmed by the user has the text confidence 1.0; a text read below
OCR_FLAG_CONF is doubtful until then. A translation belongs to its text: it
is cleared whenever the text changes. The font and size chosen for a text stay
(a shout is still one).

[Page]
    layout   panels, bubbles and sfx: shapes only, to help ordering
    texts    text regions, in reading order (the list order IS the order)
The reading order belongs to the user: the Order step (core/order.py) sorts
`texts` from the layout, then the user may reorder them by hand. No link
between regions is kept (texts are edited freely: none could stay right).

[JSON]
A chapter is saved in its own folder, next to the images: `<folder name>.json`
by default, or the file it was loaded from. Pages are matched to the images
by file name; the images are never copied into it. A region's mask is saved
as `polygons` (list of parts); files saved before that have a single
`polygon`, loaded as a one-part mask. On load:
    saved page, no image    warning; its regions are dropped at the next save
    image, no saved page    info; a new page without regions
    image size changed      warning when the image is first loaded (likely
                            replaced by another one with the same name); the
                            saved regions are kept as they are

[Cleaned pages]
A page cleaned of its texts (Clean step, core/clean.py) is kept as a patch:
the PNG bytes (`Page.cleaned`) of a transparent image of the page size holding
only the replaced pixels, laid over the original to show the cleaned page. It
is saved with the chapter as `cleaned/<image file name>.png` in its folder
(CLEANED_DIR; `01.jpg` -> `01.jpg.png`, so `01.jpg` and `01.png` don't share
one), and the JSON gives its path, relative to the folder, as the `cleaned` of
the page (null: not cleaned). Only patches changed since the last save are
written, and the file of a page no longer cleaned is removed. Loading the JSON
loads them back (missing file: warning, page not cleaned). A patch is not
updated when the texts of its page change: clean it again.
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

CLEANED_DIR = "cleaned"  # see [Cleaned pages]
TYPESET_DIR = "typeset"  # PSDs exported by pipeline/typeset.py
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass(eq=False)  # compared by identity: two equal shapes are still two regions
class Region:
    kind: str           # "panel", "bubble", "sfx" ("text": TextRegion)
    conf: float
    polygons: list[np.ndarray]  # mask parts, (N, 2) float32 each, see [Regions]

    @property
    def points(self) -> np.ndarray:
        """Vertices of every part, (N, 2): for extents and box fitting."""
        return np.concatenate(self.polygons)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """x1, y1, x2, y2 of the axis-aligned box around the mask."""
        points = self.points
        (x1, y1), (x2, y2) = points.min(axis=0), points.max(axis=0)
        return float(x1), float(y1), float(x2), float(y2)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "conf": round(self.conf, 4),
            "polygons": _save_polygons(self.polygons),
        }

    @staticmethod
    def from_dict(data: dict) -> Region:
        return Region(data["kind"], data["conf"], _load_polygons(data))


@dataclass(eq=False)
class TextRegion(Region):
    box: Box
    source: str = "model"    # "model" (detected) or "user" (drawn / edited)
    text: str | None = None  # OCR result (None: not read yet)
    text_conf: float | None = None  # OCR confidence (1.0: checked by the user)
    translation: str | None = None  # English (None: not translated yet)
    font: str | None = None  # name in config.FONTS (None: the default one)
    size: int | None = None  # type size, pixels (None: automatic)

    @classmethod
    def drawn(cls, box: Box) -> TextRegion:
        """Text box drawn by the user: no mask, confidence 1.0."""
        return cls("text", 1.0, [box.corners()], box, source="user")

    @property
    def doubtful(self) -> bool:
        """Read below OCR_FLAG_CONF and not checked by the user yet."""
        return self.text_conf is not None and self.text_conf < config.OCR_FLAG_CONF

    def to_dict(self) -> dict:
        """No "kind": a page's `texts` hold texts only."""
        return {
            "conf": round(self.conf, 4),
            "polygons": _save_polygons(self.polygons),
            "source": self.source,
            "box": self.box.to_dict(),
            "text": self.text,
            "text_conf": None if self.text_conf is None else round(self.text_conf, 4),
            "translation": self.translation,
            "font": self.font,
            "size": self.size,
        }

    @staticmethod
    def from_dict(data: dict) -> TextRegion:
        """`text_conf`, `translation`, `font` and `size` are absent from files
        saved before they existed."""
        return TextRegion("text", data["conf"], _load_polygons(data),
                          Box.from_dict(data["box"]), data["source"], data["text"],
                          data.get("text_conf"), data.get("translation"),
                          data.get("font"), data.get("size"))


def _save_polygons(polygons: list[np.ndarray]) -> list:
    return [np.round(p, 1).tolist() for p in polygons]


def _load_polygons(data: dict) -> list[np.ndarray]:
    """`polygons`, or the single `polygon` of older files (see [JSON])."""
    if "polygons" in data:
        return [np.asarray(p, np.float32).reshape(-1, 2) for p in data["polygons"]]
    return [np.asarray(data["polygon"], np.float32).reshape(-1, 2)]


class Page:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.width = 0   # set once the image is loaded
        self.height = 0
        self.layout: list[Region] = []     # see [Page]
        self.texts: list[TextRegion] = []  # reading order
        self.cleaned: bytes | None = None  # PNG patch removing the texts, see [Cleaned pages]

    @property
    def filename(self) -> str:
        return self.path.name

    @property
    def cleaned_path(self) -> Path:
        """Where the patch is saved."""
        return self.path.parent / CLEANED_DIR / f"{self.filename}.png"

    @property
    def psd_path(self) -> Path:
        """Where its PSD is exported."""
        return self.path.parent / TYPESET_DIR / f"{self.path.stem}.psd"

    def load_cleaned(self, image: np.ndarray) -> np.ndarray | None:
        """Pixels of the cleaned page (RGB): the patch over `image` (the page,
        RGB). None if not cleaned, or if the patch does not fit the page."""
        patch = self.load_patch()
        return None if patch is None else apply_patch(image, patch)

    def load_patch(self) -> np.ndarray | None:
        """Pixels of the patch (RGBA). None if not cleaned, or if it does not
        fit the page (whose image must have been loaded)."""
        if self.cleaned is None:
            return None
        data = np.frombuffer(self.cleaned, np.uint8)
        patch = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
        if patch is None or patch.shape != (self.height, self.width, 4):
            log.warning("%s: its cleaned patch is unreadable or of another size: clean the page again",
                        self.filename)
            return None
        return cv2.cvtColor(patch, cv2.COLOR_BGRA2RGBA)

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


def apply_patch(image: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """Copy of `image` (RGB) with the opaque pixels of `patch` (RGBA, same size)."""
    out = image.copy()
    opaque = patch[..., 3] > 0
    out[opaque] = patch[opaque, :3]
    return out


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
        self.saved_cleaned: dict[Page, bytes | None] = {}  # patches as in their `cleaned_path`

    def save(self) -> None:
        """Write the patches, then the JSON pointing to them."""
        self._save_cleaned()
        self._save_json()

    def _save_cleaned(self) -> None:
        """Write the patches changed since the last save (see [Cleaned pages])."""
        for page in self.pages:
            if page.cleaned is self.saved_cleaned.get(page) and (
                    page.cleaned is None or page.cleaned_path.is_file()):
                continue
            if page.cleaned is None:
                page.cleaned_path.unlink(missing_ok=True)
            else:
                page.cleaned_path.parent.mkdir(exist_ok=True)
                page.cleaned_path.write_bytes(page.cleaned)
            self.saved_cleaned[page] = page.cleaned

    @property
    def name(self) -> str:
        return self.folder.name

    # --------------------------------------------------------------------------
    # JSON
    # --------------------------------------------------------------------------

    def _save_json(self) -> None:
        data = {
            "pages": [
                {
                    "file": page.filename,
                    "width": page.width,
                    "height": page.height,
                    "cleaned": None if page.cleaned is None
                    else page.cleaned_path.relative_to(self.folder).as_posix(),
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
        regions and cleaned patches; it is saved back to the same file."""
        path = Path(path).resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        chapter = cls(path.parent)
        chapter.json_path = path
        by_name = {p.filename: p for p in chapter.pages}
        missing, unclean = [], []
        for entry in data["pages"]:
            page = by_name.pop(entry["file"], None)
            if page is None:
                missing.append(entry["file"])
                continue
            page.width, page.height = entry["width"], entry["height"]
            page.layout = [Region.from_dict(r) for r in entry["layout"]]
            page.texts = [TextRegion.from_dict(t) for t in entry["texts"]]
            cleaned = entry.get("cleaned")  # absent from files saved before it existed
            if cleaned is not None:
                file = chapter.folder / cleaned
                try:
                    page.cleaned = file.read_bytes()
                except OSError:
                    unclean.append(page.filename)
                else:
                    if file == page.cleaned_path:
                        chapter.saved_cleaned[page] = page.cleaned
        if missing:
            log.warning("%d saved page(s) without image (%s): their regions are dropped at the next save",
                        len(missing), _names(missing))
        if unclean:
            log.warning("%d cleaned page(s) without patch file (%s): clean them again",
                        len(unclean), _names(unclean))
        if by_name:
            log.info("%d image(s) not saved yet (%s): new pages without regions",
                     len(by_name), _names(list(by_name)))
        return chapter


def _names(files: list[str], shown: int = 3) -> str:
    """First file names of a list, for a log line."""
    return ", ".join(files[:shown]) + (", …" if len(files) > shown else "")


def _natural_sort_key(path: Path) -> tuple[list[int | str], str]:
    """'page2' before 'page10'; same name: by extension."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.stem)], path.name
