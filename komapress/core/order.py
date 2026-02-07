"""Reading order of a page's texts (`Page.texts`, see core/chapter.py),
from its layout. A hierarchy of the regions is built to sort, then dropped:
only the order of the texts is kept.

[Containers]
A region is inside a container when at least THRESH of its mask lies in the
container's mask (intersection / own area, rasterised); among several, the
tightest one (smallest area) wins.
    texts, sfx   -> bubble, else panel, else root
    bubbles      -> panel, else root (empty bubbles too: harmless for reading)

[Fake panels]
A missed panel would break the layout of the whole page: any hole of the inner
page (FAKE_MARGIN left out on each side) not covered by a panel, larger than
FAKE_MIN_AREA of it, acts as a panel while ordering.

[Ordering]
1. Panels (fake ones included) and the regions outside any panel together:
   recursive X-Y cut (a side note between two panels is read between them).
2. Content of each panel (bubbles, texts, sfx together), then of each bubble:
   recursive X-Y cut.
The texts, read depth-first, give the order.

[X-Y cut]
Split the regions in two by a horizontal (top part first) or vertical (right
part first) line, then each part again. A "clean" line crosses no region (a
gutter) and is preferred; otherwise the line cutting the least area. Regions
no line can split: top to bottom, then right to left.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from komapress.core.chapter import Page, Region, TextRegion

THRESH = 0.5          # fraction of a region inside its container
RASTER_RES = 64       # containment raster: pixels along the region's longest side
FAKE_MARGIN = 0.1     # fake panels: page margin ignored, fraction of width / height
FAKE_MIN_AREA = 0.1   # fake panels: smallest hole, fraction of the inner page area
EPSILON = 1e-6


@dataclass(eq=False)
class _Node:
    """A region (None: fake panel) and its geometry while ordering."""
    region: Region | None
    polygon: np.ndarray
    bbox: tuple[float, float, float, float] = (0, 0, 0, 0)
    area: float = 0.0
    centroid: tuple[float, float] = (0, 0)
    children: list[_Node] = field(default_factory=list)

    def __post_init__(self) -> None:
        (x1, y1), (x2, y2) = self.polygon.min(axis=0), self.polygon.max(axis=0)
        self.bbox = float(x1), float(y1), float(x2), float(y2)
        m = cv2.moments(self.polygon.astype(np.float32))
        if m["m00"] > EPSILON:
            self.area = float(m["m00"])
            self.centroid = float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"])
        else:  # degenerate polygon: its bounding box
            self.area = (x2 - x1) * (y2 - y1)
            self.centroid = (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def kind(self) -> str:
        return self.region.kind if self.region is not None else "panel"


def order_page(page: Page) -> None:
    """Sort `page.texts` in reading order (see the module docstring)."""
    texts = [t for n in _xy_cut(tree(page)) for t in _texts(n)]
    page.texts = texts  # assigned once: the GUI may draw the page meanwhile


def tree(page: Page) -> list[_Node]:
    """Top level of the hierarchy (see [Containers]): panels, fake ones
    included, and the regions outside any panel, each holding its content."""
    nodes = [_Node(r, r.polygon) for r in page.regions]
    panels = [n for n in nodes if n.kind == "panel"]
    panels += [_Node(None, p) for p in _fake_panels(page, panels)]
    bubbles = [n for n in nodes if n.kind == "bubble"]

    free: list[_Node] = []
    for n in nodes:
        if n.kind in ("text", "sfx"):
            container = _best_container(n, bubbles) or _best_container(n, panels)
        elif n.kind == "bubble":
            container = _best_container(n, panels)
        else:
            continue  # panels are roots
        (container.children if container is not None else free).append(n)

    return panels + free


def _texts(node: _Node) -> list[TextRegion]:
    """Texts of `node` and its content, in reading order."""
    texts = [node.region] if isinstance(node.region, TextRegion) else []
    for child in _xy_cut(node.children):
        texts += _texts(child)
    return texts


# ------------------------------------------------------------------------------
# Containers
# ------------------------------------------------------------------------------

def _containment(container: _Node, element: _Node) -> float:
    """Fraction of `element` inside `container`, both rasterised on the
    element's bounding box (RASTER_RES pixels along its longest side)."""
    cb, eb = container.bbox, element.bbox
    if cb[2] <= eb[0] or eb[2] <= cb[0] or cb[3] <= eb[1] or eb[3] <= cb[1]:
        return 0.0  # bounding boxes apart
    x1, y1, x2, y2 = eb
    scale = RASTER_RES / max(x2 - x1, y2 - y1, EPSILON)
    size = (max(int((y2 - y1) * scale) + 1, 2), max(int((x2 - x1) * scale) + 1, 2))
    origin = np.array([x1, y1], np.float32)

    def mask(polygon: np.ndarray) -> np.ndarray:
        m = np.zeros(size, np.uint8)
        cv2.fillPoly(m, [((polygon - origin) * scale).astype(np.int32)], 1)
        return m

    inside = mask(element.polygon)
    area = int(inside.sum())
    if area == 0:
        return 0.0
    return int(np.logical_and(inside, mask(container.polygon)).sum()) / area


def _best_container(element: _Node, candidates: list[_Node]) -> _Node | None:
    """Tightest candidate holding at least THRESH of `element`."""
    holding = [c for c in candidates if c is not element and _containment(c, element) >= THRESH]
    return min(holding, key=lambda c: c.area, default=None)


def _fake_panels(page: Page, panels: list[_Node]) -> list[np.ndarray]:
    """Polygons of the inner page areas no panel covers (see [Fake panels])."""
    w, h = page.width, page.height
    if not w or not h:
        return []  # size unknown (image never loaded)
    x1, y1 = int(FAKE_MARGIN * w), int(FAKE_MARGIN * h)
    x2, y2 = int((1 - FAKE_MARGIN) * w), int((1 - FAKE_MARGIN) * h)
    holes = np.zeros((h, w), np.uint8)
    cv2.rectangle(holes, (x1, y1), (x2, y2), 255, -1)
    for p in panels:
        cv2.fillPoly(holes, [p.polygon.astype(np.int32)], 0)
    contours, _ = cv2.findContours(holes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = FAKE_MIN_AREA * (x2 - x1) * (y2 - y1)
    return [c.reshape(-1, 2).astype(np.float32) for c in contours
            if len(c) >= 3 and cv2.contourArea(c) > min_area]


# ------------------------------------------------------------------------------
# Recursive X-Y cut
# ------------------------------------------------------------------------------

@dataclass
class _Split:
    pivot: float
    horizontal: bool   # horizontal line: top part first; vertical: right part first
    cut_area: float    # area of the regions the line crosses (0: clean)


def _xy_cut(nodes: list[_Node]) -> list[_Node]:
    """`nodes` in reading order (see [X-Y cut])."""
    if len(nodes) < 2:
        return list(nodes)
    split = _pick(_find_split(nodes, True), _find_split(nodes, False))
    if split is None:
        return sorted(nodes, key=lambda n: (n.bbox[1], -n.bbox[2]))  # top, then right
    first, second = _apply(nodes, split)
    return _xy_cut(first) + _xy_cut(second)


def _apply(nodes: list[_Node], split: _Split) -> tuple[list[_Node], list[_Node]]:
    """(first part, second part), by centroid."""
    first, second = [], []
    for n in nodes:
        cx, cy = n.centroid
        (first if (cy < split.pivot if split.horizontal else cx > split.pivot) else second).append(n)
    return first, second


def _cut_area(n: _Node, split: _Split) -> float:
    """Area of `n` on the smaller side of the line (0 if not crossed)."""
    x1, y1, x2, y2 = n.bbox
    lo, hi = (y1, y2) if split.horizontal else (x1, x2)
    if not lo < split.pivot < hi:
        return 0.0
    return (x2 - x1 if split.horizontal else y2 - y1) * min(split.pivot - lo, hi - split.pivot)


def _find_split(nodes: list[_Node], horizontal: bool) -> _Split | None:
    """First clean line (lowest y / x), else the one cutting the least area;
    lines between two consecutive region edges, splitting `nodes` in two."""
    a, b = (1, 3) if horizontal else (0, 2)
    edges = sorted({n.bbox[a] for n in nodes} | {n.bbox[b] for n in nodes})
    candidates = []
    for lo, hi in zip(edges, edges[1:]):
        split = _Split((lo + hi) / 2, horizontal, 0.0)
        first, second = _apply(nodes, split)
        if not first or not second:
            continue
        split.cut_area = sum(_cut_area(n, split) for n in nodes)
        if split.cut_area < EPSILON:
            return split
        candidates.append(split)
    return min(candidates, key=lambda s: s.cut_area, default=None)


def _pick(h: _Split | None, v: _Split | None) -> _Split | None:
    """Clean line first (vertical if both are: rare), else the smaller cut."""
    if h is None or v is None:
        return h or v
    h_clean, v_clean = h.cut_area < EPSILON, v.cut_area < EPSILON
    if h_clean != v_clean:
        return h if h_clean else v
    if h_clean:
        return v
    return h if h.cut_area <= v.cut_area else v
