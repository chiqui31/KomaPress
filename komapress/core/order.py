"""Reading order of a page's texts (`Page.texts`, see core/chapter.py),
from its layout. A hierarchy of the regions is built to sort, then dropped:
only the order of the texts is kept.

[Containers]
A region is inside a container when at least THRESH of its mask lies in the
container's mask (intersection / own area, rasterized); among several, the
tightest one (smallest area) wins.
    texts        -> bubble, else panel, else root
    bubbles      -> panel, else root (empty bubbles too: harmless for reading)
sfx are left out: nothing to read, and they sit between bubbles, hiding the
gutters the X-Y cut looks for.

[Fake panels]
A missed panel would break the layout of the whole page: any hole of the inner
page (FAKE_MARGIN left out on each side) not covered by a panel, larger than
FAKE_MIN_AREA of it, acts as a panel while ordering. Strips thinner than
FAKE_GUTTER (the gutters) are cut off first: a hole running along them would
span the whole page and hide the real panels' layout. A fake panel holding no
text is dropped (wide gutters: nothing to read, only noise for the X-Y cut).

[Ordering]
1. Panels (fake ones included) and the regions outside any panel together:
   recursive X-Y cut (a side note between two panels is read between them).
   Regions outside any panel in the page margin (centroid within EDGE_BAND of
   a border) and overlapping no panel (titles, teasers, ads, footnotes) are
   read last, X-Y cut too. One straddling panels is read in place.
2. Content of each panel (bubbles and texts together), then of each bubble:
   recursive X-Y cut.
The texts, read depth-first, give the order.

[Tilted panels]
Content laid out along a tilted axis (a phone screen drawn at an angle) has
no clean line for the X-Y cut. An element of a panel (bubble or text) is
tilted when its text is: the angle of a text's box, the median angle of a
bubble's tilted texts. When more than TILT_SHARE of a panel's elements (at
least 2) are tilted, the X-Y cut of its content runs on copies turned around
the panel's centroid by the median angle of the tilted ones, back to upright.
The regions themselves and their containers are left unchanged.

[X-Y cut]
Split the regions in two by a horizontal (top part first) or vertical (right
part first) line, then each part again. A "clean" line crosses no region (a
gutter) and is preferred: the first one in reading order on each axis, and
between a horizontal and a vertical one, the wider gap. Otherwise the line
cutting the least area. Regions no line can split: top to bottom, then right
to left.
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
FAKE_GUTTER = 0.02    # fake panels: thinner strips cut off, fraction of the page's short side
EDGE_BAND = 0.15      # page margin read last, fraction of width / height
TILT_SHARE = 0.5      # tilted panels: fraction of its elements to exceed
EPSILON = 1e-6


@dataclass(eq=False)
class _Node:
    """A region (None: fake panel) and its geometry while ordering."""
    region: Region | None
    polygons: list[np.ndarray]  # mask parts
    bbox: tuple[float, float, float, float] = (0, 0, 0, 0)
    area: float = 0.0
    centroid: tuple[float, float] = (0, 0)
    children: list[_Node] = field(default_factory=list)

    def __post_init__(self) -> None:
        points = np.concatenate(self.polygons)
        (x1, y1), (x2, y2) = points.min(axis=0), points.max(axis=0)
        self.bbox = float(x1), float(y1), float(x2), float(y2)
        moments = [cv2.moments(p.astype(np.float32)) for p in self.polygons]
        m00, m10, m01 = (sum(m[k] for m in moments) for k in ("m00", "m10", "m01"))
        if m00 > EPSILON:
            self.area = float(m00)
            self.centroid = float(m10 / m00), float(m01 / m00)
        else:  # degenerate mask: its bounding box
            self.area = (x2 - x1) * (y2 - y1)
            self.centroid = (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def kind(self) -> str:
        return self.region.kind if self.region is not None else "panel"


def order_page(page: Page) -> None:
    """Sort `page.texts` in reading order (see the module docstring)."""
    top = tree(page)
    panels = [n for n in top if n.kind == "panel" and n.region is not None]
    margin = [n for n in top if n.kind != "panel" and _in_margin(n, page, panels)]
    body = [n for n in top if n not in margin]
    texts = [t for n in _xy_cut(body) + _xy_cut(margin) for t in _texts(n)]
    page.texts = texts  # assigned once: the GUI may draw the page meanwhile


def tree(page: Page) -> list[_Node]:
    """Top level of the hierarchy (see [Containers]): panels, fake ones
    included, and the regions outside any panel, each holding its content."""
    nodes = [_Node(r, r.polygons) for r in page.regions]
    panels = [n for n in nodes if n.kind == "panel"]
    panels += [_Node(None, [p]) for p in _fake_panels(page, panels)]
    bubbles = [n for n in nodes if n.kind == "bubble"]

    free: list[_Node] = []
    for n in nodes:
        if n.kind == "text":
            container = _best_container(n, bubbles) or _best_container(n, panels)
        elif n.kind == "bubble":
            container = _best_container(n, panels)
        else:
            continue  # panels are roots, sfx left out
        (container.children if container is not None else free).append(n)

    panels = [p for p in panels if p.region is not None or _texts(p)]  # empty fake panels out
    return panels + free


def text_bubbles(page: Page) -> dict[TextRegion, Region | None]:
    """The bubble holding each text of `page` (see [Containers]), None when
    it is in none."""
    bubbles = [_Node(r, r.polygons) for r in page.layout if r.kind == "bubble"]
    found = {t: _best_container(_Node(t, t.polygons), bubbles) for t in page.texts}
    return {t: n.region if n is not None else None for t, n in found.items()}


def _texts(node: _Node) -> list[TextRegion]:
    """Texts of `node` and its content, in reading order."""
    texts = [node.region] if isinstance(node.region, TextRegion) else []
    children = _upright(node) if node.kind == "panel" else node.children
    for child in _xy_cut(children):
        texts += _texts(child)
    return texts


def _upright(panel: _Node) -> list[_Node]:
    """Content of `panel` for the X-Y cut: copies turned upright if the panel
    is tilted, else the content itself (see [Tilted panels])."""
    tilts = [t for t in map(_tilt, panel.children) if t]
    if len(panel.children) < 2 or len(tilts) <= TILT_SHARE * len(panel.children):
        return panel.children
    m = cv2.getRotationMatrix2D(panel.centroid, float(np.median(tilts)), 1.0)
    turn = lambda p: cv2.transform(p.reshape(-1, 1, 2).astype(np.float32), m).reshape(-1, 2)
    return [_Node(c.region, [turn(p) for p in c.polygons], children=c.children)
            for c in panel.children]


def _tilt(node: _Node) -> float:
    """Angle of a text's box, median angle of a bubble's tilted texts; 0 if upright."""
    if isinstance(node.region, TextRegion):
        return node.region.box.angle
    angles = [c.region.box.angle for c in node.children
              if isinstance(c.region, TextRegion) and c.region.box.angle]
    return float(np.median(angles)) if angles else 0.0


def _in_margin(node: _Node, page: Page, panels: list[_Node]) -> bool:
    """Centroid of `node` within EDGE_BAND of a page border, `node`
    overlapping none of `panels` (see [Ordering])."""
    w, h = page.width, page.height
    if not w or not h:
        return False  # size unknown (image never loaded)
    x, y = node.centroid
    if min(x, w - x) >= EDGE_BAND * w and min(y, h - y) >= EDGE_BAND * h:
        return False
    return all(_containment(p, node) == 0 for p in panels)


# ------------------------------------------------------------------------------
# Containers
# ------------------------------------------------------------------------------

def _containment(container: _Node, element: _Node) -> float:
    """Fraction of `element` inside `container`, both rasterized on the
    element's bounding box (RASTER_RES pixels along its longest side)."""
    cb, eb = container.bbox, element.bbox
    if cb[2] <= eb[0] or eb[2] <= cb[0] or cb[3] <= eb[1] or eb[3] <= cb[1]:
        return 0.0  # bounding boxes apart
    x1, y1, x2, y2 = eb
    scale = RASTER_RES / max(x2 - x1, y2 - y1, EPSILON)
    size = (max(int((y2 - y1) * scale) + 1, 2), max(int((x2 - x1) * scale) + 1, 2))
    origin = np.array([x1, y1], np.float32)

    def mask(polygons: list[np.ndarray]) -> np.ndarray:
        m = np.zeros(size, np.uint8)
        cv2.fillPoly(m, [((p - origin) * scale).astype(np.int32) for p in polygons], 1)
        return m

    inside = mask(element.polygons)
    area = int(inside.sum())
    if area == 0:
        return 0.0
    return int(np.logical_and(inside, mask(container.polygons)).sum()) / area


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
        cv2.fillPoly(holes, [q.astype(np.int32) for q in p.polygons], 0)
    size = max(int(FAKE_GUTTER * min(w, h)), 1)
    holes = cv2.morphologyEx(holes, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))  # gutters off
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
    gap: float         # empty band around the line (clean lines)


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
    """First clean line in reading order (top / right first), else the one
    cutting the least area; lines between two consecutive region edges,
    splitting `nodes` in two."""
    a, b = (1, 3) if horizontal else (0, 2)
    edges = sorted({n.bbox[a] for n in nodes} | {n.bbox[b] for n in nodes})
    pairs = list(zip(edges, edges[1:]))
    if not horizontal:
        pairs.reverse()  # right first
    candidates = []
    for lo, hi in pairs:
        split = _Split((lo + hi) / 2, horizontal, 0.0, hi - lo)
        first, second = _apply(nodes, split)
        if not first or not second:
            continue
        split.cut_area = sum(_cut_area(n, split) for n in nodes)
        if split.cut_area < EPSILON:
            return split
        candidates.append(split)
    return min(candidates, key=lambda s: s.cut_area, default=None)


def _pick(h: _Split | None, v: _Split | None) -> _Split | None:
    """Clean line first (the wider gap if both are), else the smaller cut."""
    if h is None or v is None:
        return h or v
    h_clean, v_clean = h.cut_area < EPSILON, v.cut_area < EPSILON
    if h_clean != v_clean:
        return h if h_clean else v
    if h_clean:
        return h if h.gap > v.gap else v
    return h if h.cut_area <= v.cut_area else v
