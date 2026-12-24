"""Layout of the translations: where each one goes on the page, its size and its
line breaks. Plain geometry: the font is only known through `Measure` and
drawing is done by pipeline/typeset.py.

[Room]
A text is set in its bubble. A bubble holding several texts is split between
them at its necks (see `_split`). A text outside any bubble gets its own box,
FREE_GROW em larger on each side (vertical Japanese is narrow, English is not);
the bubbles and the other texts are taken out of it, but the art around it is
not looked at.
Lines keep MARGIN em away from the outline, but only PAGE_MARGIN pixels from
the border of the page: a bubble cut by it has no outline there.
Lines are centered on one vertical axis: the center of the bubble's core (its
deep part: tails and corners are left out). In a tight bubble the axis may
move a little to the side with more room (SHIFTS). The block is centered where
lines have the most room (rows of the core weighted by their width squared),
LOWER em below: typesetters set text a little low. A text outside any bubble
starts where the original started.

[Size]
`Sizes` are the ones written in the PSD, in pixels: FONT_SIZES in the config, or
the recommended ones when it has none. Those
(`Sizes.recommended`) are RECOMMENDED on a page of REFERENCE_PAGE pixels and
follow its size, so that a chapter in a higher resolution looks the same.
From `Sizes.smallest` to `Sizes.largest`, whole pixels. Each size is laid out
and scored; in practice short texts get the largest and dense ones a smaller
one. A size chosen by the user for a text (`TextRegion.size`) is used as it is.
A text written much smaller than the others in the original (an aside:
glyphs under ASIDE times the page's median) gets the smallest size.

[Line breaks]
For a size and a number of lines, the width available to each line is known,
so the best breaks are found exactly (dynamic programming). A line costs:
    - its distance to an ideal fill of the available width (FILL), more so
      when it is too full;
    - breaking inside a word (HYPHEN), before an ellipsis (BEFORE_DOTS), or
      after a word that belongs with the next one (LOOSE_WORDS); a break after
      punctuation is slightly favored.
A layout costs the mean of its lines' fill, the sum of its breaks, its
distance to the reference size (shrinking costs more than growing), and its
height when it nears the bubble's.
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass
from typing import Callable, Protocol

import cv2
import numpy as np

from komapress import config
from komapress.core.chapter import Page, Region, TextRegion
from komapress.core.order import text_bubbles

LEADING = 1.2         # line spacing, em (Photoshop's automatic leading)
MARGIN = 0.2          # least distance of the glyphs to the outline, em
PAGE_MARGIN = 2       # the same to the border of the page, pixels
RECOMMENDED = (21, 18, 24)    # reference, smallest and largest sizes...
REFERENCE_PAGE = (960, 1365)  # ...on a page of this width and height
PAGE_TOUCH = 4        # a bubble this close to the border is cut by it, pixels
BORDER = 32           # pixels a bubble cut by the border is continued past it
CORE = 0.2            # core of a bubble: deeper than this share of its depth
LOWER = 0.3           # block set this much below the center, em
SHIFTS = (-0.3, -0.15, 0.15, 0.3)  # moves of the axis tried, em...
TIGHT = 0.85          # ...when a line takes more than this share of its width
FREE_GROW = 1.25      # text outside a bubble: its box grown on each side, em
ASIDE = 0.75          # aside: glyphs smaller than this share of the median
SPLIT_STEP = 4        # bubbles are split on a grid this much coarser

# Costs (see [Line breaks])
FILL = 0.75           # ideal share of the available width
FULL_COST = 6.0       # (fill - FILL)², above it
LOOSE_COST = 1.0      # (FILL - fill)², below it
OVER_COST = 100.0     # share of a line past the available width
HYPHEN_COST = 0.12
BEFORE_DOTS_COST = 0.08
LOOSE_WORD_COST = 0.06
PUNCTUATION_GAIN = 0.02
GROW_COST = 0.5       # ln(size / reference)², larger than the reference
SHRINK_COST = 4.0     # the same, smaller
SHIFT_COST = 0.3      # (shift of the axis, em)²
TALL = 0.75           # share of the bubble's height from which a block is tall
TALL_COST = 6.0       # (height share - TALL)²

HYPHEN_MIN = 3        # letters kept on each side of a hyphen
# Words not left at the end of a line: they belong with the next one
LOOSE_WORDS = frozenset(
    "a an the i to of in on at by for from with as and or but if so my your his her its our their "
    "it's i'm is are was were be don't didn't can't".split())


class Measure(Protocol):
    """What the layout needs to know about the font."""
    cap_height: float  # em

    def width(self, text: str) -> float:
        """Width of `text` on one line, em."""
        ...

    def hyphenate(self, word: str) -> list[int]:
        """Positions where `word` can be cut."""
        ...

    def writable(self, text: str) -> str:
        """`text` with the characters the font lacks replaced where possible."""
        ...


@dataclass(frozen=True)
class Sizes:
    """Type sizes, pixels."""
    reference: int
    smallest: int
    largest: int

    @classmethod
    def recommended(cls, page: Page) -> Sizes:
        """For the size of `page`: its height, or its width when it is less (a
        double page is as high as a single one, a long strip as wide)."""
        scale = min(page.width / REFERENCE_PAGE[0], page.height / REFERENCE_PAGE[1])
        return cls(*(max(1, round(s * scale)) for s in RECOMMENDED))

    @classmethod
    def on(cls, page: Page) -> Sizes:
        """The ones of the config, else the recommended ones."""
        if config.FONT_SIZES is None:
            return cls.recommended(page)
        smallest, reference, largest = config.FONT_SIZES
        if not 0 < smallest <= reference <= largest:
            raise ValueError(f"FONT_SIZES in the config: {config.FONT_SIZES} is not (smallest, reference, largest)")
        return cls(reference, smallest, largest)


@dataclass(frozen=True)
class Setting:
    """A text laid out on the page."""
    region: TextRegion
    lines: tuple[str, ...]
    size: int
    axis: float                   # x of the center of every line
    baselines: tuple[float, ...]  # y of each line
    fits: bool                    # False: some line runs past its room


@dataclass(frozen=True)
class _Atom:
    """A piece of text never cut, and what follows it."""
    text: str
    joint: str   # "space", "hyphen" (inside a word), "glued" (nothing between) or "dots"


def typeset_page(page: Page, measure: Callable[[TextRegion], Measure], sizes: Sizes) -> list[Setting]:
    """Lay out every translated text of `page` (its size must be known).
    `measure` gives the font of a text."""
    rooms = _rooms(page, sizes)
    asides, bubbles = _asides(page), text_bubbles(page)
    settings = []
    for text in page.texts:
        if not text.translation or not text.translation.strip():
            continue
        tried = ([text.size] if text.size else [sizes.smallest] if text in asides
                 else range(sizes.smallest, sizes.largest + 1))
        settings.append(_typeset(text, rooms[text], bubbles[text] is not None, page, measure(text),
                                 sizes.reference, tried))
    return settings


# ------------------------------------------------------------------------------
# Rooms
# ------------------------------------------------------------------------------

def _rooms(page: Page, sizes: Sizes) -> dict[TextRegion, np.ndarray]:
    """Mask (page size) each text is set in, see [Room]."""
    shape = (page.height, page.width)
    sharing: dict[Region, list[TextRegion]] = {}
    rooms = {}
    for text, bubble in text_bubbles(page).items():
        if bubble is not None:
            sharing.setdefault(bubble, []).append(text)
        else:
            x1, y1, x2, y2 = text.bbox
            grow = FREE_GROW * (text.size or sizes.reference)
            x1, y1, x2, y2 = x1 - grow, y1 - grow, x2 + grow, y2 + grow
            room = _mask(shape, [np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])])
            taken = [p for r in page.regions if r is not text and r.kind in ("bubble", "text") for p in r.polygons]
            rooms[text] = room & (1 - _mask(shape, taken) | _mask(shape, text.polygons))
    for bubble, texts in sharing.items():
        mask = _mask(shape, bubble.polygons)
        parts = [mask] if len(texts) == 1 else _split(mask, [_mask(shape, t.polygons) for t in texts])
        rooms.update(zip(texts, parts))
    return rooms


def _mask(shape: tuple[int, int], polygons: list[np.ndarray]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32) for p in polygons], 1)
    return m


def _split(bubble: np.ndarray, texts: list[np.ndarray]) -> list[np.ndarray]:
    """Share `bubble` between `texts` (masks): each grows from its own place
    over the bubble, deepest pixels first, so they meet at the necks."""
    depth = cv2.distanceTransform(bubble, cv2.DIST_L2, 5)[::SPLIT_STEP, ::SPLIT_STEP]
    owner = np.zeros(depth.shape, np.int32)
    heap = []
    for i, text in enumerate(texts, 1):
        for y, x in np.argwhere((text[::SPLIT_STEP, ::SPLIT_STEP] > 0) & (depth > 0) & (owner == 0)):
            owner[y, x] = i
            heap.append((-float(depth[y, x]), int(y), int(x)))
    heapq.heapify(heap)
    while heap:
        _, y, x = heapq.heappop(heap)
        for v, u in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= v < depth.shape[0] and 0 <= u < depth.shape[1] and depth[v, u] > 0 and not owner[v, u]:
                owner[v, u] = owner[y, x]
                heapq.heappush(heap, (-float(depth[v, u]), v, u))
    full = np.kron(owner, np.ones((SPLIT_STEP, SPLIT_STEP), np.int32))[:bubble.shape[0], :bubble.shape[1]]
    return [((full == i) & (bubble > 0)).astype(np.uint8) for i in range(1, len(texts) + 1)]


def _asides(page: Page) -> set[TextRegion]:
    """Texts written much smaller than the others (see [Size])."""
    glyph = {}
    for t in page.texts:
        count = len(re.sub(r"[\W_ー]", "", t.text or ""))
        if count:
            glyph[t] = (sum(cv2.contourArea(p) for p in t.polygons) / count) ** 0.5
    if len(glyph) < 3:
        return set()
    limit = ASIDE * float(np.median(list(glyph.values())))
    return {t for t, size in glyph.items() if size < limit}


class _Room:
    """The room of one text: the width available around its axis at any height."""

    def __init__(self, mask: np.ndarray, page: Page) -> None:
        x, y, w, h = cv2.boundingRect(mask)
        # One pixel of outside all around, or a band of inside past a border of
        # the page cutting the bubble
        band = BORDER
        m = cv2.copyMakeBorder(mask[y:y + h, x:x + w], band, band, band, band, cv2.BORDER_CONSTANT, value=0)
        core = cv2.distanceTransform(m, cv2.DIST_L2, 5)  # the border counts as an edge for the center
        core = core > CORE * core.max()
        weight = core.sum(axis=1, dtype=np.float64) ** 2
        self.axis = float(np.nonzero(core)[1].mean())  # in the crop, like the next ones
        self.middle = float((np.arange(len(weight)) * weight).sum() / weight.sum())
        self.height = h
        if x <= PAGE_TOUCH:
            m[:, :band] = m[:, band:band + 1]
        if x + w >= page.width - PAGE_TOUCH:
            m[:, band + w:] = m[:, band + w - 1:band + w]
        if y <= PAGE_TOUCH:
            m[:band] = m[band:band + 1]
        if y + h >= page.height - PAGE_TOUCH:
            m[band + h:] = m[band + h - 1:band + h]
        self.depth = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        self.left, self.top = x - band, y - band
        # Pixels of the page, PAGE_MARGIN away from its border
        xs = np.arange(m.shape[1]) + self.left
        ys = np.arange(m.shape[0]) + self.top
        self.on_page = (((xs >= PAGE_MARGIN) & (xs < page.width - PAGE_MARGIN))[None, :]
                        & ((ys >= PAGE_MARGIN) & (ys < page.height - PAGE_MARGIN))[:, None])

    def widths(self, margin: float, shift: float = 0.0) -> np.ndarray:
        """Per row of the crop, the width available to a line centered on the
        axis moved by `shift` pixels."""
        free = (self.depth > margin) & self.on_page
        axis = int(round(self.axis + shift))
        columns = np.arange(free.shape[1])
        left = np.where(free[:, :axis + 1], -1, columns[:axis + 1]).max(axis=1)
        right = np.where(free[:, axis:], len(columns), columns[axis:]).min(axis=1)
        return np.maximum(2.0 * np.minimum(axis - left, right - axis) - 1, 0)


# ------------------------------------------------------------------------------
# Lines
# ------------------------------------------------------------------------------

def _typeset(region: TextRegion, mask: np.ndarray, in_bubble: bool, page: Page, measure: Measure,
             reference: int, sizes: range | list[int]) -> Setting:
    if not mask.any():  # e.g. a text sharing the bubble of another one covering it
        mask = _mask(mask.shape, [region.box.corners()])
    room = _Room(mask, page)
    atoms = _atoms(measure.writable(region.translation), measure)
    widths, texts = _line_table(atoms, measure)

    def layouts(size: int, shift: float):
        """(cost, size, shift, lines, baselines, fullest line) for every number of lines."""
        rows = room.widths(MARGIN * size, shift * size)
        lead, cap = LEADING * size, measure.cap_height * size
        extra = (GROW_COST if size > reference else SHRINK_COST) * np.log(size / reference) ** 2 \
            + SHIFT_COST * shift ** 2
        for n in range(1, len(atoms) + 1):
            block = (n - 1) * lead + cap
            if n > 1 and block > room.height:
                break
            top = room.middle + LOWER * size - block / 2 if in_bubble else region.bbox[1] - room.top
            baselines = [top + cap + i * lead for i in range(n)]
            available = [_least(rows, b - cap, b) for b in baselines]
            cost, cuts = _break(atoms, widths * size, texts, available)
            if cuts:
                cost += extra + TALL_COST * max(0.0, block / room.height - TALL) ** 2
                fill = max(widths[i, j] * size / max(w, 1.0) for (i, j), w in zip(cuts, available))
                yield cost, size, shift, [texts[i][j] for i, j in cuts], baselines, fill

    best = min((x for size in sizes for x in layouts(size, 0.0)), key=lambda x: x[0])
    if best[-1] > TIGHT:
        best = min([best, *(x for shift in SHIFTS for x in layouts(best[1], shift))], key=lambda x: x[0])
    _, size, shift, lines, baselines, fill = best
    return Setting(region, tuple(lines), size, room.axis + shift * size + room.left,
                   tuple(b + room.top for b in baselines), fill <= 1)


def _least(rows: np.ndarray, top: float, bottom: float) -> float:
    """Least available width between two heights (0 outside the crop)."""
    a, b = int(np.floor(top)), int(np.ceil(bottom)) + 1
    return float(rows[a:b].min()) if 0 <= a and b <= len(rows) else 0.0


def _atoms(text: str, measure: Measure) -> list[_Atom]:
    """Cut `text` wherever a line may end."""
    atoms = []
    for word in text.split():
        # "but...well" may end a line after the dots, "Kobachi-san" after the
        # hyphen, and "problem...?" before the dots
        pieces = [p for p in re.split(r"(?<=\.\.\.)(?=\w)|(?<=…)(?=\w)|(?<=\w-)(?=\w)", word) if p]
        for piece in pieces:
            body = re.match(r"^(.*\w)((?:\.\.\.|…).*)$", piece)
            stem, dots = body.groups() if body else (piece, "")
            letters = re.search(r"[^\W\d_]+", stem)
            cuts = []
            if letters and letters.group() == stem.strip("\"'“”‘’(),.!?:;"):  # no "didn't", "San-chan"
                a, b = letters.span()
                cuts = [a + c for c in measure.hyphenate(letters.group())
                        if HYPHEN_MIN <= c <= b - a - HYPHEN_MIN]
            parts = [stem[i:j] for i, j in zip([0, *cuts], [*cuts, len(stem)])]
            atoms += [_Atom(p, "hyphen") for p in parts[:-1]]
            atoms.append(_Atom(parts[-1], "dots" if dots else "glued"))
            if dots:
                atoms.append(_Atom(dots, "glued"))
        atoms[-1] = _Atom(atoms[-1].text, "space")
    return atoms


def _line_table(atoms: list[_Atom], measure: Measure) -> tuple[np.ndarray, list[dict[int, str]]]:
    """Text and width (em) of the line made of atoms i to j (included)."""
    n = len(atoms)
    widths = np.full((n, n), np.inf)
    texts: list[dict[int, str]] = [{} for _ in range(n)]
    for i in range(n):
        line = ""
        for j in range(i, n):
            line += atoms[j].text
            ends = line + ("-" if atoms[j].joint == "hyphen" else "")
            texts[i][j], widths[i, j] = ends, measure.width(ends)
            line += " " if atoms[j].joint == "space" else ""
    return widths, texts


def _break(atoms: list[_Atom], widths: np.ndarray, texts: list[dict[int, str]],
           available: list[float]) -> tuple[float, list[tuple[int, int]]]:
    """Cheapest way to set `atoms` in exactly one line per value of
    `available`: its cost, and the first and last atom of each line."""
    count, n = len(atoms), len(available)
    after = [0.0 if j == count - 1 else _cut_cost(atoms, j) for j in range(count)]
    # cost[j]: atoms 0 to j-1 set in the lines so far
    cost, came = np.full(count + 1, np.inf), []
    cost[0] = 0.0
    for room in available:
        fill = widths / max(room, 1.0)
        line = np.where(fill > FILL, FULL_COST, LOOSE_COST) * np.square(np.minimum(fill, 1.0) - FILL) \
            + OVER_COST * np.maximum(np.where(np.isfinite(fill), fill, 0) - 1, 0)
        line = np.where(np.isfinite(widths), line / n + np.array(after)[None, :], np.inf)
        total = cost[:count, None] + line           # a line of atoms i to j
        came.append(total.argmin(axis=0))
        cost = np.concatenate([[np.inf], total.min(axis=0)])
    if not np.isfinite(cost[count]):
        return np.inf, []
    cuts, j = [], count
    for starts in reversed(came):
        i = int(starts[j - 1])
        cuts.append((i, j - 1))
        j = i
    return float(cost[count]), cuts[::-1]


def _cut_cost(atoms: list[_Atom], j: int) -> float:
    """Cost of ending a line after atom j."""
    atom = atoms[j]
    if atom.joint == "hyphen":
        return HYPHEN_COST
    if atom.joint == "dots":
        return BEFORE_DOTS_COST
    if atom.text.lower() in LOOSE_WORDS and (j == 0 or atoms[j - 1].joint == "space"):
        return LOOSE_WORD_COST
    return -PUNCTUATION_GAIN if atom.text[-1] in ".,!?…;:" else 0.0
