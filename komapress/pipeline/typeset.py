"""Typesetting over pages: the translations drawn on the cleaned pages with
sazba, one layered PSD per page.

The layout (place, size, line breaks) comes from core/typeset.py. The PSD
holds, from the bottom: the original page, the patch removing its texts (see
core/clean.py) and a group of editable text layers, in reading order. Line
breaks are written in the texts and hyphenation is off, so Photoshop keeps
the lines as they are. A text that does not fit gets a warning. Texts without a
translation are left out.

Texts are black, or white on a dark background. When what is behind a text is
mixed (art, or the outline of its bubble), it gets an outline of the other
color (see `_look`).

The app shows the same document flattened (`preview`), made from the current
translations each time: nothing about it is saved with the chapter.

sazba is not on PyPI yet: it is only imported here.
"""

from __future__ import annotations

import logging
import time
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np
import sazba as sb

from komapress import config
from komapress.core.chapter import Page, TextRegion, apply_patch
from komapress.core.typeset import LEADING, Setting, Sizes, typeset_page

log = logging.getLogger("komapress")

BLACK, WHITE = (0, 0, 0), (255, 255, 255)
DARK = 110       # gray level under which a background is dark
MIXED = 0.04     # share of the background close to the color of the text for an outline
OUTLINE = 0.14   # its width, em
PARAGRAPH = sb.ParagraphStyle("center", auto_leading=LEADING, hyphenation=sb.Hyphenation(enabled=False))
HYPHENATED = sb.ParagraphStyle("left", hyphenation=sb.Hyphenation(words_longer_than=5))


class Typesetter:
    """A font, measured for the layout and drawn by sazba."""

    EM = 100  # size texts are measured at (widths are proportional to it)

    def __init__(self, font: Path, sizes: Sizes) -> None:
        self.font = sb.Font(font)
        self.sizes = sizes
        metrics = self.font.metrics()
        self.cap_height = metrics.cap_height
        self.lowercase = metrics.x_height < 0.9 * metrics.cap_height  # comic fonts often have capitals only
        self._style = sb.CharacterStyle(self.font, self.EM)
        self._scratch = sb.Document(sb.Canvas(1, 1))  # only measures
        self.width = lru_cache(20_000)(self._width)
        self.hyphenate = lru_cache(5_000)(self._hyphenate)

    def _width(self, text: str) -> float:
        line = self._scratch.layout(sb.Text(text, self._style)).lines[0]
        return (line.end - line.start) / self.EM

    def _hyphenate(self, word: str) -> list[int]:
        """sazba gives no list of the points of a word: set it in boxes of
        every width and see where it is cut."""
        text = sb.Text(word, self._style, paragraphs=[HYPHENATED])
        points = set()
        for width in np.arange(0.5, self.width(word), 0.2):
            line = self._scratch.layout(text.in_box(float(width) * self.EM, 100 * self.EM)).lines[:1]
            if line and line[0].hyphenated:
                points.add(len(line[0].text))
        return sorted(points)

    def writable(self, text: str) -> str:
        """In capitals (left to the font when its lowercase letters already are:
        they can be variants), and the characters missing from the font by their plain equivalent when
        there is one (e.g. a full-width letter); the others stay, and sazba
        warns about them."""
        def plain(c: str) -> str:
            if c.isspace() or self.font.has_glyph(c):
                return c
            other = unicodedata.normalize("NFKC", c)
            return other if all(o.isspace() or self.font.has_glyph(o) for o in other) else c
        return "".join(map(plain, text.upper() if self.lowercase else text))

    def layer(self, setting: Setting, group: sb.GroupId, background: np.ndarray) -> sb.Layer:
        """Paragraph text, its box a little wider than its lines. `background`:
        the cleaned page, gray."""
        size = setting.size
        color, effects = self._look(setting, background)
        style = sb.CharacterStyle(self.font, size, color=color)
        width = (max(self.width(line) for line in setting.lines) + 1) * size
        height = (len(setting.lines) * LEADING + 1) * size
        text = sb.Text("\n".join(setting.lines), style, paragraphs=[PARAGRAPH]).in_box(width, height)
        first = self._scratch.layout(text).lines[0].baseline  # below the top of the box
        return sb.Layer(text, (setting.axis - width / 2, setting.baselines[0] - first),
                        name=" ".join(setting.region.translation.split())[:60], group=group,
                        effects=effects)

    def _look(self, setting: Setting, background: np.ndarray) -> tuple[tuple[int, int, int], list[sb.Stroke]]:
        """Color of a text and its outline, from the pixels behind its lines."""
        size, behind = setting.size, []
        for line, y in zip(setting.lines, setting.baselines):
            half = self.width(line) * size / 2
            x1, x2 = max(0, round(setting.axis - half)), round(setting.axis + half)
            y1, y2 = max(0, round(y - self.cap_height * size)), round(y)
            behind.append(background[y1:max(0, y2), x1:max(0, x2)].ravel())
        behind = np.concatenate(behind)
        if not behind.size:  # off the page
            return BLACK, []
        dark = np.median(behind) < DARK
        close = (behind >= DARK) if dark else (behind < DARK)
        color, other = (WHITE, BLACK) if dark else (BLACK, WHITE)
        stroke = sb.Stroke(size=max(2, round(OUTLINE * size)), color=other, position="outside")
        return color, [stroke] if close.mean() > MIXED else []


    def ink_box(self, setting: Setting) -> tuple[float, float, float, float]:
        """x1, y1, x2, y2 around the letters of a text, from its layout (not
        drawn: within a few pixels, commas may run below)."""
        half = max(map(self.width, setting.lines)) * setting.size / 2
        return (setting.axis - half, setting.baselines[0] - self.cap_height * setting.size,
                setting.axis + half, setting.baselines[-1])


def load_typesetter() -> Typesetter:
    if config.FONT_PATH is None:
        raise ValueError("no font chosen: set FONT_PATH in komapress/config_local.py (see the README)")
    if not config.FONT_PATH.is_file():
        raise FileNotFoundError(f"font not found: {config.FONT_PATH} (FONT_PATH in the config)")
    return Typesetter(config.FONT_PATH, Sizes(config.FONT_SIZE, config.FONT_SIZE_MIN, config.FONT_SIZE_MAX))


def build_page(typesetter: Typesetter, page: Page) -> tuple[sb.Document, list[Setting], list[str]]:
    """The layered document of `page`, how its texts are set, and what to warn
    the user about."""
    warnings = []
    image = page.load_image()
    settings = typeset_page(page, typesetter, typesetter.sizes)
    doc = sb.Document(sb.Canvas(page.width, page.height))
    doc.add(sb.Layer(_image(cv2.cvtColor(image, cv2.COLOR_RGB2RGBA)), name="Page"))
    patch = page.load_patch()
    if patch is None:
        warnings.append("not cleaned, the original texts are still there")
    elif patch[..., 3].any():
        doc.add(sb.Layer(_image(patch), name="Cleaned"))
    group = doc.add_group(sb.Group("Texts"))
    background = cv2.cvtColor(image if patch is None else apply_patch(image, patch), cv2.COLOR_RGB2GRAY)
    for setting in settings:
        doc.add(typesetter.layer(setting, group, background))
    warnings += [f"does not fit: {s.region.translation}" for s in settings if not s.fits]
    warnings += map(str, doc.warnings)
    return doc, settings, warnings


def _image(pixels: np.ndarray) -> sb.Image:
    return sb.Image(pixels.shape[1], pixels.shape[0], pixels.tobytes())


def preview(typesetter: Typesetter, page: Page) -> tuple[np.ndarray, dict[TextRegion, tuple], list[str]]:
    """Pixels (RGB) of the typeset page, as in its PSD, the box of each text
    set on it (`Typesetter.ink_box`), and its warnings."""
    doc, settings, warnings = build_page(typesetter, page)
    image = doc.composite()
    pixels = np.frombuffer(image.pixels, np.uint8).reshape(image.height, image.width, 4)
    return pixels[..., :3].copy(), {s.region: typesetter.ink_box(s) for s in settings}, warnings


def typeset_pages(
    typesetter: Typesetter,
    pages: Sequence[Page],
    on_page_done: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[Page]:
    """Write the PSD of `pages` one by one (same signature as `detect_pages`).
    A failing page is logged and skipped. Returns the pages that failed."""
    failed: list[Page] = []
    started = time.perf_counter()
    for i, page in enumerate(pages):
        if should_stop is not None and should_stop():
            log.warning("Canceled after %d/%d page(s)", i, len(pages))
            break
        try:
            doc, settings, warnings = build_page(typesetter, page)
            page.psd_path.parent.mkdir(exist_ok=True)
            doc.save(page.psd_path)
        except Exception as exc:
            log.error("[%d/%d] %s: failed -- %s", i + 1, len(pages), page.filename, exc)
            failed.append(page)
        else:
            missing = len(page.texts) - len(settings)
            log.info("[%d/%d] %s: %d text(s) set%s", i + 1, len(pages), page.filename, len(settings),
                     f", {missing} without a translation" if missing else "")
            for warning in warnings:
                log.warning("%s: %s", page.filename, warning)
        if on_page_done is not None:
            on_page_done(i)
    log.info("Done in %.1fs", time.perf_counter() - started)
    return failed
