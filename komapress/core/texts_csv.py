"""Chapter texts to a .csv file for translation outside the app, and their
translations back from it.

[Layout]
Columns "text" and "translation" (header row), then per page in chapter
order: a row with its image file name, then one row per text in reading
order; a blank row between pages. Every page is listed, also without texts.
Texts not read yet or read empty are left out (on export and on import
alike). Written in UTF-8 with a byte-order mark, so that spreadsheet programs
detect the encoding.

[Import]
The file must follow the layout: UTF-8 (byte-order mark or not), separated
by commas, semicolons or tabs (taken from the header row), at most two
columns. Otherwise nothing is imported (ValueError). Then each page of the
file is matched to the chapter by its file name, and its rows to the page's
texts by position:
    file name not in the chapter, or page listed twice    warning, skipped
    number of text rows not the page's number of texts    warning, skipped
    text of a row not the page's text (edited since)      warning, imported
    chapter page not in the file                          info
    empty translation                                     info; the text is
                                                          left untranslated
"""

from __future__ import annotations

import csv
import io
import logging
import re
from pathlib import Path

from komapress.core.chapter import Chapter, Page, TextRegion

log = logging.getLogger("komapress")

HEADER = ["text", "translation"]
SEPARATOR = re.compile(r'\s*"?text"?\s*([,;\t])', re.IGNORECASE)  # first cell of the header row


def _texts(page: Page) -> list[TextRegion]:
    """The texts of `page` listed in the file (see [Layout])."""
    return [t for t in page.texts if t.text]


def export_csv(chapter: Chapter, path: str | Path) -> None:
    """Write the texts of `chapter` and their current translations to `path`."""
    rows: list[list[str]] = []
    for page in chapter.pages:
        if rows:
            rows.append(["", ""])  # blank row between pages
        rows.append([page.filename, ""])
        rows += [[t.text, t.translation or ""] for t in _texts(page)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)


def import_csv(chapter: Chapter, path: str | Path) -> list[tuple[Page, TextRegion, str | None]]:
    """Translations of `path` for the texts of `chapter`: (page, text, new
    translation, None if empty), for every text of the pages matched (see
    [Import]). The chapter is not changed."""
    try:
        content = Path(path).read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("not UTF-8 text (save it as \"CSV UTF-8\")") from None
    match = SEPARATOR.match(content)
    if match is None:
        raise ValueError(f"the first row must be the header {','.join(HEADER)}")
    reader = csv.reader(io.StringIO(content), delimiter=match.group(1))
    rows: list[tuple[int, list[str]]] = []  # (line number, cells)
    for cells in reader:
        cells = [c.strip() for c in cells]
        while len(cells) > len(HEADER) and not cells[-1]:
            cells.pop()  # empty cells a spreadsheet may add on the right
        if len(cells) > len(HEADER):
            raise ValueError(f"line {reader.line_num}: more than {len(HEADER)} columns")
        rows.append((reader.line_num, cells + [""] * (len(HEADER) - len(cells))))
    if [c.lower() for c in rows[0][1]] != HEADER:
        raise ValueError(f"the first row must be the header {','.join(HEADER)}")

    blocks: list[list[tuple[int, list[str]]]] = [[]]  # pages: file name row + text rows
    for line, cells in rows[1:]:
        if any(cells):
            blocks[-1].append((line, cells))
        elif blocks[-1]:
            blocks.append([])  # blank row: next page
    pages = {page.filename: page for page in chapter.pages}
    seen: set[str] = set()
    result: list[tuple[Page, TextRegion, str | None]] = []
    n_empty = 0
    for block in filter(None, blocks):
        (line, (name, _)), text_rows = block[0], block[1:]
        page = pages.get(name)
        if page is None or name in seen:
            log.warning("%s line %d: page '%s' %s: skipped", Path(path).name, line, name,
                        "listed twice" if page else "not in the chapter")
            continue
        seen.add(name)
        texts = _texts(page)
        if len(text_rows) != len(texts):
            log.warning("%s: %d text row(s), the page has %d text(s): skipped", name, len(text_rows),
                        len(texts))
            continue
        changed = [line for (line, (text, _)), t in zip(text_rows, texts) if text != t.text]
        if changed:
            log.warning("%s: %d text(s) differ from the page's (line %s): imported anyway", name,
                        len(changed), ", ".join(map(str, changed[:3])) + (", …" if len(changed) > 3 else ""))
        for (_, (_, translation)), t in zip(text_rows, texts):
            result.append((page, t, translation or None))
            n_empty += not translation
    missing = [p.filename for p in chapter.pages if p.filename not in seen]
    if missing:
        log.info("%d page(s) not in the file: %s", len(missing),
                 ", ".join(missing[:3]) + (", …" if len(missing) > 3 else ""))
    if n_empty:
        log.info("%d text(s) with an empty translation: left untranslated", n_empty)
    return result
