"""Chapter texts exported for manual translation, in reading order.

[Formats]
    .txt   per page: its image file name, then one text per line; a blank
           line between pages
    .csv   columns "text" and "translation" (empty, to fill in), rows in the
           same pattern as the .txt lines; UTF-8 with a byte-order mark, so
           that spreadsheet programs detect the encoding
Every page is listed, also without texts. Texts not read yet or read empty
are left out.
"""

from __future__ import annotations

import csv
from pathlib import Path

from komapress.core.chapter import Chapter

EXPORT_FORMATS = (".txt", ".csv")


def export_texts(chapter: Chapter, path: str | Path) -> None:
    """Write the texts of `chapter` to `path` (format from its extension)."""
    path = Path(path)
    pages = [(page.filename, [t.text for t in page.texts if t.text]) for page in chapter.pages]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".txt":
        blocks = ["\n".join([name, *texts]) for name, texts in pages]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(blocks) + "\n")
    elif path.suffix.lower() == ".csv":
        rows: list[list[str]] = []
        for name, texts in pages:
            if rows:
                rows.append(["", ""])  # blank row between pages
            rows += [[line, ""] for line in (name, *texts)]
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["text", "translation"])
            writer.writerows(rows)
    else:
        raise ValueError(f"Unknown export format: '{path.suffix}' (expected {', '.join(EXPORT_FORMATS)})")
