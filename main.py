"""Detect panels, bubbles, texts and sfx on every page of a chapter folder.

    python main.py path/to/chapter              -> output/<chapter>.json
    python main.py path/to/chapter --preview    -> + output/<chapter>/<page>.jpg
    python main.py path/to/chapter --gui        -> + open the GUI when done
"""

import argparse
import logging
from pathlib import Path

from komapress import config
from komapress.chapter import Chapter
from komapress.detection import detect_pages, load_detector
from komapress.preview import save_previews

log = logging.getLogger("komapress")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("chapter", type=Path, help="folder of page images")
    parser.add_argument("--preview", action="store_true", help="also save pages with detections drawn")
    parser.add_argument("--gui", action="store_true", help="open the GUI when done")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    chapter = Chapter(args.chapter)
    log.info("%s: %d page(s)", chapter.name, len(chapter.pages))
    detect_pages(load_detector(), chapter.pages)

    json_path = config.OUTPUT_DIR / f"{chapter.name}.json"
    chapter.save_json(json_path)
    log.info("Saved %s", json_path)

    if args.preview:
        preview_dir = config.OUTPUT_DIR / chapter.name
        save_previews(chapter.pages, preview_dir)
        log.info("Previews in %s", preview_dir)

    if args.gui:
        from komapress.gui import run_gui  # Qt is only loaded when needed
        run_gui(chapter)


if __name__ == "__main__":
    main()
