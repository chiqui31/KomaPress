"""Detect panels, bubbles, texts and sfx on every page of a chapter folder.

    python main.py path/to/chapter              -> output/<chapter>.json
    python main.py path/to/chapter --preview    -> + output/<chapter>/<page>.jpg
    python main.py path/to/chapter --view       -> + open the viewer when done
"""

import argparse
import time
from pathlib import Path

from komapress import config
from komapress.chapter import Chapter, Element
from komapress.detector import YoloSeg
from komapress.preview import save_previews


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("chapter", type=Path, help="folder of page images")
    parser.add_argument("--preview", action="store_true", help="also save pages with detections drawn")
    parser.add_argument("--view", action="store_true", help="open the viewer when done")
    args = parser.parse_args()

    chapter = Chapter(args.chapter)
    print(f"{chapter.name}: {len(chapter.pages)} page(s)")
    detector = YoloSeg(config.YOLO_SEG_PATH, config.CONF_THRESHOLD, config.IOU_THRESHOLD)

    started = time.perf_counter()
    for n, page in enumerate(chapter.pages, start=1):
        t0 = time.perf_counter()
        detections = detector.inference(page.load_image())
        page.elements = [Element(d.label, d.conf, d.bbox, d.polygon) for d in detections]
        counts = ", ".join(f"{len(page.of_kind(k))} {k}" for k in YoloSeg.CLASSES)
        print(f"  [{n}/{len(chapter.pages)}] {page.filename}: {counts} ({time.perf_counter() - t0:.2f}s)")
    print(f"Done in {time.perf_counter() - started:.1f}s")

    json_path = config.OUTPUT_DIR / f"{chapter.name}.json"
    chapter.save_json(json_path)
    print(f"Saved {json_path}")

    if args.preview:
        preview_dir = config.OUTPUT_DIR / chapter.name
        save_previews(chapter.pages, preview_dir)
        print(f"Previews in {preview_dir}")

    if args.view:
        from komapress.viewer import run_viewer  # Qt is only loaded when needed
        run_viewer(chapter)


if __name__ == "__main__":
    main()
