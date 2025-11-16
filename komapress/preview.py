"""Draw detections over pages and save them as images (quick visual check)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from komapress.chapter import Page

COLORS = {  # BGR
    "panel": (255, 120, 40),
    "bubble": (120, 190, 0),
    "text": (50, 50, 235),
    "sfx": (0, 150, 230),
}


def draw_page(page: Page) -> np.ndarray:
    """BGR image of the page with polygons and 'kind conf' labels."""
    image = cv2.cvtColor(page.load_image(), cv2.COLOR_RGB2BGR)
    line = max(1, round(max(image.shape[:2]) / 800))
    for e in page.elements:
        color = COLORS.get(e.kind, (200, 200, 200))
        pts = np.round(e.polygon).astype(np.int32)
        cv2.polylines(image, [pts], True, color, line, cv2.LINE_AA)
        x1, y1 = int(e.bbox[0]), int(e.bbox[1])
        cv2.putText(image, f"{e.kind} {e.conf:.2f}", (x1 + 2, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45 * line, color, line, cv2.LINE_AA)
    return image


def save_previews(pages: list[Page], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for page in pages:
        ok, buf = cv2.imencode(".jpg", draw_page(page))
        if ok:
            buf.tofile(str(out_dir / f"{page.path.stem}.jpg"))
