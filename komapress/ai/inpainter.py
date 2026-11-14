"""LaMa inpainting ONNX wrapper (neavo/LaMa-Large-ONNX-FP32, manga weights).

Lama.inpaint(rgb, mask) -> rgb of the same size: the masked pixels redrawn
from their surroundings, the others unchanged.

ONNX I/O (names read from the file, inputs in this order)
  - Inputs:     image   (1, 3, H, W)   float32 RGB in [0, 1]
                mask    (1, 1, H, W)   float32, 1 = pixel to redraw
  - Output:             (1, 3, H, W)   float32 RGB in [0, 1] or [0, 255]
                                       (exports differ: told apart by value)

[Input size]
The window is padded to a multiple of PAD_MULTIPLE (image reflected, mask 0:
nothing to redraw there), shrunk first if its long side is over MAX_SIDE. A
shrunk window is redrawn at the smaller size, then enlarged back: fine
details of the redrawn area are lost, the rest of the window is untouched.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class Lama:
    PAD_MULTIPLE = 64  # FFT sizes
    MAX_SIDE = 1024    # longer windows are shrunk (time, memory)

    def __init__(self, model_path: Path) -> None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"LaMa: model file not found: {model_path}")
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        image, mask = self.session.get_inputs()[:2]
        self.inputs = image.name, mask.name

    def inpaint(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """`rgb` (H, W, 3) uint8, `mask` (H, W), non-zero = pixel to redraw."""
        h, w = mask.shape
        scale = min(1.0, self.MAX_SIDE / max(h, w))
        small = rgb
        hole = (mask > 0).astype(np.uint8)
        if scale < 1:
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            hole = (cv2.resize(hole, size, interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        sh, sw = hole.shape
        ph, pw = -sh % self.PAD_MULTIPLE, -sw % self.PAD_MULTIPLE
        image = np.pad(small, ((0, ph), (0, pw), (0, 0)), "reflect")
        image = image.transpose(2, 0, 1)[None].astype(np.float32) / 255
        holes = np.pad(hole, ((0, ph), (0, pw)))[None, None].astype(np.float32)

        out = self.session.run(None, {self.inputs[0]: image, self.inputs[1]: holes})[0][0]
        if out.max() > 2:  # output in [0, 255]
            out = out / 255
        out = np.clip(out.transpose(1, 2, 0)[:sh, :sw] * 255 + 0.5, 0, 255).astype(np.uint8)
        if scale < 1:
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        result = rgb.copy()
        result[mask > 0] = out[mask > 0]
        return result
