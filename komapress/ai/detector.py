"""YOLOv11 instance-segmentation ONNX wrapper.

YoloSeg.inference(rgb_page) -> list[Detection(label, conf, bbox, polygons)] in
pixels of the given image.

A mask may have several parts (e.g. the distant glyphs of one sfx): every
part at least MIN_PART_AREA of the largest one is kept, smaller ones are noise.

ONNX I/O (rectangular input: fixed height, dynamic width multiple of stride=32)
  - Inputs:     'images'       (B, 3, 1024, W)       float32 in [0, 1]
  - Outputs:    'predictions'  (B, 40, N)            features per prediction
                'protos'       (B, 32, 256, W / 4)   mask prototypes

*features: 4 coordinates (cxcywh) + 4 class scores + 32 mask coeffs
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, cast

import cv2
import numpy as np
import onnxruntime as ort


class Detection(NamedTuple):
    label: str                               # one of YoloSeg.CLASSES
    conf: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    polygons: list[np.ndarray]               # mask parts, (N >= 3, 2) float32 each,
                                             # largest first


class _Letterbox(NamedTuple):
    orig_w: int
    orig_h: int
    scale: float  # original image -> network input
    pad_left: int
    pad_top: int


class YoloSeg:
    CLASSES = ("bubble", "panel", "sfx", "text")  # class id = index

    IMG_HEIGHT = 1024
    MAX_IMG_WIDTH = 2048
    STRIDE = 32
    PAD_COLOR = (114, 114, 114)
    NUM_COEFFS = 32
    MASK_STRIDE = 4  # prototype grid = network input / MASK_STRIDE
    MIN_PART_AREA = 0.1  # mask parts kept: area fraction of the largest one

    def __init__(
        self,
        model_path: Path,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"YoloSeg: model file not found: '{model_path}'")
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

        # [Debug] Check graph I/O names (wrong or outdated .onnx file)
        inputs = [i.name for i in self.session.get_inputs()]
        outputs = [o.name for o in self.session.get_outputs()]
        if inputs != ["images"] or sorted(outputs) != ["predictions", "protos"]:
            raise RuntimeError(f"YoloSeg: unexpected graph I/O {inputs} -> {outputs}")

    # --------------------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------------------

    def inference(self, img: np.ndarray) -> list[Detection]:
        """Run segmentation on one RGB uint8 image (H, W, 3)."""
        canvas, lb = self._letterbox(img)
        tensor = self._to_tensor(canvas)
        preds, protos = cast(list[np.ndarray], self.session.run(
            ["predictions", "protos"], {"images": tensor}
        ))
        return self._postprocess(preds[0], protos[0], lb)

    # --------------------------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------------------------

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, _Letterbox]:
        """Scale height to IMG_HEIGHT, preserving aspect ratio with padding.
        Width is capped at MAX_IMG_WIDTH for landscape image."""
        h, w = img.shape[:2]
        scale = min(self.IMG_HEIGHT / h, self.MAX_IMG_WIDTH / w)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))

        canvas_w = -(-new_w // self.STRIDE) * self.STRIDE  # ceil to stride
        pad_left = (canvas_w - new_w) // 2
        pad_top = (self.IMG_HEIGHT - new_h) // 2

        canvas = np.full((self.IMG_HEIGHT, canvas_w, 3), self.PAD_COLOR, np.uint8)
        canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = cv2.resize(
            img, (new_w, new_h), interpolation=cv2.INTER_LINEAR
        )
        return canvas, _Letterbox(w, h, scale, pad_left, pad_top)

    @staticmethod
    def _to_tensor(canvas: np.ndarray) -> np.ndarray:
        """Cast (H, W, 3) [0..255] uint8 to (1, 3, H, W) [0..1] float32."""
        chw = canvas.transpose(2, 0, 1).astype(np.float32)
        chw *= 1.0 / 255.0
        return chw[None, ...]  # add batch dimension

    # --------------------------------------------------------------------------
    # Postprocessing
    # --------------------------------------------------------------------------

    def _postprocess(
        self, pred: np.ndarray, protos: np.ndarray, lb: _Letterbox
    ) -> list[Detection]:
        """Parse raw predictions and prototype masks into Detection objects."""
        n_cls = len(self.CLASSES)
        pred = pred.T  # (anchors, 4 + n_cls + NUM_COEFFS)

        cls_scores = pred[:, 4:4 + n_cls]
        class_ids = cls_scores.argmax(axis=1)
        scores = cls_scores.max(axis=1)

        keep = np.flatnonzero(scores > self.conf_threshold)
        if keep.size == 0:
            return []
        pred, class_ids, scores = pred[keep], class_ids[keep], scores[keep]

        # Network space cxcywh -> original image space xyxy
        cx, cy, bw, bh = pred[:, :4].T
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - lb.pad_left) / lb.scale).clip(0, lb.orig_w)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - lb.pad_top) / lb.scale).clip(0, lb.orig_h)

        # Class-aware NMS
        xywh = np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
        kept = cv2.dnn.NMSBoxesBatched(
            xywh.tolist(), scores.tolist(), class_ids.tolist(),
            self.conf_threshold, self.iou_threshold,
        )

        coeffs = pred[:, 4 + n_cls:]  # mask coefficients of every kept anchor
        return [
            Detection(
                self.CLASSES[int(class_ids[i])],
                float(scores[i]),
                cast(tuple[float, float, float, float], tuple(boxes[i].tolist())),
                self._mask_polygons(protos, coeffs[i], boxes[i], lb),
            )
            for i in np.asarray(kept, dtype=int).ravel()
        ]

    def _mask_polygons(
        self,
        protos: np.ndarray,
        coeffs: np.ndarray,
        box: np.ndarray,
        lb: _Letterbox,
    ) -> list[np.ndarray]:
        """Compute polygons of detection (mask contours inside `box`, largest
        first, those below MIN_PART_AREA of the largest dropped).
        Falls back to bounding box rectangle if mask is empty or degenerate."""
        x1, y1 = int(box[0]), int(box[1])
        x2 = min(int(np.ceil(box[2])), lb.orig_w)
        y2 = min(int(np.ceil(box[3])), lb.orig_h)
        w, h = x2 - x1, y2 - y1
        rect = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
        if w < 1 or h < 1:
            return [rect]

        # Original pixel -> prototype cell (0.5 offset for pixel center)
        # u = ((x + 0.5) * scale + pad) / stride - 0.5
        k = 1.0 / self.MASK_STRIDE
        a = lb.scale * k
        u0 = ((x1 + 0.5) * lb.scale + lb.pad_left) * k - 0.5
        v0 = ((y1 + 0.5) * lb.scale + lb.pad_top) * k - 0.5

        # Clip coordinates with 1-pixel safe margin
        _, proto_h, proto_w = protos.shape
        px1, px2 = max(0, int(u0) - 1), min(proto_w, int(u0 + a * w) + 2)
        py1, py2 = max(0, int(v0) - 1), min(proto_h, int(v0 + a * h) + 2)
        if px2 - px1 < 2 or py2 - py1 < 2:
            return [rect]

        # Mask logits for box window, warped to box pixels
        window = protos[:, py1:py2, px1:px2]
        logits = (coeffs @ window.reshape(len(coeffs), -1)).reshape(py2 - py1, px2 - px1)
        affine = np.array([[a, 0, u0 - px1], [0, a, v0 - py1]], np.float32)
        region = cv2.warpAffine(
            logits, affine, (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # Binarize and find contours (logit > 0 <=> sigmoid(logit) > 0.5)
        mask = (region > 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_L1)
        parts = sorted(((cv2.contourArea(c), c) for c in contours if len(c) >= 3),
                       key=lambda p: p[0], reverse=True)
        if not parts or parts[0][0] <= 0:
            return [rect]

        offset = np.array([x1, y1], np.float32)
        return [c.reshape(-1, 2).astype(np.float32) + offset
                for area, c in parts if area >= self.MIN_PART_AREA * parts[0][0]]
