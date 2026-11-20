"""Hayai OCR ONNX wrapper (hayai-ocr v2.7 supernova, batched recognition).

HayaiOCR.inference_batch(crops) -> list[Reading(text, conf)], one per crop
(same order). Crops are grayscale or RGB, taken from the original page.

Model: a SigLIP2 NaFlex vision encoder (the crop keeps its aspect ratio, cut
into 16x16 patches) and a text decoder with a KV cache, exported as two
graphs: 'prefill' (image + first token) and 'decode' (one token per call).

[Input size]
The crop is resized, aspect ratio kept, to the largest size whose patch grid
(each side a multiple of 16 px) fits in the patch budget, at most MAX_SCALE
times larger (a tiny crop is enlarged until it has MIN_PATCHES patches).
The budget is chosen per crop (see _budget). Crops are grouped by budget and
sorted by size inside a model call, so little padding is decoded.

ONNX I/O
  Prefill
  - Inputs:     'pixel_values'    (B, P, 768)    float32 in [-1, 1], patches (row, col; pixels HWC)
                'pos_embeds'      (B, P, 768)    float32, 16x16 grid resampled to the patch grid
                'spatial_shapes'  (B, 2)         int64, patch grid (rows, cols)
                'bos_ids'         (B, 1)         int64
                'l_vis_arange'    (L,)           int64, 0..L-1 (L: visual tokens after 2x2 merge)
  - Outputs:    'logits'          (B, V)         first token
                'k_cache', 'v_cache'  (12, B, 2, L + 1, 64)
                'vis_valid'       (B, L)         int64, 1 = real visual token
  Decode
  - Inputs:     'input_ids'       (B, 1)         int64
                'past_attention_mask' (B, S)     int64
                'position_id'     (1,)           int64, step number (1, 2, ...)
                'k_cache_in', 'v_cache_in'  (12, B, 2, S, 64)
  - Outputs:    'logits'          (B, V)
                'k_cache_out', 'v_cache_out'  (12, B, 2, S + 1, 64)

*P: patches, padded to a multiple of 8 (zeros); V: vocabulary size (16004)

Greedy decoding: a line stops at the end (or padding) token, or when it emits
the same token REPEAT_LIMIT times in a row (stuck loop). Its confidence is the
mean probability of the tokens it chose (end token included), 0 for a stuck
loop. Tokens are byte-level BPE (tokenizer.json), decoded here without the
`tokenizers` package.

[Text normalization]
NFKC (full-width ASCII -> half-width,
half-width kana -> full-width, '…' -> '...'), then one form per sign: '...' for
ellipses and runs of dots, '~' for wave dashes, 'ー' for dashes, “” for 〝〟.
Whitespace is dropped, and a run of one character longer than RUN_KEEP is cut
to RUN_KEEP.
"""

from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, cast

import cv2
import numpy as np
import onnxruntime as ort

log = logging.getLogger("komapress")


class Reading(NamedTuple):
    text: str
    conf: float  # mean probability of the chosen tokens


# Text normalization (after NFKC): midline ellipsis (⋯) -> ASCII dots,
# wave dashes -> '~', dashes -> 'ー', vertical quotes -> curly quotes;
# runs of dots (‥ …… ・・) -> '...'
SIGNS = str.maketrans({"⋯": "...", "〜": "~", "〰": "~", "―": "ー", "—": "ー", "─": "ー",
                       "〝": "“", "〟": "”"})
DOT_RUN = re.compile(r"[・.]{2,}")
RUN_KEEP = 3
LONG_RUN = re.compile(r"(.)\1{%d,}" % RUN_KEEP)


def clean_text(text: str) -> str:
    """See [Text normalization]."""
    text = "".join(unicodedata.normalize("NFKC", text).translate(SIGNS).split())
    text = DOT_RUN.sub("...", text)
    return LONG_RUN.sub(lambda m: m.group(1) * RUN_KEEP, text)


class HayaiOCR:
    PREFILL_FILE = "hayai_prefill_int4.onnx"
    DECODE_FILE = "hayai_decode_int8.onnx"
    POS_FILE = "pos_embedding.npy"
    TOKENIZER_FILE = "tokenizer.json"

    PATCH = 16
    PATCH_DIM = PATCH * PATCH * 3
    MIN_PATCHES = 64
    MAX_SCALE = 4.0
    PAD_PATCHES = 8  # patch count padded to a multiple of this
    BUDGETS = (128, 192, 256, 384)
    MAX_OUTPUT_LENGTH = 128  # tokens

    BOS_ID, EOS_ID, PAD_ID = 16001, 16002, 16000
    PRE_IO = (["pixel_values", "pos_embeds", "spatial_shapes", "bos_ids", "l_vis_arange"],
              ["logits", "k_cache", "v_cache", "vis_valid"])
    DEC_IO = (["input_ids", "past_attention_mask", "position_id", "k_cache_in", "v_cache_in"],
              ["logits", "k_cache_out", "v_cache_out"])

    # Stuck-loop guard: REPEAT_LIMIT identical tokens in a row stop the row, and
    # the repetition is cut back to REPEAT_KEEP tokens.
    REPEAT_LIMIT = 20
    REPEAT_KEEP = 3

    def __init__(self, model_dir: Path, max_patches: int | str = "auto") -> None:
        """`max_patches`: a patch budget for every crop, or "auto" (see _budget)."""
        files = [model_dir / f for f in (self.PREFILL_FILE, self.DECODE_FILE, self.POS_FILE,
                                         self.TOKENIZER_FILE)]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise FileNotFoundError("HayaiOCR: model file(s) not found: " + ", ".join(missing))
        self.max_patches = max_patches
        providers = ["CPUExecutionProvider"]
        self.prefill = ort.InferenceSession(str(model_dir / self.PREFILL_FILE), providers=providers)
        self.decode = ort.InferenceSession(str(model_dir / self.DECODE_FILE), providers=providers)
        pos = np.load(model_dir / self.POS_FILE).astype(np.float32)
        side = round(math.sqrt(len(pos)))
        self.pos_grid = pos.reshape(side, side, -1)
        self.tokens, self.byte_of = self._load_tokenizer(model_dir / self.TOKENIZER_FILE)

        # [Debug] Check graph I/O names (wrong or outdated .onnx files)
        io = lambda s: ([i.name for i in s.get_inputs()], [o.name for o in s.get_outputs()])
        if io(self.prefill) != self.PRE_IO:
            raise RuntimeError(f"HayaiOCR prefill: unexpected graph I/O {io(self.prefill)}")
        if io(self.decode) != self.DEC_IO:
            raise RuntimeError(f"HayaiOCR decode: unexpected graph I/O {io(self.decode)}")
        self._selftest()

    # --------------------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------------------

    def inference_batch(self, crops: Sequence[np.ndarray]) -> list[Reading]:
        """OCR several crops at once (one reading each, same order)."""
        readings: list[Reading] = [Reading("", 0.0)] * len(crops)
        groups: dict[int, list[tuple[int, int, int, int, int]]] = {}
        for i, crop in enumerate(crops):
            h, w = crop.shape[:2]
            budget = self._budget(h, w) if self.max_patches == "auto" else int(self.max_patches)
            th, tw, nh, nw = _target_size(h, w, budget, self.PATCH, self.MIN_PATCHES, self.MAX_SCALE)
            groups.setdefault(budget, []).append((i, th, tw, nh, nw))
        for budget in sorted(groups):
            items = sorted(groups[budget], key=lambda it: it[3] * it[4])  # similar sizes together
            for (i, *_), reading in zip(items, self._run([crops[i] for i, *_ in items],
                                                         [it[1:] for it in items])):
                readings[i] = reading
        return readings

    def inference(self, crop: np.ndarray) -> Reading:
        """Run OCR on a single crop."""
        return self.inference_batch([crop])[0]

    # --------------------------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------------------------

    def _budget(self, h: int, w: int) -> int:
        return _select_budget(h, w, self.BUDGETS, self.PATCH, self.MIN_PATCHES, self.MAX_SCALE)

    @staticmethod
    def _resize(crop: np.ndarray, tw: int, th: int) -> np.ndarray:
        """Each axis its own filter: INTER_AREA when shrinking (anti-aliased),
        INTER_LINEAR when enlarging."""
        h, w = crop.shape[:2]
        if w != tw:
            crop = cv2.resize(crop, (tw, h), interpolation=cv2.INTER_AREA if w > tw else cv2.INTER_LINEAR)
        if h != th:
            crop = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA if h > th else cv2.INTER_LINEAR)
        return crop

    def _pos_embed(self, nh: int, nw: int) -> np.ndarray:
        """Position embeddings of a (nh, nw) patch grid: the learned grid
        resampled with a triangle filter (anti-aliased when shrinking)."""
        return _pos_embed(self.pos_grid, nh, nw)

    def _inputs(self, crops: Sequence[np.ndarray], sizes: Sequence[tuple[int, int, int, int]]
                ) -> dict[str, np.ndarray]:
        b, ps = len(crops), self.PATCH
        n_keep = max(self.PAD_PATCHES, -(-max(nh * nw for *_, nh, nw in sizes) // self.PAD_PATCHES)
                     * self.PAD_PATCHES)
        pixels = np.zeros((b, n_keep, self.PATCH_DIM), np.float32)
        pos = np.zeros((b, n_keep, self.pos_grid.shape[-1]), np.float32)
        shapes = np.empty((b, 2), np.int64)
        for j, (crop, (th, tw, nh, nw)) in enumerate(zip(crops, sizes)):
            rgb = crop if crop.ndim == 3 else cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
            rgb = self._resize(rgb, tw, th)
            patches = rgb.reshape(nh, ps, nw, ps, 3).transpose(0, 2, 1, 3, 4).reshape(nh * nw, -1)
            pixels[j, :nh * nw] = patches.astype(np.float32) * (2.0 / 255.0) - 1.0
            pos[j, :nh * nw] = self._pos_embed(nh, nw)
            shapes[j] = nh, nw
        n_vis = int(((shapes[:, 0] + 1) // 2 * ((shapes[:, 1] + 1) // 2)).max())
        return {"pixel_values": pixels, "pos_embeds": pos, "spatial_shapes": shapes,
                "bos_ids": np.full((b, 1), self.BOS_ID, np.int64),
                "l_vis_arange": np.arange(n_vis, dtype=np.int64)}

    # --------------------------------------------------------------------------
    # Decoding
    # --------------------------------------------------------------------------

    def _run(self, crops: Sequence[np.ndarray], sizes: Sequence[tuple[int, int, int, int]],
             max_len: int | None = None) -> list[Reading]:
        """Greedy decoding of all rows in lockstep (one decode call per token
        for the whole batch). Finished rows are fed the padding token."""
        max_len = max_len or self.MAX_OUTPUT_LENGTH
        b = len(crops)
        logits, k, v, valid = self.prefill.run(None, self._inputs(crops, sizes))
        mask = np.concatenate([valid, np.ones((b, 1), np.int64)], axis=1)
        sequences: list[list[int]] = [[] for _ in range(b)]
        prob_sum, steps = np.zeros(b), np.zeros(b)
        running = np.ones(b, bool)
        stuck = np.zeros(b, bool)

        for step in range(1, max_len + 1):
            logits = cast(np.ndarray, logits).astype(np.float64)
            next_ids = logits.argmax(axis=-1)
            # softmax probability of the argmax: 1 / sum(exp(logit - max logit))
            probs = 1.0 / np.exp(logits - logits.max(axis=-1, keepdims=True)).sum(axis=-1)
            prob_sum[running] += probs[running]
            steps[running] += 1
            for r in np.flatnonzero(running):
                tok = int(next_ids[r])
                if tok in (self.EOS_ID, self.PAD_ID):
                    running[r] = False
                    continue
                seq = sequences[r]
                seq.append(tok)
                if len(seq) >= self.REPEAT_LIMIT and len(set(seq[-self.REPEAT_LIMIT:])) == 1:
                    del seq[len(seq) - self.REPEAT_LIMIT + self.REPEAT_KEEP:]
                    running[r], stuck[r] = False, True
            if not running.any() or step == max_len:
                break
            feed = np.where(running, next_ids, self.PAD_ID).astype(np.int64)
            logits, k, v = self.decode.run(None, {
                "input_ids": feed[:, None], "past_attention_mask": mask,
                "position_id": np.array([step], np.int64), "k_cache_in": k, "v_cache_in": v,
            })
            mask = np.concatenate([mask, np.ones((b, 1), np.int64)], axis=1)

        if stuck.any():
            log.warning("OCR: cut %d degenerate generation(s).", int(stuck.sum()))
        confs = np.where(stuck, 0.0, prob_sum / np.maximum(steps, 1))
        return [Reading(self._tokens_to_text(seq), float(c)) for seq, c in zip(sequences, confs)]

    # --------------------------------------------------------------------------
    # Postprocessing
    # --------------------------------------------------------------------------

    def _tokens_to_text(self, token_ids: list[int]) -> str:
        """Token ids -> normalized text (special tokens map to '')."""
        chars = "".join(self.tokens[i] for i in token_ids if 0 <= i < len(self.tokens))
        raw = bytes(self.byte_of[c] for c in chars if c in self.byte_of)
        return clean_text(raw.decode("utf-8", errors="replace"))

    # --------------------------------------------------------------------------
    # Tokenizer + startup check
    # --------------------------------------------------------------------------

    def _load_tokenizer(self, path: Path) -> tuple[list[str], dict[str, int]]:
        """Token id -> byte-level string ('' for special tokens), and the
        byte-level alphabet (character -> byte value, GPT-2 mapping)."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["model"]["type"] != "BPE" or data["decoder"]["type"] != "ByteLevel":
            raise RuntimeError(f"HayaiOCR: unexpected tokenizer in '{path}'")
        vocab: dict[str, int] = data["model"]["vocab"]
        added = data.get("added_tokens", [])
        size = max([*vocab.values(), *(a["id"] for a in added)]) + 1
        tokens = [""] * size
        for tok, i in vocab.items():
            tokens[i] = tok
        for a in added:
            tokens[a["id"]] = ""  # special tokens ([PAD], <bos>, ...)
        # GPT-2 byte-level alphabet: printable bytes stand for themselves, the
        # others are shifted to 256 and up
        keep = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1),
                *range(ord("®"), ord("ÿ") + 1)]
        shifted = [b for b in range(256) if b not in keep]
        byte_of = {chr(b): b for b in keep} | {chr(256 + n): b for n, b in enumerate(shifted)}
        return tokens, byte_of

    def _selftest(self) -> None:
        """Prefill on blank crops. Checks the dynamic sizes the graph
        declaration cannot (e.g. vocabulary size), and warms up."""
        crops = [np.full((48, 32), 255, np.uint8), np.full((300, 100), 255, np.uint8)]
        sizes = [_target_size(*c.shape, 128, self.PATCH, self.MIN_PATCHES, self.MAX_SCALE)
                 for c in crops]
        logits = cast(np.ndarray, self.prefill.run(["logits"], self._inputs(crops, sizes))[0])
        if logits.shape != (2, len(self.tokens)):
            raise RuntimeError(f"HayaiOCR prefill returned {logits.shape}: vocabulary does not match")


# ------------------------------------------------------------------------------
# Patch grid (from the reference implementation, cached: crops repeat sizes)
# ------------------------------------------------------------------------------

@lru_cache(maxsize=4096)
def _target_size(h: int, w: int, budget: int, ps: int, min_patches: int, max_scale: float
                 ) -> tuple[int, int, int, int]:
    """(height, width, rows, cols) of the resized crop: the largest scale (at
    most max_scale) whose grid fits in `budget` patches, or if that grid has
    fewer than min_patches, the largest that fits in min_patches."""
    def size(s: float) -> tuple[int, int]:
        return (max(ps, math.ceil(h * s / ps) * ps), max(ps, math.ceil(w * s / ps) * ps))

    def search(lo: float, hi: float, limit: int) -> float:
        while hi - lo >= 1e-5:
            mid = 0.5 * (lo + hi)
            th, tw = size(mid)
            if (th // ps) * (tw // ps) <= limit:
                lo = mid
            else:
                hi = mid
        return lo

    s = search(1e-5, max_scale, budget)
    th, tw = size(s)
    if (th // ps) * (tw // ps) < min_patches:
        th, tw = size(search(s, 100.0, min(min_patches, budget)))
    return th, tw, th // ps, tw // ps


@lru_cache(maxsize=4096)
def _select_budget(h: int, w: int, budgets: tuple[int, ...], ps: int, min_patches: int,
                   max_scale: float) -> int:
    """Patch budget of a crop, the reference's rule: the smallest budget that
    still renders the text large enough for its shape, 384 for long or
    small-scale crops. `budgets` = (128, 192, 256, 384)."""
    info = {}
    for mp in budgets:
        th, tw, nh, nw = _target_size(h, w, mp, ps, min_patches, max_scale)
        info[mp] = (nh * nw, min(th / max(1, h), tw / max(1, w)))
    (n128, s128), (n192, s192), (n256, s256), (n384, _) = (info[b] for b in budgets)
    if n128 == n384:
        return 128
    w_over_h = max(1, w) / max(1, h)
    aspect = max(w_over_h, 1 / w_over_h)
    square = 0.77 <= w_over_h <= 1.30
    horizontal = w_over_h > 1.30
    if not square:
        if not horizontal and s128 >= 1.65 and aspect < 3.8:
            return 128
        if horizontal and s128 >= 2.35 and aspect < 3.2:
            return 128
    if n384 > n256 and (s256 < 1.28 or (square and s256 < 2.20) or (horizontal and s256 < 1.45)
                        or (aspect >= 3.8 and s256 < 1.75) or (aspect >= 5.0 and s256 < 2.20)):
        return 384
    if n192 == n128:
        return 128
    if n256 == n192:
        return 192
    if not square:
        if not horizontal and s192 >= 1.55 and aspect < 3.6:
            return 192
        if horizontal and s192 >= 1.85 and aspect < 3.0:
            return 192
    return 256


@lru_cache(maxsize=1024)
def _triangle_weights(out_size: int, in_size: int) -> np.ndarray:
    """(out, in) resampling weights, triangle filter widened when shrinking."""
    scale = in_size / out_size
    inv = 1.0 / scale if scale > 1.0 else 1.0
    centers = scale * (np.arange(out_size, dtype=np.float32) + 0.5)
    j = np.arange(in_size, dtype=np.float32) + 0.5
    wts = np.maximum(0.0, 1.0 - np.abs(j[None, :] - centers[:, None]) * inv)
    return wts / np.maximum(wts.sum(axis=1, keepdims=True), 1e-12)


def _pos_embed(grid: np.ndarray, nh: int, nw: int) -> np.ndarray:
    side = grid.shape[0]
    return np.einsum("ih,jw,hwd->ijd", _triangle_weights(nh, side), _triangle_weights(nw, side),
                     grid).reshape(nh * nw, -1)
