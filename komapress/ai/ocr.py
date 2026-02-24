"""MangaOCR encoder-decoder ONNX wrapper (batched recognition).

MangaOCR.inference_batch(crops) -> list[Reading(text, conf)], one per crop
(same order). Crops are grayscale, taken from the original page and stretched
to 224x224 (no padding: the aspect ratio is not kept).

ONNX I/O
  Encoder
  - Inputs:     'pixel_values'           (B, 3, 224, 224)  float32 in [-1, 1]
  - Outputs:    'last_hidden_state'      (B, 197, 768)     float32
  Decoder
  - Inputs:     'input_ids'              (B, L)            int64
                'encoder_hidden_states'  (B, 197, 768)     float32
  - Outputs:    'logits'                 (B, L, V)         float32

*V: vocabulary size (one token per line in vocab.txt, line number = token id)

Greedy decoding: a line stops at the end token, or when it emits the same token
REPEAT_LIMIT times in a row (stuck loop). Its confidence is the mean
probability of the tokens it chose (end token included), 0 for a stuck loop.

[Text normalization]
NFKC (full-width ASCII -> half-width, half-width kana -> full-width, '…' ->
'...'), then one form per sign: dots for ellipses and middle-dot runs, '~' for
wave dashes, 'ー' for dashes, “” for 〝〟. Whitespace is dropped, and a run of
one character longer than RUN_KEEP is cut to RUN_KEEP.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, cast

import cv2
import numpy as np
import onnxruntime as ort

log = logging.getLogger("komapress")


class Reading(NamedTuple):
    text: str
    conf: float  # mean probability of the chosen tokens


class MangaOCR:
    ENCODER_FILE = "encoder_model.onnx"
    DECODER_FILE = "decoder_model.onnx"
    VOCAB_FILE = "vocab.txt"

    IMG_SIZE = 224
    ENC_SHAPE = (197, 768)
    MAX_OUTPUT_LENGTH = 300

    # Vocabulary layout (ids 0-4 are special tokens, followed by '<unusedN>')
    SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
    UNUSED_TOKEN = re.compile(r"^<unused\d+>$")
    SOS_TOKEN_ID = 2  # [CLS]
    EOS_TOKEN_ID = 3  # [SEP]

    # Stuck-loop guard: REPEAT_LIMIT identical tokens in a row stop the row, and
    # the repetition is cut back to REPEAT_KEEP tokens.
    REPEAT_LIMIT = 20
    REPEAT_KEEP = 3

    # Text normalization (after NFKC): midline ellipsis (⋯) -> ASCII dots,
    # wave dashes -> '~', dashes -> 'ー', vertical quotes -> curly quotes;
    # runs of middle dots (・・・) -> same count of '.'
    SIGNS = str.maketrans({"⋯": "...", "〜": "~", "〰": "~", "―": "ー", "—": "ー", "─": "ー",
                           "〝": "“", "〟": "”"})
    DOT_RUN = re.compile(r"[・.]{2,}")
    RUN_KEEP = 3
    LONG_RUN = re.compile(r"(.)\1{%d,}" % RUN_KEEP)

    def __init__(self, model_dir: Path) -> None:
        files = [model_dir / f for f in (self.ENCODER_FILE, self.DECODER_FILE, self.VOCAB_FILE)]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise FileNotFoundError("MangaOCR: model file(s) not found: " + ", ".join(missing))
        self.chars = self._load_vocab(model_dir / self.VOCAB_FILE)
        providers = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(str(model_dir / self.ENCODER_FILE), providers=providers)
        self.decoder = ort.InferenceSession(str(model_dir / self.DECODER_FILE), providers=providers)

        # [Debug] Check graph I/O names (wrong or outdated .onnx files)
        io = lambda s: ([i.name for i in s.get_inputs()], [o.name for o in s.get_outputs()])
        if io(self.encoder) != (["pixel_values"], ["last_hidden_state"]):
            raise RuntimeError(f"MangaOCR encoder: unexpected graph I/O {io(self.encoder)}")
        if io(self.decoder) != (["input_ids", "encoder_hidden_states"], ["logits"]):
            raise RuntimeError(f"MangaOCR decoder: unexpected graph I/O {io(self.decoder)}")
        self._selftest()

    # --------------------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------------------

    def inference_batch(self, crops: Sequence[np.ndarray]) -> list[Reading]:
        """OCR several crops at once (one reading each, same order)."""
        if not crops:
            return []
        enc = self._encode(crops)
        sequences, confs = self._generate(enc)
        return [Reading(self._tokens_to_text(seq), conf) for seq, conf in zip(sequences, confs)]

    def inference(self, crop: np.ndarray) -> Reading:
        """Run OCR on a single crop."""
        return self.inference_batch([crop])[0]

    # --------------------------------------------------------------------------
    # Preprocessing + encoder
    # --------------------------------------------------------------------------

    def _preprocess_into(self, crop: np.ndarray, out: np.ndarray) -> None:
        """Convert a (H, W[, 3]) uint8 crop into `out` (3, 224, 224) in [-1, 1].

        Grayscale like the reference pipeline: one channel, broadcast to 3.
        Each axis gets its own filter: INTER_AREA when shrinking (true
        anti-aliasing), INTER_LINEAR when enlarging (INTER_AREA degrades to
        nearest there). Crops are usually shrunk along one axis and enlarged
        along the other, hence two passes."""
        size = self.IMG_SIZE
        gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        if w != size:
            gray = cv2.resize(gray, (size, h),
                              interpolation=cv2.INTER_AREA if w > size else cv2.INTER_LINEAR)
        if h != size:
            gray = cv2.resize(gray, (size, size),
                              interpolation=cv2.INTER_AREA if h > size else cv2.INTER_LINEAR)
        out[0] = out[1] = out[2] = gray.astype(np.float32) * (1.0 / 127.5) - 1.0

    def _encode(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """Encode B crops in one encoder call -> (B, 197, 768)."""
        batch = np.empty((len(crops), 3, self.IMG_SIZE, self.IMG_SIZE), np.float32)
        for i, crop in enumerate(crops):
            self._preprocess_into(crop, batch[i])
        return cast(np.ndarray, self.encoder.run(["last_hidden_state"], {"pixel_values": batch})[0])

    # --------------------------------------------------------------------------
    # Decoding
    # --------------------------------------------------------------------------

    def _generate(self, enc: np.ndarray, max_len: int | None = None
                  ) -> tuple[list[list[int]], list[float]]:
        """Greedy decoding of all rows in lockstep (one decoder call per token
        for the whole batch). Rows that emit EOS or fall into a loop leave the
        batch. Returns the token ids and the confidence of each row."""
        max_len = max_len or self.MAX_OUTPUT_LENGTH
        rows = np.arange(len(enc))  # original index of each active row
        ids = np.full((len(enc), 1), self.SOS_TOKEN_ID, np.int64)
        sequences: list[list[int]] = [[] for _ in rows]
        prob_sum = np.zeros(len(enc))  # by original index
        steps = np.zeros(len(enc))
        looped = 0

        for _ in range(max_len):
            logits = cast(np.ndarray, self.decoder.run(
                ["logits"], {"input_ids": ids, "encoder_hidden_states": enc}
            )[0])[:, -1]
            next_ids = logits.argmax(axis=-1).astype(np.int64)
            # softmax probability of the argmax: 1 / sum(exp(logit - max logit))
            prob_sum[rows] += 1.0 / np.exp(logits - logits.max(axis=-1, keepdims=True)).sum(axis=-1)
            steps[rows] += 1
            ids = np.concatenate([ids, next_ids[:, None]], axis=1)

            eos = next_ids == self.EOS_TOKEN_ID
            stuck = self._stuck(ids) & ~eos
            done = eos | stuck
            if not done.any():
                continue

            for r in np.flatnonzero(done):
                seq = ids[r].tolist()
                if stuck[r]:  # the run is exactly REPEAT_LIMIT long: keep REPEAT_KEEP
                    del seq[len(seq) - self.REPEAT_LIMIT + self.REPEAT_KEEP:]
                    prob_sum[rows[r]] = 0.0
                    looped += 1
                sequences[rows[r]] = seq
            ids, rows, enc = ids[~done], rows[~done], enc[~done]
            if not len(rows):
                break

        for r in range(len(rows)):  # still running at max_len
            sequences[rows[r]] = ids[r].tolist()
        if looped:
            log.warning("OCR: cut %d degenerate generation(s).", looped)
        return sequences, (prob_sum / steps).tolist()

    def _stuck(self, ids: np.ndarray) -> np.ndarray:
        """(B,) True where the last REPEAT_LIMIT tokens are all the same."""
        if ids.shape[1] <= self.REPEAT_LIMIT:  # the leading SOS token doesn't count
            return np.zeros(len(ids), bool)
        tail = ids[:, -self.REPEAT_LIMIT:]
        return (tail == tail[:, :1]).all(axis=1)

    # --------------------------------------------------------------------------
    # Postprocessing
    # --------------------------------------------------------------------------

    def _tokens_to_text(self, token_ids: list[int]) -> str:
        """Token ids -> normalized text (special tokens map to '')."""
        return self._clean_text("".join(self.chars[i] for i in token_ids))

    def _clean_text(self, text: str) -> str:
        """See [Text normalization]."""
        text = "".join(unicodedata.normalize("NFKC", text).translate(self.SIGNS).split())
        text = self.DOT_RUN.sub(lambda m: "." * len(m.group()), text)
        return self.LONG_RUN.sub(lambda m: m.group(1) * self.RUN_KEEP, text)

    # --------------------------------------------------------------------------
    # Vocabulary + startup check
    # --------------------------------------------------------------------------

    def _load_vocab(self, path: Path) -> list[str]:
        """One token per line; the line number IS the token id, so blank lines
        must be kept. Special and '<unusedN>' tokens map to '' so decoding is
        a plain join."""
        vocab = path.read_text(encoding="utf-8").split("\n")
        while vocab and vocab[-1] == "":  # end-of-file newline(s) only
            vocab.pop()
        if tuple(vocab[:len(self.SPECIAL_TOKENS)]) != self.SPECIAL_TOKENS:
            raise RuntimeError(f"MangaOCR: unexpected vocabulary start {vocab[:5]} in '{path}'")
        return [
            "" if i < len(self.SPECIAL_TOKENS) or self.UNUSED_TOKEN.match(tok)
            else tok[2:] if tok.startswith("##") and len(tok) > 2
            else tok
            for i, tok in enumerate(vocab)
        ]

    def _selftest(self) -> None:
        """Encoder -> one decoder step on blank crops. Checks the dynamic sizes
        the graph declaration cannot (e.g. vocabulary size), and warms up."""
        enc = self._encode([np.full((48, 32), 255, np.uint8), np.full((300, 100), 255, np.uint8)])
        if enc.shape != (2, *self.ENC_SHAPE):
            raise RuntimeError(f"MangaOCR encoder returned {enc.shape}, expected {(2, *self.ENC_SHAPE)}")
        logits = cast(np.ndarray, self.decoder.run(["logits"], {
            "input_ids": np.full((2, 1), self.SOS_TOKEN_ID, np.int64),
            "encoder_hidden_states": enc,
        })[0])
        if logits.shape != (2, 1, len(self.chars)):
            raise RuntimeError(f"MangaOCR decoder returned {logits.shape}: vocabulary does not match")
