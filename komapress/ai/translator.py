"""Sugoi v4 JA->EN wrapper (CTranslate2, batched translation).

SugoiTranslator.translate_batch(texts) -> list[str], one translation per text
(same order, "" for a blank text).

Pipeline: SentencePiece (ja) -> CTranslate2 beam search -> SentencePiece (en).
Each text is translated on its own (no context from the other texts).

Model files (`model_dir`, all side by side)
  model.bin, config.json
  source_vocabulary + target_vocabulary (.json or .txt)
  spm.ja.nopretok.model, spm.en.nopretok.model

[Loop guard]
No sequence of NO_REPEAT_NGRAM tokens may appear twice in a translation, so a
stretched sound or a repeated word cannot loop until MAX_DECODING_LENGTH.

[Compute type]
"default" keeps the weights as the model file stores them (float32 or int8).
Another type converts them when the model is loaded (the file is unchanged):
"int8" on a float32 model takes less memory, but its translations differ from
the stored weights'.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import ctranslate2
import sentencepiece as spm

log = logging.getLogger("komapress")


class SugoiTranslator:
    MODEL_FILES = ("model.bin", "config.json")
    VOCAB_FILES = ("source_vocabulary", "target_vocabulary")  # .json or .txt
    VOCAB_EXTENSIONS = (".json", ".txt")
    SRC_SPM = "spm.ja.nopretok.model"
    TGT_SPM = "spm.en.nopretok.model"
    MAX_DECODING_LENGTH = 256  # tokens per translation
    NO_REPEAT_NGRAM = 4        # see [Loop guard]

    def __init__(self, model_dir: Path, compute_type: str = "default", beam_size: int = 5,
                 batch_size: int = 32, threads: int = 0) -> None:
        """`threads` 0: CTranslate2 default."""
        files = [model_dir / f for f in (*self.MODEL_FILES, self.SRC_SPM, self.TGT_SPM)]
        missing = [str(f) for f in files if not f.is_file()]
        missing += [f"{model_dir / v}{'/'.join(self.VOCAB_EXTENSIONS)}" for v in self.VOCAB_FILES
                    if not any((model_dir / (v + e)).is_file() for e in self.VOCAB_EXTENSIONS)]
        if missing:
            raise FileNotFoundError("Sugoi: model file(s) not found: " + ", ".join(missing))
        self.beam_size = beam_size
        self.batch_size = batch_size
        self.translator = ctranslate2.Translator(str(model_dir), device="cpu",
                                                 compute_type=compute_type, intra_threads=threads)
        self.src = spm.SentencePieceProcessor(model_file=str(model_dir / self.SRC_SPM))
        self.tgt = spm.SentencePieceProcessor(model_file=str(model_dir / self.TGT_SPM))

        # [Debug] Startup check + warm-up
        if not self.translate_batch(["テスト"])[0]:
            raise RuntimeError("Sugoi: empty translation of a test sentence")

    def translate_batch(self, texts: Sequence[str]) -> list[str]:
        """Translate several texts at once (one translation each, same order)."""
        out = [""] * len(texts)
        tokens = self.src.encode([t.strip() for t in texts], out_type=str)
        todo = [i for i, tok in enumerate(tokens) if tok]
        if not todo:
            return out
        results = self.translator.translate_batch(
            [tokens[i] for i in todo],
            beam_size=self.beam_size,
            max_batch_size=self.batch_size,  # texts sorted by length inside the call: little padding
            max_decoding_length=self.MAX_DECODING_LENGTH,
            no_repeat_ngram_size=self.NO_REPEAT_NGRAM,
        )
        for i, res in zip(todo, results):
            out[i] = self.tgt.decode(res.hypotheses[0]).strip()
        return out

    def translate(self, text: str) -> str:
        return self.translate_batch([text])[0]
