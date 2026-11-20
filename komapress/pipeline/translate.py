"""Translation of the texts of pages, Japanese to English (run by the GUI in a
background thread).

[Texts]
Texts holding Japanese (kana or kanji: JAPANESE) are translated by the
model, each on its own (see ai/translator.py). A text read without any
(punctuation, digits, symbols, latin letters: '!!', '...', '31', 'OK') is
not sent to the model, which can make up words for it: it is its own
translation, in English punctuation (see `english_punctuation`). Unread
texts keep their translation as it is. A translated text replaces its
previous translation.

[English punctuation]
Applied to the model's translations too: a run of '!' ended by '?' is
reversed, '?' first, left to right ('!?' -> '?!', '!!?' -> '?!!', '!?!?' ->
'?!?!', '!?!' -> '?!!'); Japanese brackets
and signs left by the OCR become their English forms (「」『』 -> quotes,
'・' -> '.', '、' -> ',', '。' -> '.'). The long vowel mark ー is left as read.

[Pages]
One model call per page (its texts sorted by length inside the call). A page
gets its translations only once all are done (all-or-nothing, like the other
steps): a failed page keeps its previous ones. Cancellation is checked
between pages.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Callable, Sequence

from komapress import config
from komapress.ai.translator import SugoiTranslator
from komapress.core.chapter import Page

log = logging.getLogger("komapress")

# kana and kanji, not the long vowel mark and middle dot (ー ・), also used as signs
JAPANESE = re.compile(r"[\u3041-\u30fa\u30fd-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]")
BANG_QUESTION = re.compile(r"(!+)\?")  # a run of '!' ended by '?'
SIGNS = str.maketrans({"「": "\"", "」": "\"", "『": "\"", "』": "\"", "・": ".", "、": ",", "。": "."})


def english_punctuation(text: str) -> str:
    """See [English punctuation]."""
    return BANG_QUESTION.sub(lambda m: "?" + m.group(1), text).translate(SIGNS)


def load_translator() -> SugoiTranslator:
    started = time.perf_counter()
    translator = SugoiTranslator(config.SUGOI_DIR)
    log.info("Translation model loaded in %.1fs", time.perf_counter() - started)
    return translator


def translate_pages(
    translator: SugoiTranslator,
    pages: Sequence[Page],
    on_page_done: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[Page]:
    """Translate the texts of `pages` one page at a time. `on_page_done(i)`
    is called once page i (index in `pages`) is finished or failed,
    `should_stop()` is checked between pages. Returns the pages that failed."""
    failed: list[Page] = []
    n_texts = 0
    started = time.perf_counter()
    for i, page in enumerate(pages):
        if should_stop is not None and should_stop():
            log.warning("Canceled after %d/%d page(s)", i, len(pages))
            break
        texts = [t for t in page.texts if t.text and JAPANESE.search(t.text)]
        kept = [t for t in page.texts if t.text and not JAPANESE.search(t.text)]
        try:
            translations = [english_punctuation(tr) for tr in
                            translator.translate_batch([t.text for t in texts])]
        except Exception as exc:
            log.error("[%d/%d] %s: failed -- %s", i + 1, len(pages), page.filename, exc)
            failed.append(page)
        else:
            for t, translation in zip(texts, translations):
                t.translation = translation  # all at once, at the end
            for t in kept:
                t.translation = english_punctuation(t.text)
            n_texts += len(texts)
            log.info("[%d/%d] %s: %d text(s) translated, %d kept as read", i + 1, len(pages),
                     page.filename, len(texts), len(kept))
        if on_page_done is not None:
            on_page_done(i)
    log.info("Translation done: %d text(s), %.1fs", n_texts, time.perf_counter() - started)
    return failed
