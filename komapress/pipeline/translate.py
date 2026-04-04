"""Translation of the texts of pages, Japanese to English (run by the GUI in a
background thread).

[Texts]
Only texts read and holding Japanese (kana or kanji: JAPANESE) are
translated, each on its own (see ai/translator.py); the others keep their
translation as it is. A translated text replaces its previous translation.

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

JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]")  # kana, kanji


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
        try:
            translations = translator.translate_batch([t.text for t in texts])
        except Exception as exc:
            log.error("[%d/%d] %s: failed -- %s", i + 1, len(pages), page.filename, exc)
            failed.append(page)
        else:
            for t, translation in zip(texts, translations):
                t.translation = translation  # all at once, at the end
            n_texts += len(texts)
            log.info("[%d/%d] %s: %d text(s) translated", i + 1, len(pages), page.filename, len(texts))
        if on_page_done is not None:
            on_page_done(i)
    log.info("Translation done: %d text(s), %.1fs", n_texts, time.perf_counter() - started)
    return failed
